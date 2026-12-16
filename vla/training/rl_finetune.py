"""On-policy SmolVLA FPO fine-tuning; see docs/fpo_training.md."""
from __future__ import annotations

import json
import logging
import random
import traceback
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from .fpo import ValueCritic, clipped_flow_loss
from .fpo_policy import SmolVLAFlowActor
from .fpo_rollout import ChunkCollector
from .pipetting_reward import PipettingReward, PipettingRewardConfig

log = logging.getLogger(__name__)


def validate_config(cfg):
    m = cfg.mode
    if m.algo != "fpo" or cfg.model.name != "smolvla":
        raise ValueError("RL currently implements only mode.algo=fpo with model=smolvla")
    if cfg.task.id != "LabAuto-Test-Pipetting-Franka-v1":
        raise ValueError("The default RL reward supports only the Franka pipetting task")
    for key in ("num_envs", "max_steps", "total_env_steps", "update_epochs", "minibatch_size",
                "mc_samples", "save_every", "critic_hidden_dim"):
        if int(m[key]) <= 0:
            raise ValueError(f"mode.{key} must be positive")
    if not 0 < m.gamma <= 1 or not 0 <= m.gae_lambda <= 1:
        raise ValueError("gamma must be in (0,1] and gae_lambda in [0,1]")
    if not 0 < m.clip_ratio < 1 or m.loss_scale <= 0:
        raise ValueError("clip_ratio must be in (0,1), loss_scale must be positive")
    if m.optim.lr <= 0 or m.critic_lr <= 0 or m.optim.grad_clip <= 0:
        raise ValueError("Learning rates and gradient clipping must be positive")
    checkpoint = m.resume_from or m.bc_ckpt
    if not checkpoint or not (Path(checkpoint) / "config.json").is_file():
        raise ValueError("Set mode.bc_ckpt to a local BC checkpoint directory (or mode.resume_from)")
    if m.resume_from and not (Path(checkpoint) / "fpo_state.pt").is_file():
        raise ValueError("resume_from must contain fpo_state.pt")
    return Path(checkpoint).resolve()


def build_actor(cfg, checkpoint, obs):
    from vla.models.smolvla import SmolVLA, learned_action_dim_from_raw

    saved = json.loads((checkpoint / "config.json").read_text())
    kwargs = dict(OmegaConf.to_container(cfg.model.kwargs, resolve=True))
    metadata = checkpoint / "fpo_config.yaml"
    if metadata.exists():
        previous = OmegaConf.load(metadata)
        for key in ("use_rotation_6d", "use_relative_actions"):
            kwargs[key] = previous.model.kwargs[key]
    action_dim = learned_action_dim_from_raw(8, use_rotation_6d=kwargs.get("use_rotation_6d", True))
    if saved["input_features"]["observation.state"]["shape"] != [obs["state"].shape[-1]]:
        raise ValueError("Checkpoint state width differs from task.adapter; use a matching 24D checkpoint")
    if saved["output_features"]["action"]["shape"] != [action_dim]:
        raise ValueError("Checkpoint action layout differs from model rotation/action settings")
    for key in ("chunk_size", "num_steps", "use_cache"):
        if key in saved:
            kwargs[key] = saved[key]
    execute = cfg.mode.execute_steps or saved.get("n_action_steps", saved["chunk_size"])
    if not 1 <= int(execute) <= int(saved["chunk_size"]):
        raise ValueError("mode.execute_steps must be in [1, checkpoint chunk_size]")
    kwargs.update(pretrained_name_or_path=str(checkpoint), device=cfg.mode.device,
                  load_pretrained=True,
                  train_expert_only=cfg.mode.train_expert_only,
                  freeze_vision_encoder=cfg.mode.freeze_vision_encoder,
                  n_action_steps=int(execute), step0_loss_weight=1.0, gripper_loss_weight=1.0)
    vla = SmolVLA(action_dim=action_dim, state_dim=obs["state"].shape[-1],
                  image_keys=list(obs["images"]), **kwargs)
    if not vla.has_processor_stats():
        raise ValueError("FPO requires saved checkpoint normalization processors; no raw-scale fallback")
    step_names = {type(s).__name__ for s in vla.preprocessor.steps}
    if ("RelativeEEActionProcessorStep" in step_names) != vla.use_relative_actions:
        raise ValueError("use_relative_actions disagrees with checkpoint preprocessor")
    if ("QuaternionActionToRotation6DProcessorStep" in step_names) != vla.use_rotation_6d:
        raise ValueError("use_rotation_6d disagrees with checkpoint preprocessor")
    cfg.model.kwargs = OmegaConf.create(kwargs)
    vla.eval()
    return SmolVLAFlowActor(vla), int(execute)


def update(actor, critic, actor_optim, critic_optim, data, cfg):
    m, device = cfg.mode, actor.device
    advantage = data["advantage"]
    advantage = (advantage - advantage.mean()) / advantage.std(unbiased=False).clamp_min(1e-8)
    count = len(advantage)
    # Before ANY update, verify cached draws/preprocessing reproduce behavior loss.
    for start in range(0, count, m.minibatch_size):
        idx = torch.arange(start, min(start + m.minibatch_size, count))
        with torch.no_grad():
            current = actor.losses({k: v[idx] for k, v in data["batch"].items()},
                                   data["actions"][idx], data["noise"][idx].transpose(0, 1),
                                   data["time"][idx].transpose(0, 1)).cpu()
        if not torch.allclose(current, data["old_loss"][idx], rtol=1e-3, atol=1e-4):
            raise RuntimeError("Behavior loss is not reproducible before update; check dropout/preprocessing")
    stats = []
    stop_actor = False
    for _ in range(m.update_epochs):
        for idx in torch.randperm(count).split(m.minibatch_size):
            features = data["features"][idx].to(device)
            target = data["returns"][idx].to(device)
            critic_loss = (critic(features) - target).square().mean()
            if not torch.isfinite(critic_loss):
                raise FloatingPointError("Non-finite critic loss")
            critic_optim.zero_grad(set_to_none=True)
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), m.optim.grad_clip, error_if_nonfinite=True)
            critic_optim.step()
            if stop_actor:
                continue
            new_loss = actor.losses({k: v[idx] for k, v in data["batch"].items()},
                                    data["actions"][idx], data["noise"][idx].transpose(0, 1),
                                    data["time"][idx].transpose(0, 1))
            loss, info = clipped_flow_loss(new_loss, data["old_loss"][idx].to(device),
                                           advantage[idx].to(device), m.clip_ratio, m.loss_scale)
            if m.target_ratio_divergence > 0 and info["ratio_divergence_proxy"] > m.target_ratio_divergence:
                stop_actor = True
                continue
            actor_optim.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                [p for p in actor.vla.parameters() if p.requires_grad], m.optim.grad_clip,
                error_if_nonfinite=True,
            )
            actor_optim.step()
            stats.append(dict(info, actor_loss=float(loss.detach()), critic_loss=float(critic_loss.detach()),
                              actor_grad_norm=float(norm)))
    result = {key: sum(s[key] for s in stats) / len(stats) for key in stats[0]} if stats else {}
    result.update(actor_updates=len(stats), early_stop=stop_actor, samples=count,
                  advantage_std=float(data["advantage"].std(unbiased=False)))
    return result


def save_checkpoint(path, actor, critic, actor_optim, critic_optim, cfg, iteration, env_steps):
    actor.vla.save_pretrained(path)
    OmegaConf.save(cfg, path / "fpo_config.yaml")
    torch.save({
        "critic": critic.state_dict(), "actor_optimizer": actor_optim.state_dict(),
        "critic_optimizer": critic_optim.state_dict(), "iteration": iteration, "env_steps": env_steps,
        "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all(),
        "numpy_rng": np.random.get_state(), "python_rng": random.getstate(),
    }, path / "fpo_state.pt")


def run_rl(cfg):
    checkpoint = validate_config(cfg)  # Fail before starting Isaac Sim.
    from isaaclab.app import AppLauncher

    launcher = AppLauncher(headless=True, enable_cameras=True, livestream=0)
    app = launcher.app
    env = None
    try:
        import gymnasium as gym
        import matterix_tasks  # noqa: F401
        from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
        from vla.data.obs_adapter import ObsAdapterConfig
        from vla.envs.vla_env_wrapper import VLAEnvWrapper

        m = cfg.mode
        random.seed(m.seed)
        np.random.seed(m.seed)
        torch.manual_seed(m.seed)
        env_cfg = parse_env_cfg(cfg.task.id, device=m.device, num_envs=m.num_envs)
        env_cfg.auto_reset = False
        env_cfg.seed = m.seed
        adapter = ObsAdapterConfig(**OmegaConf.to_container(cfg.task.adapter, resolve=True))
        env = VLAEnvWrapper(gym.make(cfg.task.id, cfg=env_cfg).unwrapped, adapter, cfg.task.prompt)
        obs, _ = env.reset(seed=m.seed)
        actor, execute = build_actor(cfg, checkpoint, obs)
        reward = PipettingReward.from_env(
            env.unwrapped,
            PipettingRewardConfig(**OmegaConf.to_container(m.reward, resolve=True)),
        )
        reward.reset(env.unwrapped.obs_buf)
        features = reward.features(env.unwrapped.obs_buf, obs["state"], 1.0)
        critic = ValueCritic(features.shape[-1], m.critic_hidden_dim).to(actor.device)
        actor_optim = torch.optim.AdamW([p for p in actor.vla.parameters() if p.requires_grad],
                                        lr=m.optim.lr, betas=tuple(m.optim.betas), weight_decay=m.optim.weight_decay)
        critic_optim = torch.optim.Adam(critic.parameters(), lr=m.critic_lr)
        collector = ChunkCollector(env, actor, critic, reward, max_steps=m.max_steps,
                                   execute_steps=execute, mc_samples=m.mc_samples,
                                   gamma=m.gamma, gae_lambda=m.gae_lambda,
                                   timeout_penalty=reward.cfg.timeout_penalty)
        iteration, env_steps = 0, 0
        if m.resume_from:
            # Only load trusted local checkpoints produced by this trainer.
            state = torch.load(checkpoint / "fpo_state.pt", map_location=actor.device, weights_only=False)
            critic.load_state_dict(state["critic"])
            actor_optim.load_state_dict(state["actor_optimizer"])
            critic_optim.load_state_dict(state["critic_optimizer"])
            iteration, env_steps = state["iteration"], state["env_steps"]
            torch.set_rng_state(state["torch_rng"].cpu())
            torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda_rng"]])
            np.random.set_state(state["numpy_rng"])
            random.setstate(state["python_rng"])
        output = Path(cfg.output_dir)
        output.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(cfg, output / "resolved_fpo.yaml")
        log.info("FPO: chunk=%d executed=%d envs=%d; reward=GEOMETRIC proxy, no liquid measurement",
                 actor.vla.cfg.chunk_size, execute, m.num_envs)
        with (output / "metrics.jsonl").open("a") as metric_file:
            def record(values):
                values = dict(values, iteration=iteration, env_steps=env_steps)
                metric_file.write(json.dumps(values, allow_nan=False) + "\n")
                metric_file.flush()
                log.info("FPO %s", values)
                print(f"[FPO] {values}", flush=True)

            if m.eval_before_training:
                _, metrics = collector.collect(training=False, seed=m.seed + 1_000_000)
                record(dict(metrics, phase="eval"))
            while env_steps < m.total_env_steps:
                data, metrics = collector.collect(seed=m.seed + iteration)
                env_steps += metrics["rollout_env_steps"]
                optim_metrics = update(actor, critic, actor_optim, critic_optim, data, cfg)
                iteration += 1
                record(dict(metrics, **optim_metrics, phase="train"))
                del data
                if m.eval_every > 0 and iteration % m.eval_every == 0:
                    _, metrics = collector.collect(training=False, seed=m.seed + 1_000_000)
                    record(dict(metrics, phase="eval"))
                if iteration % m.save_every == 0 or env_steps >= m.total_env_steps:
                    save_checkpoint(output / f"ckpt_iter{iteration:06d}", actor, critic,
                                    actor_optim, critic_optim, cfg, iteration, env_steps)
    except BaseException:
        # Kit shutdown may disable Python logging; persist the error first.
        error = traceback.format_exc()
        print(error, flush=True)
        output = Path(cfg.output_dir)
        output.mkdir(parents=True, exist_ok=True)
        (output / "error.txt").write_text(error)
        app._app.post_quit(1)
        raise
    finally:
        if env is not None:
            env.close()
        app.close()
