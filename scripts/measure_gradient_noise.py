"""How much of an FPO policy gradient is CFM-draw noise (mc_samples) vs data noise (num_envs)?

Collects training batches with a saved FPO checkpoint, using its actor and its
trained critic exactly as rl_finetune does, then compares gradients on the SAME
batch (vla/training/gradient_noise.py). Nothing is updated or saved except the report.

    isaacpython scripts/measure_gradient_noise.py mode=rl mode.num_envs=8 mode.execute_steps=80 \\
      mode.resume_from=outputs/20261224_231239_smolvla_rl_pipette_liquid/ckpt_iter000031 \\
      output_dir=outputs/diagnostics/gradient_noise +probe.batches=2 '+probe.mc_samples=[2,8]'

probe.graph_budget (default 64 = minibatch 32 x 2 draws, which training fits)
caps samples x draws per forward/backward; larger K uses smaller chunks.
"""
from __future__ import annotations

import json
import random
import sys
import traceback
from pathlib import Path
from time import perf_counter

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _f(value, spec):
    return "n/a" if value is None else format(value, spec)


def format_report(report):
    lines = []
    for b in report["batches"]:
        lines.append(f"batch {b['batch']}: {b['episodes']} episodes, {b['samples']} samples, "
                     f"success {b['successes']}/{b['episodes']}, explained_variance {_f(b['explained_variance'], '.2f')} "
                     f"(collect {b['collect_s']:.0f}s, measure {b['measure_s']:.0f}s)")
        for k, r in b["by_mc_samples"].items():
            lines.append(f"  K={k}: resample cos {_f(r['resample_cosine'], '.3f')} (adam {_f(r.get('resample_cosine_adam'), '.3f')})"
                         f" | half cos {_f(r['half_cosine'], '+.3f')} (adam {_f(r.get('half_cosine_adam'), '+.3f')})")
    s = report["summary"]
    lines.append(f"summary over {len(report['batches'])} batch(es):")
    for suffix, name in (("", "raw"), ("_adam", "adam")):
        d = s.get("derived" + suffix)
        if d:
            lines.append(f"  [{name}] draw-noise share at K={d['k0']}: {d['draw_noise_share']:.1%};"
                         f" K={d['k0']}->{d['k1']} leaves {d['energy_left_at_k1']:.1%} of the gradient energy"
                         f" (4x episodes: 25%); cosine at K={d['k1']} predicted {d['predicted_cosine_at_k1']:.3f},"
                         f" measured {_f(d['measured_cosine_at_k1'], '.3f')}")
    return "\n".join(lines)


@hydra.main(version_base=None, config_path="../configs", config_name="train")
def main(cfg):
    from vla.training.fpo import ValueCritic
    from vla.training.fpo_rollout import ChunkCollector
    from vla.training.gradient_noise import adam_scale, measure_batch, summarize_noise, trainable_parameters
    from vla.training.pipetting_reward import PipettingReward, PipettingRewardConfig
    from vla.training.rl_finetune import build_actor, explained_variance, validate_config

    if cfg.mode.name != "rl" or not cfg.mode.resume_from:
        raise ValueError("Run with mode=rl mode.resume_from=<FPO checkpoint dir containing fpo_state.pt>")
    probe = OmegaConf.to_container(cfg.get("probe") or {}, resolve=True)
    batches = int(probe.get("batches", 2))
    mc_values = sorted({int(k) for k in probe.get("mc_samples", [2, 8])})
    graph_budget = int(probe.get("graph_budget", 64))
    cfg.mode.bc_anchor_coef = 0.0  # the anchor plays no part in the measured policy term
    checkpoint = validate_config(cfg)

    from isaaclab.app import AppLauncher

    launcher = AppLauncher(headless=True, enable_cameras=True, livestream=0)
    env = None
    output = Path(cfg.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    try:
        import gymnasium as gym
        import matterix_tasks  # noqa: F401
        from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
        from vla.data.obs_adapter import ObsAdapterConfig
        from vla.envs.vla_env_wrapper import VLAEnvWrapper

        # Same construction as run_rl.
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
            env.unwrapped, PipettingRewardConfig(**OmegaConf.to_container(m.reward, resolve=True)))
        reward.reset(env.unwrapped.obs_buf)
        features = reward.features(env.unwrapped.obs_buf, obs["state"], 1.0)
        critic = ValueCritic(features.shape[-1], m.critic_hidden_dim).to(actor.device)
        # Trained critic (training-quality advantages) and Adam state (step sizes) of the checkpoint.
        state = torch.load(checkpoint / "fpo_state.pt", map_location=actor.device, weights_only=False)
        critic.load_state_dict(state["critic"])
        params = trainable_parameters(actor)
        optim = torch.optim.AdamW(params, lr=m.optim.lr, betas=tuple(m.optim.betas),
                                  weight_decay=m.optim.weight_decay)
        optim.load_state_dict(state["actor_optimizer"])
        scale = adam_scale(optim, params)
        del optim, state
        torch.cuda.empty_cache()
        collector = ChunkCollector(env, actor, critic, reward, max_steps=m.max_steps,
                                   execute_steps=execute, mc_samples=m.mc_samples,
                                   gamma=m.gamma, gae_lambda=m.gae_lambda,
                                   timeout_penalty=reward.cfg.timeout_penalty)
        generator = torch.Generator().manual_seed(int(m.seed) + 3_000_000)
        report = {"checkpoint": str(checkpoint), "num_envs": int(m.num_envs), "mc_samples": mc_values,
                  "graph_budget": graph_budget, "adam_scale": scale is not None, "batches": []}
        for b in range(batches):
            start = perf_counter()
            print(f"[noise] collecting batch {b + 1}/{batches}", flush=True)
            data, metrics = collector.collect(seed=int(m.seed) + 2_000_000 + b)  # unlike train/eval seeds
            collected = perf_counter()
            advantage = data["advantage"]
            advantage = (advantage - advantage.mean()) / advantage.std(unbiased=False).clamp_min(1e-8)
            print(f"[noise] measuring batch {b + 1}/{batches} ({len(advantage)} samples)", flush=True)
            by_k = measure_batch(actor, data, advantage, m, mc_values, generator, scale, graph_budget)
            report["batches"].append({
                "batch": b, "episodes": int(m.num_envs), "samples": len(advantage),
                "successes": round(metrics["geometric_success_rate"] * m.num_envs),
                "mean_completed_stages": metrics["mean_completed_stages"],
                "explained_variance": explained_variance(data["values"], data["returns"]),
                "collect_s": collected - start, "measure_s": perf_counter() - collected,
                "by_mc_samples": by_k,
            })
            del data
            report["summary"] = summarize_noise([x["by_mc_samples"] for x in report["batches"]], mc_values)
            (output / "gradient_noise.json").write_text(json.dumps(report, indent=2))  # partial results survive
            print(format_report(report), flush=True)
    except BaseException:
        error = traceback.format_exc()
        (output / "error.txt").write_text(error)
        print(error, flush=True)
        launcher.app._app.post_quit(1)
        raise
    finally:
        if env is not None:
            env.close()
        launcher.app.close()


if __name__ == "__main__":
    main()
