# Copyright (c) 2022-2026, The Matterix Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Hydra entry point for simulation-only VLA evaluation.

This script loads a VLA policy, builds the Matterix simulation environment,
and runs rollout evaluation without constructing datasets, optimizers, or any
training loop.

Examples
--------
Evaluate the default pretrained SmolVLA on the default pipetting task:
    python scripts/evaluate.py

Override rollout length or episode count:
    python scripts/evaluate.py eval.n_episodes=8 eval.num_envs=4 eval.max_steps=300

Evaluate another model/task config:
    python scripts/evaluate.py model=smolvla task=pipetting
"""

from __future__ import annotations

import json
import logging
import os
import sys
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

# Make `import vla` work when running from the repo root without installing.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

_app_launcher = None
simulation_app = None


def _configure_logging() -> None:
    """Configure console logging so Unicode config values do not crash on Windows."""
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is not None and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")

    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s][%(levelname)s][%(name)s] %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )


def _launch_sim_app():
    """Launch Isaac Sim before importing Matterix/Isaac Lab task code."""
    global _app_launcher, simulation_app
    if simulation_app is not None:
        return simulation_app

    print("[evaluate] Launching Isaac Sim for evaluation...", flush=True)
    from isaaclab.app import AppLauncher

    _app_launcher = AppLauncher(headless=True, enable_cameras=True, livestream=0)
    simulation_app = _app_launcher.app
    print("[evaluate] Isaac Sim launcher returned control.", flush=True)
    return simulation_app


def _build_env(cfg: DictConfig, *, preserve_terminal_observation: bool = False):
    """Build and wrap the simulation env used by the rollout evaluator."""
    import gymnasium as gym
    import matterix_tasks  # noqa: F401 - registers envs
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
    from vla.data.obs_adapter import ObsAdapterConfig
    from vla.envs.vla_env_wrapper import VLAEnvWrapper

    adapter_cfg = ObsAdapterConfig(**OmegaConf.to_container(cfg.task.adapter, resolve=True))
    num_envs = int(cfg.eval.get("num_envs", 1))
    if num_envs <= 0:
        raise ValueError(f"eval.num_envs must be positive, got {num_envs}")
    env_cfg = parse_env_cfg(cfg.task.id, device=cfg.device, num_envs=num_envs)
    if preserve_terminal_observation:
        env_cfg.auto_reset = False

    log = logging.getLogger(__name__)
    log.info(
        "Building evaluator env id=%s device=%s num_envs=%d",
        cfg.task.id,
        cfg.device,
        num_envs,
    )
    env = gym.make(cfg.task.id, cfg=env_cfg).unwrapped
    return VLAEnvWrapper(env, adapter_cfg=adapter_cfg, task_prompt=cfg.task.prompt)


def _infer_action_dim(env: Any) -> int:
    """Infer single-env action dimension from a Gym/Matterix env."""
    action_space = getattr(env.unwrapped, "single_action_space", None)
    if action_space is None:
        action_space = env.action_space

    if not hasattr(action_space, "shape") or len(action_space.shape) == 0:
        raise ValueError(f"Cannot infer action_dim from action space: {action_space!r}")
    return int(action_space.shape[-1])


def _build_policy(cfg: DictConfig, obs: dict[str, Any], action_dim: int):
    """Instantiate the configured VLA policy from the evaluation observation schema."""
    from vla.models import build_vla

    state_dim = int(obs["state"].shape[-1])
    image_keys = list(obs["images"].keys())
    model_kwargs = dict(OmegaConf.to_container(cfg.model.get("kwargs", {}), resolve=True))
    model_kwargs["device"] = cfg.device
    raw_action_dim = action_dim
    if cfg.model.name == "smolvla":
        from vla.models.smolvla import learned_action_dim_from_raw

        action_dim = learned_action_dim_from_raw(
            raw_action_dim,
            use_rotation_6d=bool(model_kwargs.get("use_rotation_6d", True)),
        )

    log = logging.getLogger(__name__)
    if state_dim < 9 or (state_dim - 9) % 3 != 0:
        raise ValueError(
            "Evaluation state must start with current compact 9D state and may append "
            f"3D historical positions, but adapter produced state_dim={state_dim}."
        )
    log.info(
        "Building VLA model name=%s state_dim=%d raw_action_dim=%d model_action_dim=%d image_keys=%s",
        cfg.model.name,
        state_dim,
        raw_action_dim,
        action_dim,
        image_keys,
    )
    vla = build_vla(
        cfg.model.name,
        action_dim=action_dim,
        state_dim=state_dim,
        image_keys=image_keys,
        **model_kwargs,
    )
    vla.to(torch.device(cfg.device))
    return vla


def _ensure_action_normalization(cfg: DictConfig, vla: Any) -> None:
    """Configure LeRobot processors from the dataset when checkpoint processors lack stats."""
    has_stats = getattr(vla, "has_processor_stats", None)
    if not callable(has_stats):
        has_stats = getattr(vla, "has_action_normalizer_stats", None)
    if callable(has_stats) and has_stats():
        return
    configure_processors = getattr(vla, "configure_processors", None)
    if not callable(configure_processors):
        return

    dataset_cfg = cfg.get("dataset", {})
    root_value = dataset_cfg.get("root", None)
    repo_id = dataset_cfg.get("repo_id", None)
    if root_value is None or repo_id is None:
        logging.getLogger(__name__).warning(
            "No action normalization stats found in checkpoint, and evaluate.dataset.root/repo_id "
            "are not configured; using raw model action scale."
        )
        return

    root = Path(root_value)
    if not root.exists():
        logging.getLogger(__name__).warning(
            "No action normalization stats found in checkpoint, and dataset root does not exist: %s",
            root,
        )
        return

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from vla.training.bc_train import (
        _compute_action_normalization_stats,
        _ensure_local_episode_metadata,
    )

    fps = int(dataset_cfg.get("fps", 30))
    _ensure_local_episode_metadata(root, fps=fps)
    chunk_size = int(dataset_cfg.get("action_chunk_size", 1))
    delta_timestamps = {"action": [i / fps for i in range(chunk_size)]}
    dataset = LeRobotDataset(
        repo_id=repo_id,
        root=root,
        delta_timestamps=delta_timestamps,
    )

    use_relative = bool(getattr(vla, "use_relative_actions", False))
    use_rotation_6d = bool(getattr(vla, "use_rotation_6d", False))
    mode = "relative" if use_relative else "absolute"
    action_stats = None
    if use_relative or use_rotation_6d:
        action_stats = _compute_action_normalization_stats(
            dataset,
            use_relative_actions=use_relative,
            use_rotation_6d=use_rotation_6d,
            action_chunk_size=chunk_size,
            batch_size=int(dataset_cfg.get("stats_batch_size", 256)),
            num_workers=int(dataset_cfg.get("stats_num_workers", 0)),
        )
    configure_processors(
        dataset.meta.stats,
        action_stats=action_stats,
        action_stats_mode=mode,
    )
    logging.getLogger(__name__).info(
        "Configured LeRobot %s processors from %s for evaluation",
        mode,
        root,
    )


@hydra.main(version_base=None, config_path="../configs", config_name="evaluate")
def main(cfg: DictConfig) -> None:
    _configure_logging()
    log = logging.getLogger(__name__)

    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    log.info("Evaluation config:\n%s", OmegaConf.to_yaml(cfg))
    track_stages = (cfg.task.id == "LabAuto-Test-Pipetting-Franka-v1"
                    and cfg.eval.get("track_pipetting_stages", True))

    _launch_sim_app()
    env = None
    try:
        env = _build_env(cfg, preserve_terminal_observation=track_stages)
        obs, _ = env.reset()
        action_dim = _infer_action_dim(env)
        vla = _build_policy(cfg, obs, action_dim)
        _ensure_action_normalization(cfg, vla)

        from vla.training.evaluator import RolloutEvaluator

        with ExitStack() as stack:
            pipetting_evaluation = None
            if track_stages:
                from vla.training.pipetting_evaluation import PipettingEvaluation
                from vla.training.pipetting_reward import PipettingReward, PipettingRewardConfig

                reward_options = cfg.eval.get("stage_reward", {})
                reward = PipettingReward.from_env(
                    env.unwrapped, PipettingRewardConfig(**reward_options),
                )
                step_log = stack.enter_context((output_dir / "stage_steps.jsonl").open("w", encoding="utf-8"))
                pipetting_evaluation = PipettingEvaluation(reward, step_log)
            evaluator = RolloutEvaluator(
                env=env,
                n_episodes=cfg.eval.n_episodes,
                max_steps=cfg.eval.max_steps,
                video_dir=output_dir / "eval_videos",
                video_fps=cfg.dataset.fps,
                pipetting_evaluation=pipetting_evaluation,
            )
            metrics = evaluator.run(vla, step=0)
        if pipetting_evaluation is not None:
            report_path = output_dir / "stage_summary.json"
            report = pipetting_evaluation.report(metrics)
            report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            print(f"[evaluate] saved {report_path} and {output_dir / 'stage_steps.jsonl'}", flush=True)
        log.info("Evaluation metrics: %s", metrics)
        print(f"[evaluate] metrics: {metrics}", flush=True)
    finally:
        if env is not None:
            env.close()
        if simulation_app is not None:
            simulation_app.close()


if __name__ == "__main__":
    # Ensure relative paths stay rooted at the repository, matching scripts/train.py.
    os.chdir(_REPO_ROOT)
    main()
