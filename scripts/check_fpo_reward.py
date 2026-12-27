"""Score one scripted expert episode with the RL geometric reward; no model needed."""
from __future__ import annotations

import json
import importlib.util
import sys
import traceback
from pathlib import Path

import hydra
import torch
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@hydra.main(version_base=None, config_path="../configs", config_name="train")
def main(cfg):
    if cfg.mode.name != "rl":
        raise ValueError("Run check_fpo_reward.py mode=rl")
    from isaaclab.app import AppLauncher

    launcher = AppLauncher(headless=True, enable_cameras=True, livestream=0)
    env = None
    output = Path(cfg.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    try:
        import gymnasium as gym
        import matterix_tasks  # noqa: F401
        from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
        # Kit extensions can import a different top-level `data` package. Load
        # this self-contained helper by file, without replacing Kit's module.
        spec = importlib.util.spec_from_file_location(
            "labautovla_reward_workflow_executor",
            Path(__file__).resolve().parents[1] / "data" / "workflow_executor.py",
        )
        workflow_module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = workflow_module
        spec.loader.exec_module(workflow_module)
        create_workflow_executor = workflow_module.create_workflow_executor
        from vla.training.pipetting_reward import PipettingReward, PipettingRewardConfig, STAGES

        ec = parse_env_cfg(cfg.task.id, device=cfg.mode.device, num_envs=1)
        ec.auto_reset = False
        ec.seed = cfg.mode.seed
        env = gym.make(cfg.task.id, cfg=ec).unwrapped
        raw, _ = env.reset(seed=cfg.mode.seed)
        w = ec.workflows["pipette_liquid"]
        reward = PipettingReward(PipettingRewardConfig(**OmegaConf.to_container(cfg.mode.reward)),
                                  aspirate_depth=w.aspirate_depth, dispense_depth=w.dispense_depth,
                                  lift_height=w.lift_height, dt=env.step_dt,
                                  grasp_to_ee_offset=w.action_space_info.grasp_to_ee_offset)
        reward.reset(raw)
        executor = create_workflow_executor(env, ec, preferred_workflow_name="pipette_liquid", suppress_output=True)
        executor.reset()
        total, events = 0., []
        timed_out = False
        deadline_cost = 0.0
        with torch.no_grad(), (output / "reward_trace.jsonl").open("w") as trace:
            for step in range(cfg.mode.max_steps):
                action = executor.step(raw)
                if executor.is_done():
                    break
                raw, _, term, trunc, _ = env.step(action)  # native workflow gripper units
                a, objects = raw["articulations"], raw["rigid_objects"]
                ee = a["robot__ee_world_pos"]
                diagnostic = {
                    "step": step + 1, "primitive": executor.current_action_index(),
                    "reward_stage": int(reward.stage[0]),
                    "ee": ee[0].tolist(), "goal": reward._goal()[0].tolist(),
                    "target_error": float((ee - reward._goal()).norm()),
                    "orientation_error": float(reward._angle(a["robot__ee_world_quat"])[0]),
                    "grasp_distance": float((ee - reward._ee_frame(objects["pipette__grasp_frame"])[:, :3]).norm()),
                    "opening": float(a["robot__gripper_pos"].abs().mean()),
                    "pipette_lift": float((objects["pipette__object_world_pos"] - reward.initial_pipette)[0, 2]),
                }
                trace.write(json.dumps(diagnostic) + "\n")
                r, done, info = reward.step(raw, torch.ones_like(reward.success))
                total += float(r[0])
                terminal = bool(done.any()) or bool(term.any())
                timed_out = not terminal and (bool(trunc.any()) or step + 1 == cfg.mode.max_steps)
                if timed_out:
                    deadline_cost = reward.cfg.timeout_penalty
                    total -= deadline_cost
                stage_now = int(reward.stage[0])
                for index in range(stage_now - int(info["milestones"][0]), stage_now):
                    event = {"step": step + 1, "completed": STAGES[index],
                             "credited_by_skip": bool(info["waypoint_skipped"][0]) and index < stage_now - 1}
                    events.append(event)
                    print(event, flush=True)
                if step % 100 == 0:
                    print(f"[reward check] {diagnostic}", flush=True)
                if terminal or timed_out:
                    break
        report = {"steps": step + 1, "expert_completed": executor.succeeded(),
                  "geometric_success": bool(reward.success[0]), "failure": bool(reward.failure[0]),
                  "timed_out": timed_out, "timeout_penalty": deadline_cost,
                  "completed_stages": int(reward.stage[0]), "return": total, "events": events,
                  "final_target_error_m": float((raw["articulations"]["robot__ee_world_pos"] - reward._goal()).norm()),
                  "final_orientation_error_rad": float(reward._angle(raw["articulations"]["robot__ee_world_quat"])[0])}
        (output / "reward_check.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2), flush=True)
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
