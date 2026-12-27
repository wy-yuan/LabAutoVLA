"""Record FPO's pipetting milestones during a standalone policy rollout."""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import TextIO

import torch

from .pipetting_reward import STAGES, PipettingReward


class PipettingEvaluation:
    def __init__(self, reward: PipettingReward, step_log: TextIO):
        self.reward = reward
        self.step_log = step_log
        self.episodes: list[dict] = []

    def reset_batch(self, raw, batch_size: int) -> None:
        self.reward.reset(raw)
        start = len(self.episodes)
        self.episodes.extend({
            "episode_index": start + env_index,
            "env_index": env_index,
            "completed_stages": 0,
            "stage_completed_at_step": dict.fromkeys(STAGES),
        } for env_index in range(batch_size))
        self.batch_start = start

    @torch.no_grad()
    def record_step(self, raw, active, terminated, truncated, step: int, *, at_step_limit: bool):
        _, task_done, info = self.reward.step(raw, active.to(self.reward.stage.device))
        geometric_success = self.reward.success.cpu()
        failed = self.reward.failure.cpu()
        completed = self.reward.stage.tolist()
        hold = self.reward.hold.tolist()
        conditions_met = info["stage_conditions_met"].tolist()
        error_keys = ("position_error_m", "xy_error_m", "orientation_error_rad", "dip_precision_score")
        errors = torch.stack([info[key] for key in error_keys], dim=-1).tolist()
        finished = active & (task_done.cpu() | terminated | truncated | at_step_limit)

        for env_index in active.nonzero(as_tuple=True)[0].tolist():
            episode = self.episodes[self.batch_start + env_index]
            stage_before = STAGES[episode["completed_stages"]]
            count = completed[env_index]
            # A skip completes a required stage and credits the waypoints before it.
            completed_now = list(STAGES[episode["completed_stages"]:count])
            for stage in completed_now:
                episode["stage_completed_at_step"][stage] = step
            milestone = completed_now[-1] if completed_now else None
            credited_waypoints = completed_now[:-1]
            next_stage = STAGES[count] if count < len(STAGES) else None
            success = bool(geometric_success[env_index])
            failure = bool(failed[env_index])
            if success:
                end_reason = "geometric_success"
            elif failure:
                end_reason = "pipette_drop"
            elif terminated[env_index]:
                end_reason = "env_terminated"
            elif truncated[env_index]:
                end_reason = "env_timeout"
            elif at_step_limit:
                end_reason = "max_steps"
            else:
                end_reason = None
            timed_out = end_reason in ("env_timeout", "max_steps")
            episode.update(steps=step, completed_stages=count, next_stage=next_stage,
                           geometric_success=success, failure=failure, timed_out=timed_out,
                           end_reason=end_reason)
            self.step_log.write(json.dumps({
                "episode_index": episode["episode_index"], "env_index": env_index,
                "step": step, "stage_before": stage_before, "next_stage": next_stage,
                "milestone": milestone, "credited_waypoints": credited_waypoints,
                "completed_stages": count, "hold_steps": hold[env_index],
                "stage_conditions_met": conditions_met[env_index],
                "geometric_success": success, "failure": failure, "timed_out": timed_out,
                "end_reason": end_reason,
                **dict(zip(error_keys, errors[env_index])),
            }, allow_nan=False) + "\n")
        return finished, geometric_success

    def metrics(self) -> dict[str, float]:
        count = len(self.episodes)
        return {
            "geometric_success_rate": sum(ep["geometric_success"] for ep in self.episodes) / count,
            "failure_rate": sum(ep["failure"] for ep in self.episodes) / count,
            "timeout_rate": sum(ep["timed_out"] for ep in self.episodes) / count,
            "mean_completed_stages": sum(ep["completed_stages"] for ep in self.episodes) / count,
        }

    def report(self, metrics: dict[str, float]) -> dict:
        counts = {
            stage: sum(ep["stage_completed_at_step"][stage] is not None for ep in self.episodes)
            for stage in STAGES
        }
        return {"metrics": metrics, "stage_order": list(STAGES), "reward_config": asdict(self.reward.cfg),
                "stage_completion_counts": counts,
                "stage_completion_rates": {stage: n / len(self.episodes) for stage, n in counts.items()},
                "episodes": self.episodes}
