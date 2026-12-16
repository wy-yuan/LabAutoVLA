"""Geometric pipetting reward, not a measurement of liquid transfer.

Uses the same world-frame EE targets as the scripted workflow. Milestones are
latched once per episode; alignment requires consecutive physical control steps.
The actor receives neither stage labels nor privileged object poses.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F


STAGES = ("pre_grasp", "grasp", "pick_lift", "source_approach", "source_dip",
          "source_lift", "target_approach", "target_dip", "target_lift")


@dataclass
class PipettingRewardConfig:
    position_tolerance: float = 0.02
    xy_tolerance: float = 0.012
    orientation_tolerance: float = 0.35  # radians
    hold_steps: int = 3
    closed_threshold: float = 0.035  # measured finger opening, metres
    grasp_distance: float = 0.045
    pick_lift: float = 0.04
    drop_distance: float = 0.12
    progress_scale: float = 5.0  # reward per metre of progress
    orientation_scale: float = 0.02  # metres per radian in progress potential
    milestone_bonus: float = 1.0
    success_bonus: float = 5.0
    failure_penalty: float = 3.0
    timeout_penalty: float = 1.0
    time_penalty: float = 0.01  # per second, not per step
    premature_descent_scale: float = 5.0  # per metre
    xy_drift_scale: float = 2.0  # per metre-second

    def __post_init__(self):
        if not math.isfinite(self.timeout_penalty) or self.timeout_penalty <= 0:
            raise ValueError("timeout_penalty must be finite and positive")


def _robot(raw):
    a = raw["articulations"]
    return (a["robot__ee_world_pos"], a["robot__ee_world_quat"],
            a["robot__gripper_pos"].abs().mean(-1))


class PipettingReward:
    def __init__(self, cfg: PipettingRewardConfig, *, aspirate_depth, dispense_depth,
                 lift_height, dt, grasp_to_ee_offset=None):
        if cfg.hold_steps < 1 or min(cfg.xy_tolerance, cfg.position_tolerance, dt) <= 0:
            raise ValueError("Reward tolerances, hold_steps and dt must be positive")
        self.cfg, self.dt = cfg, float(dt)
        self.depths = (float(aspirate_depth), float(dispense_depth), float(lift_height))
        self.grasp_to_ee_offset = grasp_to_ee_offset

    @classmethod
    def from_env(cls, env, cfg: PipettingRewardConfig):
        workflow = env.cfg.workflows["pipette_liquid"]
        return cls(
            cfg,
            aspirate_depth=workflow.aspirate_depth,
            dispense_depth=workflow.dispense_depth,
            lift_height=workflow.lift_height,
            dt=env.step_dt,
            grasp_to_ee_offset=workflow.action_space_info.grasp_to_ee_offset,
        )

    def _ee_frame(self, pose):
        """Match MoveToFrame: world_T_ee = world_T_frame @ frame_T_ee."""
        if self.grasp_to_ee_offset is None:
            return pose.clone()
        from vla.models.smolvla import _quat_mul, _quat_to_matrix

        offset_pos, offset_quat = self.grasp_to_ee_offset
        position = pose[:, :3] + (_quat_to_matrix(pose[:, 3:7]) @
                                  pose.new_tensor(offset_pos).view(3, 1)).squeeze(-1)
        orientation = _quat_mul(pose[:, 3:7], pose.new_tensor(offset_quat).expand(len(pose), -1))
        return torch.cat([position, orientation], dim=-1)

    def reset(self, raw):
        pos, _, _ = _robot(raw)
        objects = raw["rigid_objects"]
        self.stage = torch.zeros(len(pos), dtype=torch.long, device=pos.device)
        self.hold = torch.zeros_like(self.stage)
        self.initial_pipette = objects["pipette__object_world_pos"].clone()
        self.pickup_height = self.initial_pipette[:, 2].clone()
        source = self._ee_frame(objects["source_beaker__liquid_approach_frame"])
        target = self._ee_frame(objects["target_beaker__liquid_approach_frame"])
        pre = self._ee_frame(objects["pipette__pre_grasp_frame"])
        grasp = self._ee_frame(objects["pipette__grasp_frame"])
        lifted = self._ee_frame(objects["pipette__post_grasp_frame"])
        self.source, self.target = source[:, :3], target[:, :3]
        self.goal_quats = torch.stack([pre[:, 3:], grasp[:, 3:], lifted[:, 3:],
                                       source[:, 3:], source[:, 3:], source[:, 3:],
                                       target[:, 3:], target[:, 3:], target[:, 3:]], dim=1)
        source_dip, target_dip = self.source.clone(), self.target.clone()
        source_dip[:, 2] -= self.depths[0]
        target_dip[:, 2] -= self.depths[1]
        source_lift, target_lift = source_dip.clone(), target_dip.clone()
        source_lift[:, 2] += self.depths[2]
        target_lift[:, 2] += self.depths[2]
        self.goals = torch.stack([pre[:, :3], grasp[:, :3], lifted[:, :3], self.source, source_dip,
                                  source_lift, self.target, target_dip, target_lift], dim=1)
        self.last_pos = pos.clone()
        self.previous_cost = self._cost(raw)
        self.success = torch.zeros(len(pos), dtype=torch.bool, device=pos.device)
        self.failure = torch.zeros_like(self.success)

    def _goal(self):
        return self.goals[torch.arange(len(self.stage), device=self.stage.device),
                          self.stage.clamp(max=len(STAGES) - 1)]

    def _angle(self, quat):
        target = self.goal_quats[torch.arange(len(self.stage), device=self.stage.device),
                                 self.stage.clamp(max=len(STAGES) - 1)]
        dot = (F.normalize(quat, dim=-1) * F.normalize(target, dim=-1)).sum(-1)
        return 2 * dot.abs().clamp(max=1).acos()

    def _cost(self, raw):
        pos, quat, _ = _robot(raw)
        return (pos - self._goal()).norm(dim=-1) + self.cfg.orientation_scale * self._angle(quat)

    def features(self, raw, state, remaining):
        """Translation-invariant privileged critic input, including reward memory."""
        pos, _, _ = _robot(raw)
        grasp = self._ee_frame(raw["rigid_objects"]["pipette__grasp_frame"])[..., :3]
        stage = F.one_hot(self.stage.clamp(max=len(STAGES) - 1), len(STAGES)).float()
        rem = torch.full_like(self.hold.float(), float(remaining))
        return torch.cat([state, grasp - pos, self.source - pos, self.target - pos,
                          self._goal() - pos, stage,
                          (self.hold.float() / self.cfg.hold_steps)[:, None], rem[:, None]], dim=-1)

    def step(self, raw, active):
        cfg = self.cfg
        pos, quat, opening = _robot(raw)
        objects = raw["rigid_objects"]
        stage = self.stage.clone()
        active = active & ~self.success & ~self.failure
        delta = pos - self._goal()
        xy = delta[:, :2].norm(dim=-1)
        distance = delta.norm(dim=-1)
        angle = self._angle(quat)
        near = distance < cfg.position_tolerance
        aligned = xy < cfg.xy_tolerance
        oriented = angle < cfg.orientation_tolerance
        grasp_dist = (pos - self._ee_frame(objects["pipette__grasp_frame"])[..., :3]).norm(dim=-1)
        held = (opening < cfg.closed_threshold) & (grasp_dist < cfg.grasp_distance)
        lifted = objects["pipette__object_world_pos"][:, 2] > self.pickup_height + cfg.pick_lift
        cost = distance + cfg.orientation_scale * angle
        progress = cfg.progress_scale * (self.previous_cost - cost)
        approach = (stage == 3) | (stage == 6)
        descending = (self.last_pos[:, 2] - pos[:, 2]).clamp_min(0)
        early_down = approach & ~aligned
        dipping = (stage == 4) | (stage == 7)
        penalty = (cfg.premature_descent_scale * descending * early_down
                   + cfg.xy_drift_scale * (xy - cfg.xy_tolerance).clamp_min(0) * dipping * self.dt)
        reached = near & oriented
        reached &= torch.where(stage >= 1, held, torch.ones_like(held))
        # Pickup is a retained physical lift, not passage through an exact
        # reset-time EE point. The pipette can settle/rotate before grasping.
        reached = torch.where(stage == 2, held & lifted & oriented, reached)
        reached &= torch.where(stage >= 3, aligned, torch.ones_like(aligned))
        # Dipping intentionally lowers the object below its pickup height.
        dropped = (stage >= 3) & (grasp_dist > cfg.drop_distance)
        failure = active & dropped
        self.hold = torch.where(active & reached, self.hold + 1, torch.zeros_like(self.hold))
        milestone = active & ~failure & (self.hold >= cfg.hold_steps)
        self.stage += milestone.long()
        self.hold[milestone] = 0
        # Latch pickup goals on stage entry, as MoveToFrame does on activation.
        # Freezing them at env.reset mislabels expert grasps after gravity settling.
        for previous_stage, next_stage, frame_name in (
            (0, 1, "pipette__grasp_frame"), (1, 2, "pipette__post_grasp_frame")
        ):
            entered = milestone & (stage == previous_stage)
            pose = self._ee_frame(objects[frame_name])
            self.goals[entered, next_stage] = pose[entered, :3]
            self.goal_quats[entered, next_stage] = pose[entered, 3:7]
        entered_lift = milestone & (stage == 1)
        self.pickup_height[entered_lift] = objects["pipette__object_world_pos"][entered_lift, 2]
        success = milestone & (self.stage == len(STAGES))
        self.success |= success
        self.failure |= failure
        reward = (progress - penalty - cfg.time_penalty * self.dt
                  + cfg.milestone_bonus * milestone + cfg.success_bonus * success
                  - cfg.failure_penalty * failure)
        reward = torch.where(active, reward, torch.zeros_like(reward))
        # Rebase potential AFTER transitions: changing the goal must not pay reward.
        self.previous_cost = self._cost(raw)
        self.last_pos = pos.clone()
        return reward, success | failure, {
            "progress": progress * active, "penalty": penalty * active,
            "milestone": milestone, "success": success, "failure": failure,
            "position_error_m": distance, "xy_error_m": xy, "orientation_error_rad": angle,
            "stage_conditions_met": reached,
        }
