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
# Transit poses around the dips. They use the looser waypoint tolerances, and a
# missed one is credited when the next required stage is completed, so missing a
# transit pose by millimetres does not void the rest of the episode. Dips and the
# grasp stages are required and can never be skipped. target_lift is the final
# stage, so it is loose but has nothing after it to be skipped by.
WAYPOINTS = (3, 5, 6, 8)
# The dip whose precision each stage scores. A dip stage completes as soon as it is
# inside the gate, usually still descending, so its lift stage keeps scoring it:
# going on to the exact depth after passing the gate still pays.
DIP_OF = (-1, -1, -1, 4, 4, 4, 7, 7, 7)


@dataclass
class PipettingRewardConfig:
    position_tolerance: float = 0.02
    xy_tolerance: float = 0.012
    orientation_tolerance: float = 0.35  # radians
    hold_steps: int = 3
    waypoint_position_tolerance: float = 0.04
    waypoint_xy_tolerance: float = 0.025
    waypoint_hold_steps: int = 1
    closed_threshold: float = 0.035  # measured finger opening, metres
    grasp_distance: float = 0.045
    pick_lift: float = 0.04
    drop_distance: float = 0.12
    progress_scale: float = 5.0  # reward per metre of progress
    orientation_scale: float = 0.02  # metres per radian in progress potential
    milestone_bonus: float = 1.0
    success_bonus: float = 5.0
    failure_penalty: float = 5.0
    timeout_penalty: float = 1.0
    time_penalty: float = 0.01  # per second, not per step
    premature_descent_scale: float = 5.0  # per metre
    xy_drift_scale: float = 2.0  # per metre-second
    # Graded dip precision: score = exp(-xy/dip_xy_scale) * exp(-|dz|/dip_depth_scale),
    # paid only for improving the best score of the current dip, so at most
    # dip_precision_bonus per dip. Leaving the dip costs nothing; re-entering pays nothing.
    dip_precision_bonus: float = 2.0
    dip_xy_scale: float = 0.01   # metres
    dip_depth_scale: float = 0.02  # metres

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
        if min(cfg.hold_steps, cfg.waypoint_hold_steps) < 1 or min(
                cfg.xy_tolerance, cfg.position_tolerance, cfg.waypoint_xy_tolerance,
                cfg.waypoint_position_tolerance, cfg.dip_xy_scale, cfg.dip_depth_scale, dt) <= 0 \
                or cfg.dip_precision_bonus < 0:
            raise ValueError("Reward tolerances, hold steps and dt must be positive")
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
        self.skip_hold = torch.zeros_like(self.stage)
        self.dip_of = torch.tensor(DIP_OF, device=pos.device)
        self.dip_best = torch.zeros(len(pos), device=pos.device)  # best precision score this dip
        self.waypoint = torch.tensor([s in WAYPOINTS for s in range(len(STAGES))], device=pos.device)
        # For each stage: the required stage whose completion credits it, else -1.
        self.next_required = torch.tensor([
            next((t for t in range(s + 1, len(STAGES)) if t not in WAYPOINTS), -1)
            if s in WAYPOINTS else -1 for s in range(len(STAGES))], device=pos.device)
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

    def _index(self, stage=None):
        stage = self.stage if stage is None else stage
        return torch.arange(len(stage), device=stage.device), stage.clamp(max=len(STAGES) - 1)

    def _goal(self, stage=None):
        return self.goals[self._index(stage)]

    def _angle(self, quat, stage=None):
        target = self.goal_quats[self._index(stage)]
        dot = (F.normalize(quat, dim=-1) * F.normalize(target, dim=-1)).sum(-1)
        return 2 * dot.abs().clamp(max=1).acos()

    def _hold_needed(self, stage):
        waypoint = self.waypoint[stage.clamp(max=len(STAGES) - 1)]
        return torch.where(waypoint, self.cfg.waypoint_hold_steps, self.cfg.hold_steps)

    def _cost(self, raw):
        pos, quat, _ = _robot(raw)
        return (pos - self._goal()).norm(dim=-1) + self.cfg.orientation_scale * self._angle(quat)

    def features(self, raw, state, remaining):
        """Translation-invariant privileged critic input, including reward memory."""
        pos, _, _ = _robot(raw)
        grasp = self._ee_frame(raw["rigid_objects"]["pipette__grasp_frame"])[..., :3]
        stage = F.one_hot(self.stage.clamp(max=len(STAGES) - 1), len(STAGES)).float()
        rem = torch.full_like(self.hold.float(), float(remaining))
        # Progress toward the next milestone, by holding this stage or a skip target.
        target = self.next_required[self.stage.clamp(max=len(STAGES) - 1)].clamp_min(0)
        hold = torch.maximum(self.hold / self._hold_needed(self.stage),
                             self.skip_hold / self._hold_needed(target)).clamp(max=1).float()
        return torch.cat([state, grasp - pos, self.source - pos, self.target - pos,
                          self._goal() - pos, stage, hold[:, None], rem[:, None]], dim=-1)

    def _measure(self, raw, stage=None):
        """Errors to a stage's goal (default: the current one), and its unmet requirements.

        A requirement the stage does not have is never reported unmet.
        """
        cfg = self.cfg
        stage = self.stage if stage is None else stage
        waypoint = self.waypoint[stage.clamp(max=len(STAGES) - 1)]
        position_tolerance = torch.where(waypoint, cfg.waypoint_position_tolerance, cfg.position_tolerance)
        xy_tolerance = torch.where(waypoint, cfg.waypoint_xy_tolerance, cfg.xy_tolerance)
        pos, quat, opening = _robot(raw)
        objects = raw["rigid_objects"]
        delta = pos - self._goal(stage)
        errors = {
            "position_error_m": delta.norm(dim=-1),
            "xy_error_m": delta[:, :2].norm(dim=-1),
            "z_error_m": delta[:, 2].abs(),
            "orientation_error_rad": self._angle(quat, stage),
            "grasp_distance_m": (pos - self._ee_frame(objects["pipette__grasp_frame"])[..., :3]).norm(dim=-1),
        }
        held = (opening < cfg.closed_threshold) & (errors["grasp_distance_m"] < cfg.grasp_distance)
        lifted = objects["pipette__object_world_pos"][:, 2] > self.pickup_height + cfg.pick_lift
        # Pickup is a retained physical lift, not passage through an exact
        # reset-time EE point. The pipette can settle/rotate before grasping.
        unmet = {
            "position": (stage != 2) & ~(errors["position_error_m"] < position_tolerance),
            "xy_alignment": (stage >= 3) & ~(errors["xy_error_m"] < xy_tolerance),
            "orientation": ~(errors["orientation_error_rad"] < cfg.orientation_tolerance),
            "grasp_held": (stage >= 1) & ~held,
            "lift": (stage == 2) & ~lifted,
        }
        return errors, unmet

    def dip_precision(self, raw, stage=None):
        """Per env: the dip worked toward (-1 if none) and the precision score at its goal."""
        stage = self.stage if stage is None else stage
        dip = self.dip_of[stage.clamp(max=len(STAGES) - 1)]
        pos, _, _ = _robot(raw)
        delta = pos - self._goal(dip.clamp_min(0))
        score = (torch.exp(-delta[:, :2].norm(dim=-1) / self.cfg.dip_xy_scale)
                 * torch.exp(-delta[:, 2].abs() / self.cfg.dip_depth_scale))
        return dip, torch.where(dip >= 0, score, torch.zeros_like(score))

    def diagnose(self, raw):
        """Per env: the stage being attempted, its errors and its unmet requirements."""
        errors, unmet = self._measure(raw)
        return [{
            "stage": STAGES[min(int(stage), len(STAGES) - 1)],
            "errors": {key: float(value[i]) for key, value in errors.items()},
            "unmet": {key: bool(value[i]) for key, value in unmet.items()},
        } for i, stage in enumerate(self.stage)]

    def step(self, raw, active):
        cfg = self.cfg
        pos, _, _ = _robot(raw)
        objects = raw["rigid_objects"]
        stage = self.stage.clone()
        active = active & ~self.success & ~self.failure
        errors, unmet = self._measure(raw)
        xy, distance = errors["xy_error_m"], errors["position_error_m"]
        angle, grasp_dist = errors["orientation_error_rad"], errors["grasp_distance_m"]
        aligned = ~unmet["xy_alignment"]  # this stage's tolerance; approaches are waypoints
        cost = distance + cfg.orientation_scale * angle
        progress = cfg.progress_scale * (self.previous_cost - cost)
        approach = (stage == 3) | (stage == 6)
        descending = (self.last_pos[:, 2] - pos[:, 2]).clamp_min(0)
        early_down = approach & ~aligned
        dipping = (stage == 4) | (stage == 7)
        penalty = (cfg.premature_descent_scale * descending * early_down
                   + cfg.xy_drift_scale * (xy - cfg.xy_tolerance).clamp_min(0) * dipping * self.dt)
        reached = ~torch.stack(list(unmet.values())).any(dim=0)
        # Pay for each improvement of the best precision reached in this dip, while held.
        dip, score = self.dip_precision(raw, stage)
        in_dip = active & (dip >= 0) & ~unmet["grasp_held"]
        gain = torch.where(in_dip, (score - self.dip_best).clamp_min(0), torch.zeros_like(score))
        self.dip_best = torch.where(in_dip, torch.maximum(self.dip_best, score), self.dip_best)
        precision = cfg.dip_precision_bonus * gain
        # Dipping intentionally lowers the object below its pickup height.
        dropped = (stage >= 3) & (grasp_dist > cfg.drop_distance)
        failure = active & dropped
        self.hold = torch.where(active & reached, self.hold + 1, torch.zeros_like(self.hold))
        advance = active & ~failure & (self.hold >= self._hold_needed(stage))
        # A missed waypoint is credited, with any waypoints right after it, once
        # the next required stage meets its own conditions for its own hold steps.
        target = self.next_required[stage.clamp(max=len(STAGES) - 1)]
        can_skip = active & ~failure & ~advance & (target >= 0)
        reached_target = torch.zeros_like(can_skip)
        if can_skip.any():
            _, unmet_target = self._measure(raw, target.clamp_min(0))
            reached_target = ~torch.stack(list(unmet_target.values())).any(dim=0)
        self.skip_hold = torch.where(can_skip & reached_target, self.skip_hold + 1,
                                     torch.zeros_like(self.skip_hold))
        skip = can_skip & (self.skip_hold >= self._hold_needed(target.clamp_min(0)))
        self.stage = torch.where(skip, target + 1, torch.where(advance, stage + 1, stage))
        completed = self.stage - stage  # milestones this step: 1, or more after a skip
        milestone = completed > 0
        self.hold[milestone] = 0
        self.skip_hold[milestone] = 0
        # Completing a dip starts the next one (or none) from a zero best score.
        self.dip_best[self.dip_of[self.stage.clamp(max=len(STAGES) - 1)] != dip] = 0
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
        reward = (progress + precision - penalty - cfg.time_penalty * self.dt
                  + cfg.milestone_bonus * completed + cfg.success_bonus * success
                  - cfg.failure_penalty * failure)
        reward = torch.where(active, reward, torch.zeros_like(reward))
        # Rebase potential AFTER transitions: changing the goal must not pay reward.
        self.previous_cost = self._cost(raw)
        self.last_pos = pos.clone()
        return reward, success | failure, {
            "progress": progress * active, "penalty": penalty * active,
            "dip_precision": precision * active, "dip_precision_score": score,
            "milestone": milestone, "milestones": completed, "waypoint_skipped": skip,
            "success": success, "failure": failure,
            "position_error_m": distance, "xy_error_m": xy, "orientation_error_rad": angle,
            "stage_conditions_met": reached,
        }
