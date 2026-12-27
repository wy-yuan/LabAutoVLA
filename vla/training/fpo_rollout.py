"""Synchronous on-policy chunk collector. Finished envs wait for the whole batch."""

from __future__ import annotations

import math

import torch

from .fpo import chunk_gae


def summarize_timeouts(diagnoses):
    """Group final-step diagnoses by stuck stage: mean errors, fraction unmet."""
    groups = {}
    for item in diagnoses:
        groups.setdefault(item["stage"], []).append(item)
    return {stage: {
        "count": len(items),
        **{key: sum(x["errors"][key] for x in items) / len(items) for key in items[0]["errors"]},
        "unmet_fraction": {key: sum(x["unmet"][key] for x in items) / len(items)
                           for key in items[0]["unmet"]},
    } for stage, items in groups.items()}


def hold_actions(actions, state, active):
    if actions.shape[-1] != 8:
        raise ValueError("FPO Matterix collector requires 8D xyz/quaternion/gripper actions")
    hold = torch.cat([state[:, :7], state[:, 7:9].abs().mean(-1, keepdim=True)
                      .div(0.04).clamp(0, 1)], dim=-1).to(actions)
    return torch.where(active.to(actions.device)[:, None], actions, hold)


class ChunkCollector:
    def __init__(self, env, actor, critic, reward, *, max_steps, execute_steps,
                 mc_samples, gamma, gae_lambda, timeout_penalty):
        self.env, self.actor, self.critic, self.reward = env, actor, critic, reward
        self.max_steps, self.execute_steps, self.mc_samples = max_steps, execute_steps, mc_samples
        self.gamma, self.gae_lambda = gamma, gae_lambda
        self.timeout_penalty = float(timeout_penalty)
        if not math.isfinite(self.timeout_penalty) or self.timeout_penalty <= 0:
            raise ValueError("timeout_penalty must be finite and positive")
        if env.unwrapped.cfg.auto_reset:
            raise ValueError("FPO collector requires auto_reset=False to preserve terminal observations")
        if not 1 <= execute_steps <= actor.vla.cfg.chunk_size:
            raise ValueError("execute_steps must lie in [1, chunk_size]")

    @torch.no_grad()
    def collect(self, *, training=True, seed=None):
        obs, _ = self.env.reset(**({"seed": seed} if seed is not None else {}))
        self.actor.vla.reset()
        raw = self.env.unwrapped.obs_buf
        self.reward.reset(raw)
        # Matterix observations may reside on CPU even when physics/actor use CUDA.
        device = obs["state"].device
        n = self.env.unwrapped.num_envs
        active = torch.ones(n, device=device, dtype=torch.bool)
        episode_returns = torch.zeros(n, device=device)
        episode_steps = torch.zeros(n, device=device, dtype=torch.long)
        progress_total = torch.zeros(n, device=device)
        penalty_total = torch.zeros(n, device=device)
        precision_total = torch.zeros(n, device=device)
        timeout_total = torch.zeros(n, device=device)
        timed_out = torch.zeros_like(active)
        timeout_diagnoses = []
        records = []
        step = 0
        while step < self.max_steps and active.any():
            valid = active.clone()
            batch = self.actor.prepare(obs)
            features = self.reward.features(raw, obs["state"], 1 - step / self.max_steps).clone()
            values = self.critic(features.to(self.actor.device)).to(device)
            sample = self.actor.sample(batch)
            actions = self.actor.decode(sample, obs["state"])
            if not torch.isfinite(sample[active.to(sample.device)]).all() or not torch.isfinite(actions[active.to(actions.device)]).all():
                raise FloatingPointError("Non-finite sampled action")
            if training:
                # Behavior CFM losses are computed in update() from these stored draws.
                noise, time = self.actor.draw_loss_samples(sample, self.mc_samples)
            rewards = torch.zeros(n, device=device)
            durations = torch.zeros(n, device=device, dtype=torch.long)
            terminated = torch.zeros_like(active)
            next_values = torch.zeros(n, device=device)
            for k in range(min(self.execute_steps, self.max_steps - step)):
                executing = active.clone()
                command = hold_actions(actions[:, k], obs["state"], active)
                # no_grad, NOT inference_mode: simulator state must remain writable.
                obs, _, env_term, env_trunc, _ = self.env.step(command)
                raw = self.env.unwrapped.obs_buf
                reward, task_term, reward_info = self.reward.step(raw, executing)
                progress_total += reward_info.get("progress", 0)
                penalty_total += reward_info.get("penalty", 0)
                precision_total += reward_info.get("dip_precision", 0)
                step += 1
                term = (torch.as_tensor(env_term, device=device).bool().flatten() | task_term) & executing
                timeout = torch.as_tensor(env_trunc, device=device).bool().flatten() & executing & ~term
                if step >= self.max_steps:
                    timeout |= executing & ~term
                reward = reward * executing
                # Keep earned progress: it telescopes within once-only stages, so
                # stalling cannot farm it, and a deeper timeout scores higher.
                cost = timeout * self.timeout_penalty
                reward = reward - cost
                timeout_total += cost
                timed_out |= timeout
                if timeout.any():
                    # Record now: finished envs keep simulating under hold commands.
                    diagnoses = self.reward.diagnose(raw)
                    timeout_diagnoses += [diagnoses[i] for i in timeout.nonzero().flatten().tolist()]
                rewards += (self.gamma ** durations) * reward
                episode_returns += reward
                durations += executing.long()
                episode_steps += executing.long()
                # Either deadline ends the task. There is no continuation value.
                finished = term | timeout
                terminated |= finished
                active &= ~finished
                if not active.any():
                    break
            if active.any():
                next_features = self.reward.features(raw, obs["state"], 1 - step / self.max_steps)
                next_values[active] = self.critic(next_features.to(self.actor.device)).to(device)[active]
            if training:
                records.append({
                    "batch": {key: value.cpu() for key, value in batch.items()},
                    "actions": sample.cpu(), "noise": noise.transpose(0, 1).cpu(),
                    "time": time.transpose(0, 1).cpu(),
                    "features": features.cpu(), "values": values.cpu(),
                    "next_values": next_values.cpu(), "rewards": rewards.cpu(),
                    "durations": durations.cpu(), "terminated": terminated.cpu(),
                    "valid": valid.cpu(),
                })
        metrics = {
            "rollout_env_steps": int(episode_steps.sum()),
            "episode_return": float(episode_returns.mean()),
            "episode_length": float(episode_steps.float().mean()),
            "geometric_success_rate": float(self.reward.success.float().mean()),
            "failure_rate": float(self.reward.failure.float().mean()),
            "timeout_rate": float(timed_out.float().mean()),
            "mean_completed_stages": float(self.reward.stage.float().mean()),
            "progress_reward": float(progress_total.mean()),
            "motion_penalty": float(penalty_total.mean()),
            "dip_precision_reward": float(precision_total.mean()),
            "timeout_penalty": float(timeout_total.mean()),
            "timeout_by_stage": summarize_timeouts(timeout_diagnoses),
        }
        if not training:
            return None, metrics
        stack = lambda key: torch.stack([r[key] for r in records])
        terminal = stack("terminated")
        adv, returns = chunk_gae(
            stack("rewards"), stack("values"), stack("next_values"), stack("durations"),
            terminal, torch.zeros_like(terminal), stack("valid"), self.gamma, self.gae_lambda,
        )
        valid_flat = stack("valid").flatten()
        data = {key: torch.cat([r[key] for r in records])[valid_flat] for key in (
            "actions", "noise", "time", "features", "values", "durations")}
        data["batch"] = {key: torch.cat([r["batch"][key] for r in records])[valid_flat]
                         for key in records[0]["batch"]}
        data["advantage"] = adv.flatten()[valid_flat]
        data["returns"] = returns.flatten()[valid_flat]
        # Records are [decision][env]; each env runs one episode per collect().
        data["env"] = torch.arange(n).repeat(len(records))[valid_flat]
        return data, metrics
