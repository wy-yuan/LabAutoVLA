"""Gradient-noise diagnostics for FPO updates (see docs/fpo_training.md).

Every gradient here is of the FPO policy term only (no BC anchor), taken at the
behavior policy: the old loss is the detached new loss on the same CFM draws, so
the ratio is exactly 1 and the clip is inactive. Parameters are never changed
and `.grad` is cleared afterwards.

Two noise sources enter a batch gradient  g = (1/N) sum_i A_i dL_i:
  data noise  - which states, actions and outcomes this batch of episodes hit;
                shrinks with the number of episodes;
  draw noise  - each dL_i is estimated from K random (noise, time) CFM draws;
                shrinks with N x K.
"""
from __future__ import annotations

import torch

from .fpo import clipped_flow_loss


def trainable_parameters(actor):
    return [p for p in actor.vla.parameters() if p.requires_grad]


def policy_gradient(actor, data, advantage, rows, m, noise=None, time=None, batch_size=None):
    """Policy-term gradient averaged over `rows`: one tensor per trainable parameter.

    noise [N, MC, H, D] and time [N, MC] default to the draws stored at
    collection; pass fresh ones to measure draw noise. Samples are processed in
    chunks of `batch_size` (default m.minibatch_size). Accumulating chunks is
    exact because the objective is a per-sample mean. Memory grows with
    batch_size x MC.
    """
    noise = data["noise"] if noise is None else noise
    time = data["time"] if time is None else time
    params = trainable_parameters(actor)
    for p in params:
        p.grad = None
    for idx in rows.split(batch_size or m.minibatch_size):
        new_loss = actor.losses({k: v[idx] for k, v in data["batch"].items()}, data["actions"][idx],
                                noise[idx].transpose(0, 1), time[idx].transpose(0, 1))
        loss, _ = clipped_flow_loss(new_loss, new_loss.detach(), advantage[idx].to(actor.device),
                                    m.clip_ratio, m.loss_scale)
        (loss * (len(idx) / len(rows))).backward()  # mean over all of `rows`
    grads = [torch.zeros_like(p) if p.grad is None else p.grad.detach().clone() for p in params]
    for p in params:
        p.grad = None
    return grads


def gradient_cosine(a, b, scale=None):
    """Cosine between two gradients given as lists of tensors; None if either is zero.

    `scale` (same structure) multiplies coordinates first, e.g. Adam's
    1/(sqrt(v)+eps) to compare the directions Adam would actually step in.
    """
    if scale is not None:
        a = [x * s for x, s in zip(a, scale)]
        b = [y * s for y, s in zip(b, scale)]
    dot = torch.stack([torch.dot(x.reshape(-1), y.reshape(-1)) for x, y in zip(a, b)]).sum()
    norm_a = torch.stack([x.square().sum() for x in a]).sum().sqrt()
    norm_b = torch.stack([y.square().sum() for y in b]).sum().sqrt()
    if norm_a == 0 or norm_b == 0:
        return None
    return float(dot / (norm_a * norm_b))


def half_gradients(actor, data, advantage, m, noise=None, time=None, batch_size=None):
    """Policy gradients of the even- and odd-numbered envs: two independent sets of episodes.

    Each env runs one episode per batch. Advantages are re-centered within each
    half. Every sample's gradient shares the direction of the mean CFM loss;
    with batch-wide centering it would enter the halves with opposite signs (the
    half means cancel), biasing their cosine negative and adding noise, although
    the full-batch gradient does not contain it. Cosine ignores scale, so only
    the centering matters. Returns None with fewer than two envs.
    """
    envs = data["env"].unique()
    if len(envs) < 2:
        return None
    grads = []
    for group in (envs[0::2], envs[1::2]):
        rows = torch.isin(data["env"], group).nonzero().flatten()
        centered = advantage.clone()
        centered[rows] -= advantage[rows].mean()
        grads.append(policy_gradient(actor, data, centered, rows, m, noise, time, batch_size))
    return grads


def half_gradient_cosine(actor, data, advantage, m):
    """cos(g_even, g_odd) on the stored draws: E[cos] ~ |G|^2 / (|G|^2 + noise of a half).

    ~0 means the batch gradient is dominated by noise. The split is deterministic
    and uses no RNG, so enabling it in update() leaves training unchanged.
    """
    halves = half_gradients(actor, data, advantage, m)
    return None if halves is None else gradient_cosine(*halves)


def fresh_draws(count, mc_samples, action_shape, generator):
    """New CFM draws, distributed like draw_loss_samples() and laid out as stored:
    noise [N, MC, *action_shape] ~ N(0, 1), time [N, MC] ~ U(0, 1)."""
    noise = torch.randn((count, mc_samples, *action_shape), generator=generator)
    time = torch.rand((count, mc_samples), generator=generator)
    return noise, time


def adam_scale(optimizer, params):
    """Adam's per-coordinate step scale 1/(sqrt(v_hat)+eps) from an optimizer state; None if unset."""
    group = optimizer.param_groups[0]
    beta2, eps = group["betas"][1], group["eps"]
    scale = []
    for p in params:
        state = optimizer.state.get(p)
        if not state or "exp_avg_sq" not in state:
            return None
        v = state["exp_avg_sq"]
        if v.shape != p.shape:
            raise ValueError("Optimizer state does not match the actor's trainable parameters")
        v_hat = v / (1 - beta2 ** float(state["step"]))
        scale.append(1.0 / (v_hat.sqrt() + eps))
    return scale


def _mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def measure_batch(actor, data, advantage, m, mc_values, generator, scale=None, graph_budget=64):
    """Draw noise and data noise of one batch's policy gradient, for each MC count K.

    resample_cosine: cosine of two full-batch gradients that differ ONLY in
        their CFM draws:  ~ |D|^2 / (|D|^2 + |M_K|^2), with D the part fixed by
        the batch data and M_K the draw noise (|M_K|^2 ~ 1/K).
    half_cosine: cos(g_even, g_odd) as logged in training, averaged over both
        draw sets; one batch gives a very noisy value.
    `_adam` variants weight coordinates by `scale` (Adam's step sizes).
    `graph_budget` caps samples x K per forward/backward (training: 32 x 2 = 64).
    """
    count = len(advantage)
    rows = torch.arange(count)
    shape = tuple(data["actions"].shape[1:])
    out = {}
    for k in mc_values:
        batch_size = max(1, graph_budget // k)
        draws = [fresh_draws(count, k, shape, generator) for _ in range(2)]
        full = [policy_gradient(actor, data, advantage, rows, m, noise, time, batch_size)
                for noise, time in draws]
        result = {"resample_cosine": gradient_cosine(*full)}
        if scale is not None:
            result["resample_cosine_adam"] = gradient_cosine(*full, scale=scale)
        del full
        halves = [half_gradients(actor, data, advantage, m, noise, time, batch_size) for noise, time in draws]
        halves = [h for h in halves if h is not None]
        result["half_cosine"] = _mean([gradient_cosine(*h) for h in halves])
        if scale is not None:
            result["half_cosine_adam"] = _mean([gradient_cosine(*h, scale=scale) for h in halves])
        out[k] = result
    return out


def summarize_noise(batches, mc_values):
    """Average per-batch results ({K: metrics}) and turn resample cosines into noise shares.

    With c = resample cosine at the smallest K (K0):
      draw_noise_share       = 1 - c: fraction of the gradient's energy from the draws;
      energy_left_at_K1      = c + (1 - c) K0/K1: energy left after raising K0 -> K1
                               (the data part stays, the draw part shrinks as 1/K);
      predicted_cosine_at_K1 = c / energy_left_at_K1, to check against the measured value.
    Because the signal is a small part of the gradient, the energy is mostly noise.
    Raising the number of episodes n-fold shrinks BOTH parts: energy left ~ 1/n.
    """
    k0, k1 = min(mc_values), max(mc_values)
    summary = {"by_mc_samples": {}}
    for k in mc_values:
        keys = sorted({key for b in batches for key in b[k]})
        summary["by_mc_samples"][k] = {key: _mean([b[k].get(key) for b in batches]) for key in keys}
    for suffix in ("", "_adam"):
        c0 = summary["by_mc_samples"][k0].get("resample_cosine" + suffix)
        if c0 is None or k1 == k0:
            continue
        left = c0 + (1 - c0) * k0 / k1
        summary["derived" + suffix] = {
            "k0": k0, "k1": k1,
            "draw_noise_share": 1 - c0,
            "energy_left_at_k1": left,
            "predicted_cosine_at_k1": c0 / left,
            "measured_cosine_at_k1": summary["by_mc_samples"][k1].get("resample_cosine" + suffix),
        }
    return summary
