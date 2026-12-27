"""FPO adapter for the installed LeRobot SmolVLA, separate from the BC loss."""

from __future__ import annotations

import copy
import inspect
from pathlib import Path

import torch


class SmolVLAFlowActor:
    def __init__(self, vla, loss_steps=None, loss_dims=None):
        """loss_steps/loss_dims: CFM-loss window [:steps, :dims]; None keeps the full chunk."""
        self.vla = vla
        self.policy = vla.policy
        self.model = self.policy.model
        self.loss_steps, self.loss_dims = loss_steps, loss_dims
        self.reference = None
        if getattr(vla.cfg, "adapt_to_pi_aloha", False):
            raise ValueError("FPO currently supports the native Matterix action convention only")
        rtc = getattr(vla.cfg, "rtc_config", None)
        if rtc is not None and getattr(rtc, "enabled", False):
            raise ValueError("Disable RTC for synchronous FPO collection")
        if not {"noise", "time"}.issubset(inspect.signature(self.model.forward).parameters):
            raise RuntimeError("Installed SmolVLA must support forward(..., noise=, time=)")

    @property
    def device(self):
        return self.vla._device

    def prepare(self, obs):
        """Preprocess observations only; sampled actions already live in model space."""
        batch = {"observation.state": obs["state"].to(self.device), "task": obs["task"]}
        for key, value in obs["images"].items():
            batch[f"observation.images.{key}"] = value.to(self.device)
        processed = self.vla.preprocess_batch(batch)
        # Only tensor inputs are needed after tokenization. Clone simulator-backed data.
        return {k: v.detach().clone() for k, v in processed.items() if isinstance(v, torch.Tensor)}

    def _inputs(self, batch):
        batch = self.vla._move_to_device(batch)
        images, masks = self.policy.prepare_images(batch)
        return (images, masks, batch["observation.language.tokens"],
                batch["observation.language.attention_mask"], self.policy.prepare_state(batch))

    @torch.no_grad()
    def sample(self, batch):
        # Keep ALL chunk steps and max_action_dim latent coordinates. The complete
        # sampled vector is the RL action; the environment consumes its prefix.
        # Re-padding/round-tripping decoded actions would change the scored sample.
        self.vla.eval()
        return self.model.sample_actions(*self._inputs(batch)).detach()

    @torch.no_grad()
    def decode(self, sample, current_state):
        from vla.models.smolvla import actions_to_absolute

        action_dim = int(self.vla.cfg.action_feature.shape[0])
        # Postprocessors are guaranteed to handle [B,A]; flatten chunks explicitly.
        b, h = sample.shape[:2]
        actions = self.vla.postprocess_action(sample[..., :action_dim].reshape(b * h, action_dim).clone())
        actions = actions.reshape(b, h, -1)
        if self.vla.use_relative_actions:
            actions = actions_to_absolute(actions, current_state[:, :9].to(actions.device))
        return actions

    def draw_loss_samples(self, actions, mc_samples):
        # Uniform flow time as in original FPO; distinct from the sampler's noise.
        noise = torch.randn((mc_samples, *actions.shape), device=actions.device)
        time = torch.rand((mc_samples, actions.shape[0]), device=actions.device)
        return noise, time

    def attach_reference(self, bc_checkpoint):
        """Freeze a copy of the BC flow for the anchor term.

        Non-trainable tensors (frozen VLM/vision) are shared, not copied; the
        trainable ones are loaded from the BC checkpoint, so the reference is the
        BC policy even when training resumes from an FPO checkpoint.
        """
        from safetensors.torch import load_file

        trainable = [n for n, p in self.model.named_parameters() if p.requires_grad]
        if not trainable:
            raise ValueError("BC anchor needs trainable parameters")
        shared = {id(p): p for p in self.model.parameters() if not p.requires_grad}
        reference = copy.deepcopy(self.model, shared)
        state = load_file(str(Path(bc_checkpoint) / "model.safetensors"))
        missing = [n for n in trainable if f"model.{n}" not in state]
        if missing:
            raise KeyError(f"BC checkpoint lacks trainable parameters, e.g. {missing[:3]}")
        params = dict(reference.named_parameters())
        with torch.no_grad():
            for name in trainable:
                params[name].copy_(state[f"model.{name}"])
        self.reference = reference.requires_grad_(False).eval()

    def _window(self, x):
        return x[:, :self.loss_steps, :self.loss_dims]

    def _flow(self, model, inputs, actions, noise, time):
        """Per-draw windowed CFM losses [MC,B] and predicted velocities [MC,B,h,d]."""
        velocities = []
        # v_t is the output of action_out_proj inside forward(); capture it
        # instead of re-implementing LeRobot's forward pass.
        hook = model.action_out_proj.register_forward_hook(lambda _m, _i, out: velocities.append(out))
        try:
            losses = [self._window(model.forward(*inputs, actions, noise=noise[k], time=time[k]))
                      .flatten(1).mean(1) for k in range(noise.shape[0])]
        finally:
            hook.remove()
        if len(velocities) != noise.shape[0]:
            raise RuntimeError("Expected one action_out_proj call per CFM draw")
        return torch.stack(losses), torch.stack([self._window(v) for v in velocities])

    def losses(self, batch, actions, noise, time, anchor=False):
        """Return CFM loss [B] (and, with anchor=True, the BC anchor [B]).

        Identical stored draws are used for old/new evaluations. The loss covers
        loss_steps x loss_dims of the sampled chunk: by default the executed
        steps and the real action dimensions, i.e. what the environment saw.
        mode.loss_scale sets the exponential scale. No BC step/gripper weighting.
        Anchor = mean squared difference between this flow's velocity and the
        frozen BC flow's velocity at the same (observation, x_t, t).
        eval() disables dropout but does NOT disable parameter gradients.
        """
        self.vla.eval()
        inputs = self._inputs(batch)
        actions = actions.to(self.device)
        noise, time = noise.to(self.device), time.to(self.device)
        if noise.shape[1:] != actions.shape or time.shape != noise.shape[:2]:
            raise ValueError("Expected noise [MC,B,H,D] and time [MC,B]")
        losses, velocity = self._flow(self.model, inputs, actions, noise, time)
        if not anchor:
            return losses.mean(0)
        if self.reference is None:
            raise RuntimeError("Call attach_reference() before requesting the BC anchor")
        with torch.no_grad():
            _, reference = self._flow(self.reference, inputs, actions, noise, time)
        drift = (velocity - reference).square().flatten(2).mean(2).mean(0)
        return losses.mean(0), drift
