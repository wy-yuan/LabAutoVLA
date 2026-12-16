"""FPO adapter for the installed LeRobot SmolVLA, separate from the BC loss."""

from __future__ import annotations

import inspect

import torch


class SmolVLAFlowActor:
    def __init__(self, vla):
        self.vla = vla
        self.policy = vla.policy
        self.model = self.policy.model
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

    def losses(self, batch, actions, noise, time):
        """Return [B], using identical stored CFM draws for old/new evaluations.

        Use the full sampled H x max_action_dim vector, including nuisance latent
        coordinates. Dimension averaging defines the CFM scale; mode.loss_scale
        controls the exponential scale explicitly. No BC step/gripper weighting.
        eval() disables dropout but does NOT disable parameter gradients.
        """
        self.vla.eval()
        inputs = self._inputs(batch)
        actions = actions.to(self.device)
        noise, time = noise.to(self.device), time.to(self.device)
        if noise.shape[1:] != actions.shape or time.shape != noise.shape[:2]:
            raise ValueError("Expected noise [MC,B,H,D] and time [MC,B]")
        losses = [self.model.forward(*inputs, actions, noise=noise[k], time=time[k])
                  .flatten(1).mean(1) for k in range(noise.shape[0])]
        return torch.stack(losses).mean(0)
