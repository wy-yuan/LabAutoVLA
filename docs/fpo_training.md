# SmolVLA FPO training

This implements the loss-ratio method from [Flow Matching Policy Gradients,
McAllister et al.](https://arxiv.org/abs/2507.21053), Algorithm 1. It does not
implement the separate frozen-base/latent-actor VLA method also called FPO.

## Start training

Run from the repository root using your existing Isaac Sim Python environment
(`isaacpython` is your shell alias for Isaac Sim's `python.sh`). Use a **local BC
checkpoint directory with both normalization processors**, matching the 24D
observation layout and xyz/rotation-6D/gripper action representation.

```bash
isaacpython scripts/train.py mode=rl \
  mode.bc_ckpt=outputs/20261001_083142_smolvla_bc_pipette_liquid/ckpt_step080000 \
  mode.execute_steps=80 mode.total_env_steps=200000
```

Set `mode.execute_steps` explicitly: this checkpoint saves `n_action_steps=10`,
which is what `null` would use, while its BC policy performs best when 80 steps
of each chunk are executed. The other defaults (16 envs, 4 MC draws, minibatch 32)
are in `configs/mode/rl.yaml`; see "Reset and memory" before raising them.

The path above is an existing compatible checkpoint, not a claim that it is your
best checkpoint. Replace it with the BC policy you want to improve. No LeRobot
dataset conversion is required: this trainer collects fresh online experience.
`dataset.*` in the top-level train config is not consumed by FPO.

For a short integration check (not an experiment measuring task performance):

```bash
isaacpython scripts/train.py mode=rl \
  mode.bc_ckpt=outputs/20261001_083142_smolvla_bc_pipette_liquid/ckpt_step080000 \
  mode.num_envs=2 mode.max_steps=6 mode.execute_steps=3 \
  mode.total_env_steps=12 mode.mc_samples=1 mode.update_epochs=1 \
  mode.eval_every=1 output_dir=outputs/diagnostics/fpo_smoke
```

The first evaluation runs before learning. Each training iteration then collects
one complete parallel batch of episodes, updates actor/critic, and discards the
experience. `total_env_steps` counts active physical control transitions, summed
over environments; it excludes evaluation and waiting environments. The last
batch may overshoot the budget. `max_steps` limits physical steps per episode.
The environment's own time limit can terminate a rollout earlier.

## What is trained

- Existing SmolVLA action expert and enabled projection layers, initialized from
  BC. By default the vision and language backbone are frozen
  (`mode.train_expert_only=true`); SmolVLA's default state projection remains trainable.
- An independent MLP value critic. It receives robot state, relative object/goal
  positions, reward stage, dwell count and remaining rollout fraction. These
  privileged values are **not** added to actor observations or language prompts.
- Policy normalization remains fixed to the BC checkpoint processors.

The full normalized `[chunk_size, max_action_dim]` vector returned by SmolVLA's
flow sampler is stored as the policy's sampled action. This deliberately retains
the unexecuted tail and the unused latent coordinates: decoding and re-padding
would produce a different sample. Only the first `execute_steps` are applied to
the robot. With `mode.fpo_loss_window=executed` (default) the CFM loss is averaged
over the first `execute_steps` chunk positions and the real action dimensions
only, i.e. what the environment actually received; the stored sample still keeps
the full vector, so `x_t` is formed exactly as during sampling. With
`fpo_loss_window=full` the whole `[chunk_size, max_action_dim]` vector is scored,
as in earlier runs: then most of the averaged coordinates never reach the robot,
and executed-action changes are diluted (about 4x for 80/100 steps and 10/32
dims), so the ratio barely moves while the executed behavior drifts. Neither
window is an exact marginal likelihood for the executed prefix. Changing the
window changes the meaning of `loss_scale`.

`chunk_size` comes from the checkpoint; `execute_steps=null` uses its saved
`n_action_steps`. The relative-action origin is the raw EE pose at the planning
boundary and remains fixed throughout that chunk. BC's `step0_loss_weight` and
`gripper_loss_weight` do not apply to the FPO objective.

For each decision, the collector draws and stores `mc_samples` Gaussian noises
and uniform flow times. Old CFM losses are computed at the start of the update,
before any optimizer step.
Updates reuse the **same** observation, sample, noises and times:

```text
L_i(theta) = mean over MC draws and the loss window of squared velocity error
ratio_i   = exp(loss_scale * (L_i(old) - L_i(theta)))
actor_loss = -mean(min(ratio_i * A_i, clip(ratio_i, 1-epsilon, 1+epsilon) * A_i))
bc_anchor  = mean over MC draws and the loss window of (v_theta(x_t,t,o) - v_BC(x_t,t,o))^2
total      = actor_loss + bc_anchor_coef * bc_anchor
```

**BC anchor.** The ratio clip only limits each iteration's change relative to
the policy that collected the batch; it does not limit how far many small
updates move the policy from BC in total. The anchor does. `v_BC` is a frozen copy of the BC
flow (`mode.bc_ckpt`, also when resuming), evaluated at the same observation,
noisy action `x_t` and time as the policy; two flows with the same velocity field
generate the same action distribution, so this is a function-space distance to
BC measured on the states and actions the current rollouts visit. Its gradient
is zero at BC and grows linearly with drift, so a consistent advantage signal can
move the policy while advantage noise is pulled back. Per coordinate the
equilibrium is roughly `bc_anchor_coef * dv = loss_scale * E[A * (u - v)]`;
a value of the same order as `loss_scale` (10) is a natural starting point, and
the config default is 3. In practice 3 let the policy drift about 1.9x further
from BC (RMS velocity) than 10, without a higher success rate. Only the trainable
parameters are copied (frozen VLM tensors are shared); the reference costs an
extra no-grad forward per minibatch. `bc_anchor_coef=0` disables it. `actor_loss`
in metrics is the policy term only; `bc_anchor` is logged separately and doubles
as a drift monitor.

This uses dimension-mean CFM losses; `loss_scale` makes the exponential scale
explicit. It is the paper's surrogate-ratio construction, not exact action
likelihood or an exact PPO KL guarantee. Both positive and negative advantages
are used. New losses/ratios retain gradients; old losses/advantages are detached.
`eval()` disables dropout for reproducibility while retaining actor gradients.
Old losses are not cached during rollout. `update()` computes them once, under
`no_grad`, from the stored MC noise/time draws before the first optimizer step,
so the initial ratio is exactly 1.

Rewards within a prefix are discounted by physical steps. For an executed
duration `k`, value bootstrapping uses `gamma**k`, and the GAE trace factor is
`(gamma * gae_lambda)**k`. The environment timeout and `mode.max_steps` are
task deadlines for FPO. At either deadline the final reward includes the timeout
charge, the continuation value is zero, and GAE ends the episode trace.

## Reward semantics and limitations

The supplied `PipettingReward` scores **geometric workflow completion**, not
aspirated volume, dispensed volume or measured liquid transfer. The current
scripted task has no verified liquid-transfer actuator in its action sequence.
Metrics therefore explicitly use `geometric_success_rate`.

If the task reaches its deadline, the final control step is charged the
configured flat `mode.reward.timeout_penalty`. Earned progress and milestones are
kept, so a timeout at a later stage scores higher than one at an earlier stage.
Progress telescopes within once-only stages, so stalling cannot farm it.
`failure_penalty` (default 5.0) should stay larger than `timeout_penalty` plus
the motion penalties still to come; otherwise dropping the pipette to end the
episode early can pay more than continuing. An episode that succeeds
or triggers a drop on the last step takes that outcome. `timeout_rate` counts
deadline endings, and the logged `timeout_penalty` averages the actual charge
over all episodes in the batch. `failure_rate` continues to count drops.

`timeout_by_stage` groups timed-out episodes by the stage they were attempting.
Each entry has the episode count, mean errors to that stage's goal, and
`unmet_fraction`: the share of those episodes failing each requirement. It is a
snapshot of the final control step, not the closest approach.

The reward progresses through nine ordered, once-per-episode milestones:

```text
pre_grasp -> grasp -> pick_lift -> source_approach -> source_dip
-> source_lift -> target_approach -> target_dip -> target_lift
```

Targets use actual world-frame `pre_grasp`, `grasp`, `post_grasp` and
`liquid_approach` observations, and depths/lift heights from the instantiated
environment's `pipette_liquid` workflow, including its robot-specific
`grasp_to_ee_offset` and each stage's frame orientation. They are EE targets, not inferred tip
positions. Distances and orientation errors provide progress shaping. Completing
a milestone requires consecutive in-tolerance physical steps, including grasp
and alignment conditions. Each milestone pays once; its new distance potential
is rebased to prevent a reward jump on switching targets. Early descent before
XY alignment and XY drift during dipping are penalized. No hard constraint
overrides the actor's approach motion.

Stages have two kinds. Required stages (`pre_grasp`, `grasp`, `pick_lift`,
`source_dip`, `target_dip`) use `position_tolerance`, `xy_tolerance` and
`hold_steps`, and can never be skipped. Waypoints (`source_approach`,
`source_lift`, `target_approach`, `target_lift`) are transit poses: they use the
looser `waypoint_position_tolerance`, `waypoint_xy_tolerance` and
`waypoint_hold_steps`. A missed waypoint does not void the rest of the episode:
when the next required stage meets its own conditions for its own hold steps,
the reward advances past it and pays a milestone for every stage completed,
including the credited waypoints. The scripted expert met each source/target
approach only within its last few approach steps, 9 mm from the target, so a
strict approach gate failed policies that went on to dip correctly.

Dip precision is graded separately from the pass/fail dip gate. Each control
step scores `exp(-xy/dip_xy_scale) * exp(-|dz|/dip_depth_scale)` against the dip
goal (defaults 10 mm and 20 mm), so both alignment and depth must be good; at the
approach height the score is near zero. Only an improvement of the best score of
the current dip is paid, times `dip_precision_bonus` (default 2.0), so a dip pays
at most that much, backing away costs nothing and re-entering pays nothing. A
dip stage passes as soon as it is inside its gate, often still descending, so the
following lift stage keeps scoring the same dip: reaching the exact depth after
passing still pays. Stuck episodes also earn credit for how close they got.
Logged as `dip_precision_reward`. With the defaults, the scripted expert earns
about 1.5 per dip; the BC baseline earned about 0.9 on dips it completed and
about 0.1-0.2 on dips it got stuck on. Time spent in the liquid is not rewarded.

Grasp/post-grasp targets are latched when their reward stage starts, since the
pipette can settle under gravity after reset. Pickup completion requires retained
grasp plus `pick_lift` metres of actual object elevation relative to its height
when grasp was recognized; it does not require hitting an obsolete reset-time EE
point. This matters for the supplied pipette, which can settle by several cm.

Grasp/retention is inferred from finger opening, EE-to-grasp-frame distance and
initial lift. It is a geometric proxy, not a contact-force grasp detector.
Dropping the pipette after pickup is a terminal failure. Collision, spillage,
beaker tilt and actual fluid transfer are **not measured** by this first reward.
Tune tolerances against expert and policy rollouts before a long training run.

To score a scripted expert with exactly the same reward (no model or checkpoint
needed), run:

```bash
isaacpython scripts/check_fpo_reward.py mode=rl \
  output_dir=outputs/diagnostics/fpo_reward_check
```

Inspect `reward_check.json` for reached milestones and final errors. A geometric
completion may be detected a few steps before the state machine marks its final
primitive complete; those two flags need not switch on the same frame.
`reward_trace.jsonl` records each control step's EE/goal positions, grasp distance,
finger opening, object elevation and orientation error for diagnosing thresholds.

The reward lives in the RL collector. Isaac's RewardManager can still report
zero active terms; ordinary BC/evaluation behavior is unaffected.

## Reset and memory

RL sets `MatterixBaseEnvCfg.auto_reset=false`; the default for existing callers
remains true. Completed environments receive hold commands until the batch
finishes. The entire batch is then reset, including VLA history and policy
queues. This preserves terminal observations and avoids asynchronous cache
contamination. Waiting environments still cost simulation time.

The on-policy buffer stores preprocessed observations and sampled chunks on
CPU. Two RGB cameras, long episodes and many environments can require substantial
host memory. Update memory grows with samples per minibatch x `mc_samples`, at
roughly 0.24 GiB per sample-draw, because every draw keeps its graph until the
backward pass. A minibatch can reach 1.5 x `minibatch_size`, since a small
remainder joins the last one. On a 121 GiB unified-memory machine, 16 envs with
minibatch 32 and 4 draws ran normally; 8 draws were killed by the kernel for lack
of memory. Lower `minibatch_size` when raising `mc_samples`. The trainer does not collect video
or persist every rollout; use the existing evaluate script for video.

## Outputs, resume and evaluation

Each output directory contains:

- `resolved_fpo.yaml`: effective actor settings and reward/training configuration.
- `metrics.jsonl`: training/evaluation returns, geometric success, completed
  stages, active step counts, actor/critic losses, clipping fraction and ratio
  divergence **proxy**, actor gradient norm, advantage standard deviation and,
  with the anchor enabled, `bc_anchor` (velocity MSE to the BC flow).
- Critic and gradient-noise diagnostics (once per update):
  - `explained_variance = 1 - Var(returns - V) / Var(returns)` with the values
    stored at collection, i.e. the critic that produced this batch's advantages.
    1 is perfect, ~0 means V is no better than a constant (advantages are then
    returns minus a constant), negative is worse than a constant.
  - `explained_variance_after`: the same on this batch after the critic's update
    epochs. High here but low before means the critic fits a batch but does not
    carry over to the next one; low in both means it cannot fit the returns.
  - `grad_half_cosine` (`mode.measure_grad_noise`): cosine between the
    policy-term gradients of even- and odd-numbered envs (= two independent sets of episodes),
    measured before any step, advantages re-centered within each half. With
    expected gradient G, E[cos] ~ |G|^2 / (|G|^2 + noise of a half batch). The
    full batch then has signal fraction ~ 2c/(1+c), and reaching 50% signal needs
    about (N/2)(1-c)/c episodes per update (N = num_envs). A single value is
    very noisy: on the real model with pure-noise advantages it ranged from -0.4
    to +0.2, because per-sample gradients are dominated by a few directions.
    Judge the mean over many iterations against its standard error
    (std / sqrt(iterations)); a mean within ~2 SE of 0 means no detectable
    signal. `null` when a half has no advantage contrast.

**Draw noise vs data noise.** `scripts/measure_gradient_noise.py` takes a saved
FPO checkpoint (actor, trained critic and Adam state). It collects batches exactly
as training does and compares gradients on the same batch, without updating anything
(`vla/training/gradient_noise.py`). `resample_cosine` is the cosine of two
full-batch policy gradients that differ only in their CFM draws:
`~ |D|^2 / (|D|^2 + |M_K|^2)`, where D is the part fixed by the batch data and M_K
the draw noise, `|M_K|^2 ~ 1/K`. So `1 - cos` is the share of the gradient
energy that comes from the draws. Raising `mc_samples` shrinks only that part;
more episodes per update shrink both. `_adam` variants weight coordinates by
Adam's step sizes. `probe.graph_budget` caps samples x draws per
forward/backward, so larger K runs in smaller exact chunks.

```bash
isaacpython scripts/measure_gradient_noise.py mode=rl mode.num_envs=8 mode.execute_steps=80 \
  mode.resume_from=outputs/RUN/ckpt_iterXXXXXX output_dir=outputs/diagnostics/gradient_noise \
  +probe.batches=2 '+probe.mc_samples=[2,8]'
```
- `ckpt_iterXXXXXX/`: standard SmolVLA weights/config and saved processors, plus
  `fpo_config.yaml` and `fpo_state.pt` (critic, optimizers, counters and RNG state).

Resume at an iteration boundary, using the same reward, adapter, critic and
freeze settings as the saved run. A resumed rollout starts with a fresh simulator
reset; no in-flight physics state is restored. `total_env_steps` is the new total
target, not an additional budget.

```bash
isaacpython scripts/train.py mode=rl \
  mode.resume_from=outputs/YOUR_RL_RUN/ckpt_iter000010 \
  mode.bc_ckpt=outputs/20261001_083142_smolvla_bc_pipette_liquid/ckpt_step080000 \
  mode.total_env_steps=400000
```

`mode.bc_ckpt` is still required when resuming with `bc_anchor_coef > 0`: it is
the anchor's reference. Pass the BC checkpoint the run started from.

For videos, load the policy with the existing evaluator. Match chunk size,
executed prefix and action conventions to `fpo_config.yaml` (the ordinary
evaluator has its own model-config overrides):

```bash
isaacpython scripts/evaluate.py \
  model.kwargs.pretrained_name_or_path=outputs/YOUR_RL_RUN/ckpt_iter000010 \
  model.kwargs.chunk_size=100 model.kwargs.n_action_steps=80 \
  eval.num_envs=2 eval.n_episodes=10
```

Standalone `scripts/evaluate.py` uses the FPO geometric checker by default for
Franka pipetting. It scores the post-action simulation state and ends each
episode on geometric success, a detected drop, or the rollout deadline. Its
`success_rate` and `geometric_success_rate` both count episodes that complete all
nine stages. The default thresholds are shared with FPO. To reproduce custom
training thresholds, pass the same overrides under `eval.stage_reward`.

- `stage_summary.json` stores completion rates by stage and each episode's
  outcome, next stage, and 1-based milestone steps. Unreached milestones are `null`.
- `stage_steps.jsonl` stores one row per active environment and control step,
  with episode and environment indices, stage before and after scoring, goal
  errors, hold count, and outcome. Step 1 describes the state after the first
  action. The video starts with the reset state before that action.

Use `eval.track_pipetting_stages=false` for the original environment-termination
scoring and video duration. Fixed-seed RL evaluations still run before training
and every `eval_every` iterations. Set `eval_every=0` to disable periodic evaluation.

## Tests

```bash
isaacpython -m unittest discover -s tests -v
```

Tests cover objective gradients/clipping, variable-duration GAE, terminal versus
timeout handling, actual partial-chunk durations, held inactive environments,
behavior losses computed at update time (initial ratio 1), an actor update and reward milestone ordering.

Integration and reward checks:

- All 60 unit tests pass, including CPU observations with a CUDA actor/critic and
  pickup targets after gravity settling.
- A real two-environment rollout collected 12 active control steps, performed
  two actor minibatch updates with nonzero gradients, evaluated and saved a
  standard SmolVLA checkpoint (`outputs/diagnostics/fpo_smoke_devices`).
- Resuming that checkpoint restored critic/optimizers/counters and trained to
  24 cumulative steps with two fixed MC draws (`outputs/diagnostics/fpo_resume_smoke`).
- With the current reward, a scripted expert rollout reached all nine milestones
  at step 964, with geometric success and return about 22.8
  (`outputs/diagnostics/fpo_reward_check_dip_precision/reward_check.json`). The
  reward tolerance was reached before the scripted final settling condition.

## Training results so far

Two longer runs used the current reward with 16 envs, 4 MC draws, minibatch 32 and
80 executed steps. Success is pooled over training rollouts:

| Run | `bc_anchor_coef` | Iterations | Geometric success |
|---|---|---|---|
| `20261225_170856` | 10 | 18 | 53/288 (18.4%) |
| `20261226_011448` | 3 | 23 | 52/368 (14.1%) |

Neither run shows a clear improvement over training, in success rate or in
`dip_precision_reward`. The difference between them is not statistically
significant. Most episodes end stuck at a dip: about 44% time out at `source_dip`
and 25% at `target_dip`, against about 5% during pickup. FPO has therefore not yet
been shown to improve on the BC policy for this task.
