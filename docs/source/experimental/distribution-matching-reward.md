# Distribution-Matching Reward

A reward that is largest when the distribution of a movement feature in the simulation equals a given distribution,
for example a human one, so that the policy reproduces the spread of the movement. Imitation by tracking
(`mimic_reward.py`) reproduces one reference movement.

> **Experimental.** The reward may change or be removed. So far it has been the only reward in a toy problem and on
> the elbow angle of `myoElbowPose1D6MRandom-v0`, with artificial targets ([#946](https://github.com/MyoHub/myosuite/issues/946)).
> No results are recorded there for training together with a task reward or against recorded human data. The method
> comes from work on exploration (Lee et al. 2019, below), not from a study of human movement.

## The reward

For a feature `x` (a joint angle, a head velocity), a target density `p*` and the policy's own density `q`:

```
ℓ = log p*(x) − log q(x)
r = clip(ℓ, −c, c)
```

Under the policy's distribution the mean of `ℓ` is `−KL(q ‖ p*)`, which is largest at `q = p*` (state marginal
matching; Lee et al. 2019, arXiv:1906.05274). `q` is estimated online from recent frames.

The bound `c` (`clip`, default 10) is in nats of the log ratio of the whole feature vector. While no frame reaches
it, `r = ℓ` and the mean of `r` is `−KL(q ‖ p*)`. Where frames reach it, the mean differs from `−KL`. With `c ≥ 1`
it is still largest at `q = p*`, and only there: on every frame `r ≤ e^ℓ − 1 = p*(x) / q(x) − 1`, with equality
only at `ℓ = 0`, and the mean of `p*(x) / q(x) − 1` under `q` is at most 0. A bound below 1 can pay more than 0
for a `q` that misses `p*`.

Beyond the bound every frame pays `−c` or `c`, so those frames give the policy no signal. A smooth bound,
`c * tanh(ℓ / c)`, keeps a slope there, but a small one (0.42 at `ℓ = −c`, 0.07 at `−2c`, 0.01 at `−3c`), and it
changes every reward within the bound as well (by 7.6% at `ℓ = c / 2`). The term therefore clips, and `c` is set so
that few frames reach it (see the rules).

Without `q` the reward is `log p*(x)`. Its return is largest when every frame sits at the mode of `p*`, so the
policy learns the most likely movement and its spread collapses. Use it only to keep a feature plausible.

## Parts

| Part | Where |
|---|---|
| Target `p*`: `GaussianMixtureSpec.from_gaussian`, `.from_components`, `.from_samples` (scikit-learn fit, BIC picks the components), `.stack` (one mixture per context), `.save` / `.load` | `myosuite/terms/distribution_reward.py` |
| `mixture_log_density`, `density_ratio`, `distribution_matching_reward`, `DistributionMatchingCfg` | `myosuite/terms/distribution_reward.py` |
| Policy density `q`: `KernelDensity`, `RunningGaussian` | `myosuite/utils/density_estimator.py` |
| CPU: `DistributionMatchingWrapper(env, cfg, weight)` | `myosuite/envs/wrappers.py` |
| Modular CPU tasks (experimental): `reward.terms=[distribution_matching_reward]`, `reward.extra={"distribution": cfg}` | `myosuite/envs/modular_env.py` |
| mjlab: `mdp.DistributionMatchingReward` in a `RewardTermCfg` | `myosuite/envs/myo/backends/mjlab/tasks/mdp/rewards.py` |

```python
target = GaussianMixtureSpec.from_samples(recorded_elbow_angles)       # or .from_gaussian(mean, cov)
cfg = DistributionMatchingCfg(
    feature=lambda accessor, task_state: accessor.joint_pos()[..., :1],  # (d,) on the CPU, (N, d) on mjlab
    target=target,
    estimator=KernelDensity(1, capacity=4096, bandwidth_scale=0.3),
)
env = DistributionMatchingWrapper(make_env("myoElbowPose1D6MRandom-v0"), cfg, weight=0.5)       # CPU

env_cfg.rewards["distribution"] = RewardTermCfg(                                                # mjlab
    func=mdp.DistributionMatchingReward, weight=0.5, params={"distribution": cfg}
)
# a feature of site frames or velocities (derived quantities) needs the sync as the first termination term
env_cfg.terminations = {mdp.SYNC_TERM: TerminationTermCfg(func=mdp.sync_forward), **env_cfg.terminations}
```

The feature reads the state through the accessor (joints, muscle activations, and site positions, orientations
`site_xmat` and angular velocities `site_ang_vel`) and the task state, for a feature relative to a target. The CPU
wrapper passes the env's `_task_state`; on mjlab the term's `task_state` parameter builds it from the env, as the
task's own terms do. A head feature, for example:

```python
def head_motion(accessor, task_state):
    xp = accessor.array_module()
    head = accessor.site_id("head")
    gaze = accessor.site_xmat(head)[..., :, 0]                 # the head site's x axis, world frame
    to_target = task_state["target_pos"] - accessor.site_xpos(head)
    cos = (gaze * to_target).sum(-1) / (to_target * to_target).sum(-1) ** 0.5
    return xp.concatenate([accessor.site_ang_vel(head), cos[..., None]], -1)
```

Write the feature with operations numpy and torch share (`sum(-1)`, `xp.concatenate(..., -1)`), so both backends
compute the same value. `test_distribution_reward_backends.py` replays a CPU rollout of the elbow state by state
into the mjlab twin, with a feature that reads the task's target and a site's orientation and angular velocity.
The two rewards differ by at most 4.1e-4, because mjlab computes in float32 and the CPU in float64. The test allows
2e-3.

## Rules

- **The estimator is training state.** It learns across episodes while not frozen, so the reward depends on earlier
  steps. Call `estimator.freeze()` (on each one, with one per context) for evaluation and tests; the reward is then
  the same after every `reset(seed)`. Save it with `state_dict()` beside the policy; `load_state_dict()` restores
  what was learnt and leaves the estimator's settings and `frozen` as they are.
- **One estimator per context.** A per-context target (`GaussianMixtureSpec.stack`, with `context_key`) takes a
  list of estimators, one per context, each learning from its own context's frames; selecting those frames syncs
  the device once per context per step. One pooled estimator would pay `log p*(x|z) - log q(x)` for a context `z`,
  whose mean adds `I(x; z)` to `-KL` and so pays for separating the contexts further than the target does; the
  term refuses it.
- **One estimator per process on the CPU.** In an `AsyncVectorEnv` each worker holds its own copy of the wrapper's
  estimator, which learns from that worker's envs only; mjlab's term learns one estimator from all envs. Use a
  `SyncVectorEnv` (one process) when the CPU and mjlab rewards must match.
- **Weigh it against the task reward.** While frames stay within the bound, the mean of the weighted reward is
  `−weight · KL(q ‖ p*)`, so `weight` is the task reward that one nat of KL costs, and one frame pays at most
  `weight · c` either way. The CPU wrapper takes the weight without a default. mjlab skips a term with a weight of 0,
  so its estimator then learns nothing. The CPU wrapper still scores the step and learns.
- **mjlab scales rewards by the step by default.** It multiplies each term by `weight * step_dt` unless the env
  cfg sets `scale_rewards_by_dt=False`; only then do the CPU wrapper and the mjlab term pay the same for the same
  weight. Most of MyoSuite's mjlab tasks set it, but some, such as `myoMimic-v0`, keep the default. Check
  `env_cfg.scale_rewards_by_dt`, and divide the mjlab weight by `step_dt` where it is true.
- **mjlab copies the env cfg.** The estimator that learns is the env's copy:
  `env.reward_manager.get_term_cfg(name).params["distribution"].estimator`.
- **Sync derived quantities on mjlab.** mjlab scores rewards before its `forward()`, so site positions, orientations
  and velocities lag `qpos` by one physics step. A feature that reads them needs `mdp.sync_forward` as the first
  termination term (`mdp.SYNC_TERM`, as in the leg twins); joint positions and velocities need none. The CPU env
  runs `mj_forward` after every step.
- **Prefer `KernelDensity`.** `RunningGaussian` enforces only the mean and covariance, so the shape of the
  distribution is free.
- **Size the memory for the envs and the rollout.** One step adds one sample per env. `KernelDensity` keeps the
  latest `capacity` samples, so `capacity / num_envs` steps (4 with the default 4096 and 1024 envs). Keep these
  steps within one rollout of the policy update (`num_steps_per_env`: 24 by default in MyoSuite's mjlab runners, 48
  for some tasks such as walking), so that `q` describes the policy that collected the rollout. A memory of several
  rollouts mixes in earlier policies: the reward lags the policy, and the policy oscillates around the target. With
  more envs than `capacity` it keeps an evenly spaced part of one step, shifted by one env per step so that every
  env is learnt. `RunningGaussian`'s `decay` is per sample: a step of `n` envs keeps `decay ** n` of the earlier
  weight, so choose `decay = 1 - 1 / (steps * n)`. Each step evaluates `num_envs × capacity` kernels.
- **Bandwidth.** Scott's rule uses the overall SD. On a multimodal target it widens `q`, and the policy narrows to
  compensate; set `bandwidth_scale` below 1.
- **Read out an average of policies.** The policy and its estimate chase each other, so the last policy is a
  snapshot of an oscillation. Evaluate the mixture of several snapshots of the last part of training, as state
  marginal matching does with the history of its policies.
  `scripts/eval_mjlab_policy.py --mixture 10` evaluates ten snapshots from the second half of an RSL-RL run. For the
  snapshots of `scripts/train_sb3.py --snapshot-freq`, use `select_snapshots` and `PolicyMixture` of
  `myosuite.utils.policy_mixture`.
- **A pooled target can be met across episodes.** A bimodal target can be matched by episodes that each keep one
  mode. Condition the target on context (`GaussianMixtureSpec.stack`, with the context index in the task state
  under `context_key`) when the distribution within an episode matters.
- **Score the frames the target describes.** A target fitted to some frames only (for example those inside a
  trial) needs `mask_key`: the task state holds a boolean `(N,)` under it, the other frames are paid 0 and `q`
  does not learn from them. Selecting the rows syncs the device once per step.
- **Set the bound for the dimension.** `ℓ` is the log ratio of the joint density, and it grows with the number
  of features: with `q` one SD from `p*` in every feature, 0.04% of frames lie below `−10` at 5 features, 6% at 10
  and 50% at 20. Raise `clip` with the dimension so that few frames reach it. The CPU wrapper reports
  `distribution_log_p` and `distribution_log_q` in `info`, which give the share.
- **Low dimension.** Mixtures and kernel densities degrade beyond about 5 to 10 features.
