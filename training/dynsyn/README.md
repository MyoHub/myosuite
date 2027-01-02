# DynSyn muscle synergies for MyoSuite

PPO on a registered MyoSuite task (mjlab / RSL-RL) through DynSyn muscle groups. Muscles whose
lengths change together under random joint motion form one group. The policy commands one action
per group, plus an optional small correction per muscle whose bound grows during training.

## Attribution

DynSyn is the method of

> Kaibo He, Chenhui Zuo, Chengtian Ma, Yanan Sui. **DynSyn: Dynamical Synergistic Representation
> for Efficient Learning and Control in Overactuated Embodied Systems.** ICML 2024.
> [arXiv:2407.11472](https://arxiv.org/abs/2407.11472) ·
> reference implementation: [github.com/kaibohex/DynSyn](https://github.com/kaibohex/DynSyn)

This is not an original MyoSuite method. It is a MyoSuite re-implementation, written from the
paper. The authors' reference implementation was read but not copied: it has no licence file, so
none of its code is included here.

| What | Source |
|---|---|
| Grouping: muscle lengths under random joint velocities, segment similarity, k-medoids (`groups.py`) | The paper (Eq. 2). Centring each segment is a choice of this implementation, and so is the segment length (the paper gives none). The defaults of `synergy_groups` (500k steps, velocity bound 10) follow the reference implementation. |
| Correction form `1 + clip(kappa tanh(w), -c, c)` and `kappa = 0.1` (`myosuite.utils.action_map`) | The paper's Eq. 5-7, with the correction taken relative to the group's action as in the reference implementation. |
| Schedule of the bound, `min(max(k (t - a), 0), kappa)` | The paper's Eq. 6, read as `k (t - a)` (the paper prints `k t + a`; see the docstring of `weight_amplitude`). |
| k-medoids implementation, trainer (`train.py`), checkpoint record, mjlab action term, CPU wrapper | New MyoSuite code. |

The docstrings point out each place where the paper leaves something open and say what is used
there.

## Layout

- `myosuite_dynsyn/groups.py` learns the groups of a task on its CPU `MjModel`.
- `myosuite_dynsyn/train.py` is the trainer. It takes the task's env and runner configs from
  mjlab's task registry (where MyoSuite registers its twins). DynSyn adds one action term in front
  of the task's muscle term; the rest of the task is unchanged.
- MyoSuite holds the playback side: `myosuite.utils.action_map` (the `DynSyn` map, the CPU
  wrapper, checkpoint reading) and the mjlab action term
  `myosuite/envs/myo/backends/mjlab/tasks/mdp/action_map.py`. A DynSyn checkpoint plays with
  `scripts/eval_mjlab_policy.py` without this package.

## Install

```bash
pip install "myosuite[mjlab]==3.2.0"   # or, from a checkout: pip install -e ".[mjlab]"
pip install "git+https://github.com/MyoHub/myosuite.git@v3.2.0#subdirectory=training/dynsyn"
```

The project needs MyoSuite 3.2 or newer. Install both from the same release or from the same
checkout.

## Use

```bash
# 1. Groups (writes the JSON the trainer reads)
python -m myosuite_dynsyn.groups myoLegWalk-v0 --groups 40 --out myoLegWalk-v0_k40.json

# 2. Train. --max-amplitude 0 gives groups only (40 actions instead of 80).
python -m myosuite_dynsyn.train myoLegWalk-v0 --groups myoLegWalk-v0_k40.json \
    --env.scene.num-envs 1024 --start-steps 5e7 --ramp-steps 1e8 --max-amplitude 0.1

# 3. Continue: the checkpoint brings its own groups and schedule (also a W&B download,
#    also with another --env.scene.num-envs). --agent.resume picks the newest local run.
python -m myosuite_dynsyn.train myoLegWalk-v0 --resume logs/rsl_rl/myo_leg_walk/<run>/model_500.pt

# 4. Play (MyoSuite only, CPU or mjlab)
python scripts/eval_mjlab_policy.py myoLegWalk-v0 --checkpoint logs/rsl_rl/myo_leg_walk/<run>/model_500.pt
```

All `--env.*` / `--agent.*` options of mjlab's configs apply, and so does `--feature NAME[=JSON]`,
as in `scripts/train_mjlab.py`. The console scripts `dynsyn-groups` and `dynsyn-train` are the same
commands. The step counts of the schedule are environment steps summed over all envs.

## Earlier comparison with PPO (#572)

On `myoLegWalk-v0`, six runs per arm show no significant difference in the number of iterations
until 95% success (medians 747 for DynSyn with groups only and 788 for PPO, exact Mann-Whitney test
U = 13 for DynSyn, p = 0.48). With six runs per arm the test detects only large differences, so this
does not show that the methods are equal. On `myoLegRoughTerrainWalk-v0`, both DynSyn runs needed
fewer iterations than both PPO runs. On `myoLegHillyTerrainWalk-v0` the ranges overlap. Two runs per
arm are too few for a conclusion on the terrain tasks.

The numbers come from pull request [#572](https://github.com/MyoHub/myosuite/pull/572) and were
measured before its merge into MyoSuite 3.1.0. Both arms ran PPO on mjlab with `desired_kl` 0.03. The
DynSyn arm used 40 groups without per-muscle corrections, which is `--max-amplitude 0` in the merged
trainer. The table gives the iterations until the success rate first reached 95%. The pull request
calls this stop-on-success. `myosuite_dynsyn.train` has no option that stops a run in this way.

| Task (seeds) | DynSyn, groups only | PPO |
|---|---|---|
| `myoLegWalk-v0` (0-5) | 502, 654, 720, 774, 811, 877 | 582, 662, 737, 839, 956, 1357 |
| `myoLegRoughTerrainWalk-v0` (0-1) | 561, 682 | 736, 912 |
| `myoLegHillyTerrainWalk-v0` (0-1) | 894, 1612 | 1014, >3000 (88% at the end) |

The pull request lists the values of each arm in ascending order and does not name the seed of each
value. With `desired_kl` 0.01, the registered default, PPO reached 61% success in 1500 iterations
on `myoLegWalk-v0`.

The pull request also reports runs with per-muscle corrections on `myoLegWalk-v0`. Corrections from
the start reached 95% at 1015 iterations. Corrections that grow over training did not reach it. The
pull request does not give the seeds of these runs.

These numbers do not describe the current walk tasks:

- MyoSuite 3.1.0 starts the walks with the coupled knee joints on their polynomials
  ([#630](https://github.com/MyoHub/myosuite/pull/630)). The runs predate this change. The walk
  baseline of that time reached 0% success with the new start.
- Success in these runs meant upright and within 0.5 m/s of the target velocity at the last step of
  the episode. MyoSuite 3.2.0 requires this on every step of the last second.
- MyoSuite 3.2.0 computes the walk velocity, and so the velocity reward, from the whole-body centre
  of mass.
- MyoSuite 3.2.0 groups muscles with coupled joints held on their couplings, which changes the
  groups of `myoLegWalk-v0`.

The comparison does not meet the benchmark rules in
`docs/source/developer/training-guidelines.md`:

- It covers none of the four required tasks and has no CPU runs.
- It does not use the registered runner settings (`myo_ppo_runner_cfg`, `desired_kl` 0.01).
- The budget is counted in iterations and differs between runs, because each run stops at 95%.
- The pull request does not report the number of environments, the hardware, the wall-clock time,
  the memory use or learning curves, and no checkpoints or logs are published.

`training/common/myosuite_training/benchmark.py` runs both arms of a comparison that meets these rules
(`run_ppo_baseline`, `run_method_arm`). DynSyn has no such run yet.

## Tests

```bash
cd training/dynsyn && pytest
```

These tests are not part of MyoSuite's CI. MyoSuite's own `myosuite/tests/test_action_map.py`
covers the playback side.
