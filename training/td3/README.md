# Canonical TD3 (`training/td3`, `myosuite-td3`)

MyoSuite's TD3 trainer for CPU and `mjlab` GPU environments. It implements the FastTD3
variant of TD3: many parallel environments, a distributional (C51) twin critic with
clipped double Q, target policy smoothing, delayed policy updates, n-step returns and
per-environment exploration noise. Following
[`training-guidelines.md`](../../docs/source/developer/training-guidelines.md) and
[#961](https://github.com/MyoHub/myosuite/pull/961), this is the TD3 package under the
family name `td3`, with essential parameters and no per-task presets.
`scripts/train_sb3.py --algo td3` remains the plain Stable-Baselines3 TD3 on the CPU
(no `mjlab`, no distributional critic).

## Attribution

TD3 and FastTD3 are external methods, not MyoSuite methods:

> Younggyo Seo, Carmelo Sferrazza, Haoran Geng, Michal Nauman, Zhao-Heng Yin, Pieter Abbeel.
> **FastTD3: Simple, Fast, and Capable Reinforcement Learning for Humanoid Control.** 2025.
> [arXiv:2505.22642](https://arxiv.org/abs/2505.22642),
> code: [younggyoseo/FastTD3](https://github.com/younggyoseo/FastTD3) (MIT License).

> Scott Fujimoto, Herke van Hoof, David Meger. **Addressing Function Approximation Error
> in Actor-Critic Methods.** ICML 2018. [arXiv:1802.09477](https://arxiv.org/abs/1802.09477),
> code: [sfujim/TD3](https://github.com/sfujim/TD3) (MIT License).

The C51 critic follows Bellemare, Dabney, Munos, *A Distributional Perspective on
Reinforcement Learning*, ICML 2017. FastTD3 builds on
[LeanRL / CleanRL](https://github.com/pytorch-labs/LeanRL) (MIT).

| File | Origin |
| :--- | :--- |
| `myosuite_td3/networks.py` | Adapted from FastTD3 `fast_td3/fast_td3.py` (MIT): `DistributionalQNetwork`, `Critic`, `Actor`. The optional SimNorm heads are left out. |
| `myosuite_td3/reward.py` | Adapted from FastTD3 `fast_td3/fast_td3_utils.py` (MIT): `RewardNormalizer`. |
| `myosuite_td3/train.py` | Critic and actor update equations adapted from FastTD3 `fast_td3/train.py` (MIT); configuration, loop wiring, evaluation and CLI are MyoSuite code (Apache-2.0). |
| `myosuite_td3/graphs.py`, `myosuite_td3/mirror.py` | MyoSuite code (Apache-2.0). |
| `scripts/benchmark_td3.py`, `tests/` | MyoSuite code (Apache-2.0). |

The vector-environment adapter, replay buffer, evaluation, ONNX export and PPO reference
arm come from [`training/common`](../common) (`myosuite-training`). [`LICENSE`](LICENSE)
holds the unchanged upstream FastTD3 license file (with its LeanRL, CleanRL and TD3
notices) and the Apache-2.0 text.

## Installation

`myosuite-td3` depends on `myosuite-training`, which is not on PyPI; install it first.

```bash
# From a MyoSuite checkout
pip install -e .            # MyoSuite from the same checkout (newer than the 3.1.0 release)
pip install -e training/common
pip install -e "training/td3[onnx,test]"

# GPU (mjlab) backend and the PPO reference arms of the benchmark
pip install -e "training/td3[mjlab,rl]"
```

With `uv`, `uv pip install -e training/td3` picks up `training/common` from the same
checkout (`[tool.uv.sources]`). Without a checkout, install both from the same pinned
commit (see the [`training/common` README](../common/README.md#installation)).

## Usage

```bash
# CPU, 4 parallel environments (writes logs/td3/<env_id>_cpu_s1/)
myosuite-td3 --env-id myoElbowPose1D6MRandom-v0 --num-envs 4 --max-global-steps 5000

# GPU (mjlab), 512 environments
myosuite-td3 --env-id myoElbowPose1D6MRandom-v0 --backend mjlab --num-envs 512 \
    --max-global-steps 2000 --batch-size 8192 --buffer-size 2048

# Check the exported bundle without importing myosuite_td3
python -m myosuite.utils.export_onnx verify \
    --onnx logs/td3/myoElbowPose1D6MRandom-v0_cpu_s1/model_final.onnx \
    --env myoElbowPose1D6MRandom-v0
```

`myosuite-td3 --help` lists all flags. `--resume` refuses a run whose learning settings, or `--cuda-graph`, differ from the saved ones.

`--compile` compiles the critic and actor losses with `torch.compile`. It changes the speed
only. Measured on `myoMimic-v0` with `mjlab` on an RTX 5090, milliseconds per vector step:

| Environments, batch, updates per step | Without | With `--compile` |
| :--- | ---: | ---: |
| 256, 8192, 2 | 59.2 | 58.2 |
| 4096, 32768, 8 | 313 | 285 |

Most of a step is physics, so it only pays off for long runs with large batches. The first
run needs additional time to compile.

`--overlap` steps the environments while the updates of the same step run in a second thread,
on a second CUDA stream (on by default on CUDA, `--no-overlap` turns it off; CPU runs step
and update in turn). What changes in the learning: the updates
sample the buffer and read the observation and reward statistics as they were before the step,
so a new transition is first used one step later, and they draw their random numbers from their
own generator (seeded with `--seed`). The policy that acts is the same. The first updates, which
compile, run alone. Milliseconds per vector step with `--compile`, RTX 5090, `mjlab`:

| Task | Environments, batch, updates per step | Without | With `--overlap` |
| :--- | :--- | ---: | ---: |
| `myoElbowPose1D6MRandom-v0` | 512, 8192, 2 | 9.0 | 6.3 |
| `myoElbowPose1D6MRandom-v0` | 4096, 32768, 8 | 27.7 | 23.2 |
| `myoHandPoseRandom-v0` | 1024, 8192, 2 | 17.0 | 14.1 |
| `myoLegWalk-v0` | 1024, 8192, 2 | 27.2 | 23.4 |
| `myoMimic-v0` | 256, 8192, 2 | 57.8 | 53.6 |
| `myoMimic-v0` | 4096, 32768, 8 | 283 | 268 |

The gain is what the GPU leaves idle: large with small bodies, where Python dispatching the
updates is the limit, and small when thousands of full bodies keep the GPU busy. Same number of
steps, without `--compile`, mean (range) over seeds:

| Task | | Without | With `--overlap` |
| :--- | :--- | ---: | ---: |
| Elbow, 512 environments, 1,920 steps, seeds 1 to 5 | training time | 20.3 s (20.1 to 20.5) | 12.4 s (12.4 to 12.4) |
| | return at the end | 772.7 (766.8 to 774.5) | 774.0 (771.8 to 774.9) |
| Mimic, 256 environments, 7,680 steps, seeds 1 and 2 | training time | 453 s (452 to 455) | 414 s (414 to 414) |
| | return at the end | 6.96 (6.74 to 7.18) | 7.33 (7.33 to 7.33) |
| | position error, clips 0 to 9 | 131 mm (122 to 139) | 123 mm (122 to 124) |

All Elbow runs end 100 % solved. Seeded runs with and without `--overlap` are not comparable
draw by draw, because the updates use their own generator.

`--cuda-graph` (off by default) records the update step (critic, delayed actor, target averaging) as CUDA
graphs and replays them, which removes the Python dispatch of the many small kernels per update. It
needs CUDA, and cannot be combined with `--compile`. The first two updates of each
kind run eagerly, the graphs are recorded at the third; until then the environments wait, also with `--overlap`. The random numbers are drawn eagerly, so a seeded run
trains like the eager one. Vector steps per second of the trainer alone (a stub environment without physics,
999 observations, 573 actions, 512 environments, batch 3072, 6 updates per step, RTX 5090, 400 steps):
eager 29.4k, `--cuda-graph` 34.6k, `--overlap` 20.1k, `--cuda-graph --overlap` 32.7k. With real physics, the
gain is at most the share of the step that the updates take.

`--mirror-map PATH` makes the learner use the left-right symmetry of a body, for tasks such as walking and
running. `PATH` is an `.npz` with `obs_index`, `obs_sign` and `act_index`: the mirrored observation is
`obs[:, obs_index] * obs_sign`, the mirrored action `act[:, act_index]`, both involutions (checked on load).
The task that defines the
observation layout provides the map, the trainer does not derive it. With a map the actor is exactly
equivariant (`pi(M o) = P pi(o)`, its output is the mean of its response to the observation and the mirrored
response to the mirrored one), half of each batch is sampled and the other half is its mirror image (the
update cost stays that of `--batch-size`, as long as it is at least twice the number of environments), and the observation statistics are updated with both an observation
and its mirror image, so they stay symmetric. `--no-mirror-actor` and `--no-mirror-replay` switch one part off.

Each run writes `model_final.pt` (actor, critics, normalizers, action bounds, config),
`config.json`, `summary.json` (returns, final-step and any-step success, learning curve,
wall time, peak memory), `manifest.json` and `model_final.onnx` (observation normalizer
and action bounds folded in, native checkpoint embedded, deployment manifest next to it).

### Defaults

The update rules and these defaults follow FastTD3: `tau = 0.1`, `weight_decay = 0.1`,
`policy_noise = 0.001`, `noise_clip = 0.5`, exploration scales in `[0.001, 0.4]`, 101
atoms, learning rates `3e-4`, 2 critic updates per vector step, clipped double Q. These
differ from FastTD3's base settings:

- **Batch and buffer sizes** follow the SAC trainer's CPU defaults (`--batch-size 256`,
  `--buffer-size 4096` per env, 16 random warm-up steps) instead of FastTD3's GPU-sized
  32768 / 51200 / 10. The batch is split evenly over the environments, so with many
  environments pass a larger `--batch-size` (the GPU benchmark uses 8192 with a buffer
  of 2048 per env).
- **Observation statistics** are updated from the collected observations only.
  FastTD3 also updates them from every sampled batch.

- **No per-task value range.** Upstream sets the C51 support `[v_min, v_max]` per task.
  Here the upstream `RewardNormalizer` is on by default and divides rewards by the
  running std of the discounted return, at least by `max|G| / 10`. This heuristic keeps
  returns near the default support `[-10, 10]` whether a task pays `-3500` per episode
  (`myoChallengeRelocateP1-v0`) or a few units (`myoMimic-v0`); it is not a hard bound.
  Evaluation seeds every episode, which fixes its start also for `myoMimic-v0`, so
  starts don't depend on the policy. `--no-reward-normalization`
  with explicit `--v-min/--v-max` restores the upstream behaviour.
- **Sizes from the action dimension**: up to 16 actuators use a
  256/512 actor/critic and `gamma = 0.97`, larger bodies 512/1024 and `gamma = 0.99`.
- **3-step returns** (`--num-steps 3`; FastTD3's base setting is 1) and a delayed actor
  update every 2 critic updates.
- As in FastTD3, the online actor proposes the smoothed target actions; there is no
  target actor.

## Long runs

| Flag | Effect |
| :--- | :--- |
| `--max-grad-norm 5.0` | clips the critic and actor gradient norms (off by default) |
| `--max-wall-minutes 30` | stops training after this wall time, then evaluates and exports; `summary.json` records the steps done and `stopped_by_wall` |
| `--checkpoint-every 1000` | writes `training_state.pt` every 1000 vector steps (always at the end) |
| `--resume RUN_DIR` | continues from that file, in its folder unless `--run-dir` is given; `--max-global-steps` is the total budget |

`training_state.pt` holds networks, optimizers, normalizers and random states, but not the
replay buffer: a resumed run starts new episodes and refills the buffer for
`--learning-starts` steps before updating, so it is not bit-identical to an uninterrupted one.

## Benchmark against PPO

Protocol of [`training-guidelines.md`](../../docs/source/developer/training-guidelines.md#benchmark-against-ppo):
the four registered tasks with unmodified observations, actions and rewards; seeds 1, 2
and 3 for both arms; equal environment-step budgets; every checkpoint scored on fresh
seeded CPU episodes with `myosuite_training.evaluation.evaluate_policy_cpu`. PPO is
Stable-Baselines3 PPO as `scripts/train_sb3.py --algo ppo` builds it (CPU) and RSL-RL with
the registered `myo_ppo_runner_cfg` through `scripts/train_mjlab.py` (GPU).
`myoChallengeRelocateP1-v0` and `myoFullBodyDirectional-v0` have no `mjlab` twin, so the
GPU comparison covers `myoElbowPose1D6MRandom-v0` and `myoMimic-v0`
([agreed](https://github.com/MyoHub/myosuite/pull/971#issuecomment-8064042962)).

**In one sentence:** with the same number of environment steps, TD3 tracks motions better
than PPO (GPU `myoMimic-v0`: return 8.68 instead of 4.82, position error 128 instead of
160 mm), does equally well on Elbow and clearly worse on `myoFullBodyDirectional-v0`, and
on the CPU it takes 8 to 14 times as long.

| Backend | Task | Envs (TD3 / PPO) | Env steps | Eval episodes |
| :--- | :--- | ---: | ---: | ---: |
| CPU | `myoElbowPose1D6MRandom-v0` | 4 / 1 | 196,608 | 20 |
| CPU | `myoChallengeRelocateP1-v0` | 4 / 1 | 196,608 | 16 |
| CPU | `myoFullBodyDirectional-v0` | 4 / 1 | 98,304 | 12 |
| CPU | `myoMimic-v0` | 4 / 1 | 98,304 | 10 (+ clips 0-9) |
| GPU | `myoElbowPose1D6MRandom-v0` | 512 / 512 | 983,040 | 20 |
| GPU | `myoMimic-v0` | 256 / 256 | 1,966,080 | 14 (+ clips 0-9) |

TD3 uses its defaults; on the GPU it adds `--batch-size 8192 --buffer-size 2048`. PPO
uses SB3's defaults (CPU) and the registered `myo_ppo_runner_cfg` (GPU). Memory columns
report the main process only (`ru_maxrss`) and torch's CUDA allocator only (MuJoCo Warp
buffers are not included).

Budgets are whole PPO rollouts (CPU: 2048 steps; GPU: envs x 24 steps) and whole TD3
vector steps, so both arms run exactly the same number of environment steps; both
commands reject budgets that would be rounded.

### Results

Mean ± std (sample, as `myosuite-training-bench table` prints it) over seeds 1, 2 and 3, after the
full budget. Code `3a878425`, 24 December 2026, myo_sim 0.3.0, GPU rows with `--overlap` (the default on
CUDA). One Ryzen 9 9950X with an RTX 5090; Python 3.13, torch 2.13, MuJoCo and mujoco-warp 3.11,
mjlab 1.6.0, SB3 2.7.1. GPU runs one at a time; CPU runs three at a time with 4 threads each, on a
machine shared with other jobs, so their training times are indicative. MPJPE is the mean position
error on clips 0 to 9. RAM is read before the final evaluation for TD3 and after it for PPO, so compare
it only roughly.

| Backend | Task | Method | Return | Solved at the end (%) | Episode steps | MPJPE (mm) | Training (s) | RAM (GB) | torch GPU memory (GB) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU | `myoElbowPose1D6MRandom-v0` | TD3 | 776.3 ± 1.2 | 100 ± 0 | 100.0 ± 0.0 | – | 844 ± 54 | 1.5 | – |
| CPU | `myoElbowPose1D6MRandom-v0` | PPO | 770.6 ± 1.6 | 100 ± 0 | 100.0 ± 0.0 | – | 78 ± 3 | 1.2 | – |
| CPU | `myoChallengeRelocateP1-v0` | TD3 | -275.4 ± 17.4 | 0 ± 0 | 9.3 ± 0.6 | – | 2498 ± 16 | 1.6 | – |
| CPU | `myoChallengeRelocateP1-v0` | PPO | -4164.9 ± 243.9 | 0 ± 0 | 150.0 ± 0.0 | – | 178 ± 5 | 1.3 | – |
| CPU | `myoFullBodyDirectional-v0` | TD3 | -8.46 ± 24.89 | 0 ± 0 | 109.4 ± 2.8 | – | 1927 ± 11 | 2.3 | – |
| CPU | `myoFullBodyDirectional-v0` | PPO | 18.99 ± 1.73 | 0 ± 0 | 49.2 ± 1.5 | – | 181 ± 3 | 1.5 | – |
| CPU | `myoMimic-v0` | TD3 | 5.88 ± 0.99 | 0 ± 0 | 54.9 ± 7.2 | 154 ± 3 | 2992 ± 21 | 3.4 | – |
| CPU | `myoMimic-v0` | PPO | 4.09 ± 0.31 | 0 ± 0 | 42.3 ± 3.8 | 180 ± 30 | 368 ± 5 | 2.9 | – |
| GPU | `myoElbowPose1D6MRandom-v0` | TD3 | 773.2 ± 1.4 | 100 ± 0 | 100.0 ± 0.0 | – | 13 ± 0 | 3.6 | 0.3 |
| GPU | `myoElbowPose1D6MRandom-v0` | PPO | 769.0 ± 2.0 | 100 ± 0 | 100.0 ± 0.0 | – | 22 ± 0 | 3.5 | 0.1 |
| GPU | `myoMimic-v0` | TD3 | 8.68 ± 0.68 | 0 ± 0 | 67.6 ± 5.0 | 128 ± 10 | 440 ± 1 | 5.2 | 7.2 |
| GPU | `myoMimic-v0` | PPO | 4.82 ± 0.08 | 0 ± 0 | 43.2 ± 2.5 | 160 ± 11 | 404 ± 1 | 4.8 | 0.9 |

- **Nothing is solved except Elbow.** The budgets are far from convergence on the other
  three tasks.
- **`myoChallengeRelocateP1-v0` is no win for TD3**, although its return is less negative. Every step
  costs reward, and the episode ends when the palm is more than 0.5 m from the object. TD3 ends it
  after 9 of 150 steps; PPO uses all 150. Per step both collect about the same (-29.5 and -27.8).
- **`myoFullBodyDirectional-v0`:** TD3 has a negative mean return and a large spread between
  seeds (-8 ± 25), but longer episodes (109 steps instead of 49). PPO is stable at 19.
- **`myoMimic-v0` on the CPU:** TD3 has the higher return (5.9 instead of 4.1); the position errors
  overlap (154 ± 3 and 180 ± 30 mm).

Learning curves: return after a quarter, half, three quarters and all of the steps, with the
training time in seconds.

| Backend | Task | Method | 25 % of the steps | 50 % | 75 % | 100 % |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| CPU | `myoElbowPose1D6MRandom-v0` | TD3 | 773.0 ± 1.3 (202 s) | 774.9 ± 0.8 (409 s) | 775.4 ± 1.8 (621 s) | 776.3 ± 1.2 (844 s) |
| CPU | `myoElbowPose1D6MRandom-v0` | PPO | 740.2 ± 13.6 (20 s) | 764.9 ± 3.9 (39 s) | 768.9 ± 2.3 (58 s) | 770.6 ± 1.6 (78 s) |
| CPU | `myoChallengeRelocateP1-v0` | TD3 | -296.1 ± 0.8 (581 s) | -285.1 ± 15.5 (1202 s) | -275.8 ± 16.9 (1847 s) | -275.4 ± 17.4 (2498 s) |
| CPU | `myoChallengeRelocateP1-v0` | PPO | -3817.7 ± 411.5 (45 s) | -3751.5 ± 376.0 (89 s) | -3933.1 ± 363.5 (134 s) | -4164.9 ± 243.9 (178 s) |
| CPU | `myoFullBodyDirectional-v0` | TD3 | -9.6 ± 21.3 (479 s) | 3.4 ± 8.0 (963 s) | 5.8 ± 16.1 (1445 s) | -8.5 ± 24.9 (1927 s) |
| CPU | `myoFullBodyDirectional-v0` | PPO | 17.3 ± 0.6 (46 s) | 19.0 ± 1.2 (90 s) | 19.1 ± 1.7 (136 s) | 19.0 ± 1.7 (181 s) |
| CPU | `myoMimic-v0` | TD3 | 4.6 ± 0.3 (750 s) | 5.6 ± 0.3 (1531 s) | 5.3 ± 0.1 (2265 s) | 5.9 ± 1.0 (2992 s) |
| CPU | `myoMimic-v0` | PPO | 3.5 ± 0.7 (91 s) | 4.1 ± 0.2 (183 s) | 4.4 ± 0.4 (275 s) | 4.1 ± 0.3 (368 s) |
| GPU | `myoElbowPose1D6MRandom-v0` | TD3 | 772.8 ± 0.3 (3 s) | 772.8 ± 0.7 (7 s) | 773.1 ± 1.3 (10 s) | 773.2 ± 1.4 (13 s) |
| GPU | `myoElbowPose1D6MRandom-v0` | PPO | 769.2 ± 2.1 (6 s) | 770.1 ± 2.7 (11 s) | 769.8 ± 2.8 (17 s) | 769.0 ± 2.0 (22 s) |
| GPU | `myoMimic-v0` | TD3 | 5.4 ± 0.8 (111 s) | 7.5 ± 0.6 (221 s) | 8.2 ± 0.6 (330 s) | 8.7 ± 0.7 (440 s) |
| GPU | `myoMimic-v0` | PPO | 4.4 ± 0.3 (101 s) | 5.1 ± 0.0 (201 s) | 5.0 ± 0.3 (303 s) | 4.8 ± 0.1 (404 s) |

### Six more GPU tasks, against SAC and PPO

The GPU tasks of the [`training/sac`](https://github.com/MyoHub/myosuite/pull/973) benchmark, with 512 environments, the
same steps and evaluation episodes, and seeds 1, 2 and 3 (25 December 2026, same code and machine as above; the
SAC and PPO rows are those of the SAC benchmark). TD3 ran twice: with its settings from above (batch 8192, buffer
2048, 2 updates per vector step) and with SAC's (batch 4096, buffer 4096, 8 updates). Cells: return (solved at any
step) and training time.

| Task | Env steps | PPO | TD3, 2 updates | TD3, 8 updates | SAC, 8 updates |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `myoHandReachRandom-v0` | 1,228,800 | 201.5 ± 124.6 (2 %) in 50 s | 340.0 ± 70.4 (5 %) in 45 s | 603.0 ± 67.3 (65 %) in 52 s | 644.4 ± 56.9 (85 %) in 74 s |
| `myoArmReachRandom-v0` | 1,228,800 | -62.5 ± 5.3 (0 %) in 66 s | -44.4 ± 10.5 (0 %) in 58 s | 14.0 ± 56.7 (10 %) in 61 s | 520.8 ± 83.7 (57 %) in 89 s |
| `myoHandPoseRandom-v0` | 1,228,800 | -286.5 ± 4.8 (0 %) in 42 s | -200.1 ± 9.6 (0 %) in 34 s | -179.6 ± 5.9 (0 %) in 54 s | -165.4 ± 6.0 (0 %) in 64 s |
| `myoLegRoughTerrainWalk-v0` | 2,457,600 | 70.1 ± 14.1 (0 %) in 118 s | 601.9 ± 209.1 (8 %) in 121 s | 4356.8 ± 6317.2 (33 %) in 138 s | 4933.8 ± 2592.9 (64 %) in 195 s |
| `myoChallengeTableTennisP0-v0` | 2,457,600 | 196.1 ± 35.1 (0 %) in 146 s | 134.9 ± 19.6 (0 %) in 143 s | 139.2 ± 16.7 (0 %) in 166 s | 142.9 ± 16.5 (0 %) in 251 s |
| `myoChallengeChaseTagFBP2-v0` | 2,457,600 | -85.3 ± 1.0 (0 %) in 158 s | -60.8 ± 3.9 (0 %) in 177 s | -64.0 ± 5.7 (0 %) in 197 s | -76.5 ± 9.9 (0 %) in 259 s |

With equal updates (last two columns), and calling a difference clear when it is larger than both standard deviations:

- **SAC is clearly better** on arm reaching and, by a small margin, on hand posing.
- **TD3 is clearly better** on ChaseTag, where no method solves the task.
- **No clear difference** on hand reaching, table tennis and rough terrain. On rough terrain the TD3 mean comes from one
  seed (11,648; the others reach 887 and 535), while all three SAC seeds improve (2,861 to 7,841).
- TD3 needs 15 to 34 % less time than SAC. SAC ran with `--compile`, TD3 without.
- With 2 updates per step, TD3 falls far behind on both reaching tasks and on rough terrain: use more updates there.

Reproduce one arm, for example (the CPU runs used `OMP_NUM_THREADS=4`):

```bash
python training/td3/scripts/benchmark_td3.py --backend cpu \
    --env-id myoElbowPose1D6MRandom-v0 --num-envs 4 --env-steps 196608 \
    --eval-every-steps 49152 --eval-episodes 20 --seed 1 --out-dir logs/td3_bench
myosuite-training-bench ppo --backend cpu \
    --env-id myoElbowPose1D6MRandom-v0 --env-steps 196608 \
    --eval-every-steps 49152 --eval-episodes 20 --seed 1 --out-dir logs/td3_bench
python training/td3/scripts/benchmark_td3.py --backend mjlab \
    --env-id myoMimic-v0 --num-envs 256 --env-steps 1966080 --eval-every-steps 491520 \
    --eval-episodes 14 --batch-size 8192 --buffer-size 2048 --num-updates 2 \
    --seed 1 --out-dir logs/td3_bench
myosuite-training-bench table logs/td3_bench
```

Checkpoints and evaluation logs will be pinned on a MyoHub Hugging Face repository at a
fixed revision before merge; no weights are committed to git.

## Tests

```bash
pytest training/td3/tests -m "not mjlab"
```
