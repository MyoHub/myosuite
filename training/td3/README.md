# Canonical TD3 (`training/td3`, `myosuite-td3`)

MyoSuite's TD3 trainer for CPU and `mjlab` GPU environments. It implements the FastTD3
variant of TD3: many parallel environments, a distributional (C51) twin critic with
clipped double Q, target policy smoothing, delayed policy updates, n-step returns and
per-environment exploration noise. Following
[`training-guidelines.md`](../../docs/source/developer/training-guidelines.md) and
[#961](https://github.com/MyoHub/myosuite/pull/961), this is the one TD3 implementation
under the family name `td3`, with essential parameters and no per-task presets.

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
| `scripts/benchmark_ppo.py`, `tests/` | MyoSuite code (Apache-2.0). |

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

Flags shared with `myosuite-sac` (`--env-id`, `--backend`, `--num-envs`,
`--max-global-steps`, `--seed`, `--run-dir`, `--batch-size`, `--buffer-size`,
`--num-updates`, `--policy-frequency`, `--num-steps`, `--gamma`, `--tau`, `--actor-lr`,
`--critic-lr`, `--eval-every`, `--eval-episodes`, `--compile`, ...) keep their names and
meaning. `myosuite-td3 --help` lists all.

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
  Evaluation of `myoMimic-v0` draws episode starts uniformly
  (`myosuite_training.evaluation.EVAL_TASK_KWARGS`), so they don't depend on the policy. `--no-reward-normalization`
  with explicit `--v-min/--v-max` restores the upstream behaviour.
- **Sizes from the action dimension**, as in `myosuite-sac`: up to 16 actuators use a
  256/512 actor/critic and `gamma = 0.97`, larger bodies 512/1024 and `gamma = 0.99`.
- **3-step returns** (`--num-steps 3`; FastTD3's base setting is 1) and a delayed actor
  update every 2 critic updates.
- As in FastTD3, the online actor proposes the smoothed target actions; there is no
  target actor.

## Benchmark against PPO

Protocol of [`training-guidelines.md`](../../docs/source/developer/training-guidelines.md#benchmark-against-ppo):
the four registered tasks with unmodified observations, actions and rewards; seeds 1, 2
and 3 for both arms; equal environment-step budgets; every checkpoint scored on fresh
seeded CPU episodes with `myosuite_training.evaluation.evaluate_policy_cpu`. PPO is
Stable-Baselines3 PPO as `scripts/train_sb3.py --algo ppo` builds it (CPU) and RSL-RL with
the registered `myo_ppo_runner_cfg` through `scripts/train_mjlab.py` (GPU).
`myoChallengeRelocateP1-v0` and `myoFullBodyDirectional-v0` have no `mjlab` twin, so the
GPU comparison covers `myoElbowPose1D6MRandom-v0` and `myoMimic-v0`.

**Status: running.** The tables below are filled in from the benchmark run; no claims are
made before then.

| Backend | Task | Envs (TD3 / PPO) | Env steps | Eval episodes |
| :--- | :--- | ---: | ---: | ---: |
| CPU | `myoElbowPose1D6MRandom-v0` | 4 / 1 | 196,608 | 20 |
| CPU | `myoChallengeRelocateP1-v0` | 4 / 1 | 196,608 | 16 |
| CPU | `myoFullBodyDirectional-v0` | 4 / 1 | 98,304 | 12 |
| CPU | `myoMimic-v0` | 4 / 1 | 98,304 | 10 (+ clips 0-9) |
| GPU | `myoElbowPose1D6MRandom-v0` | 512 / 512 | 983,040 | 20 |
| GPU | `myoMimic-v0` | 256 / 256 | 1,966,080 | 10 (+ clips 0-9) |

TD3 uses its defaults; on the GPU it adds `--batch-size 8192 --buffer-size 2048`. PPO
uses SB3's defaults (CPU) and the registered `myo_ppo_runner_cfg` (GPU). Memory columns
report the main process only (`ru_maxrss`) and torch's CUDA allocator only (MuJoCo Warp
buffers are not included).

Budgets are whole PPO rollouts (CPU: 2048 steps; GPU: envs x 24 steps) and whole TD3
vector steps, so both arms run exactly the same number of environment steps; the
harness rejects budgets that would be rounded.

Results (mean ± std over 3 seeds): *pending*.

Reproduce one arm, for example:

```bash
python training/td3/scripts/benchmark_ppo.py --method td3 --backend cpu \
    --env-id myoElbowPose1D6MRandom-v0 --num-envs 4 --env-steps 196608 \
    --eval-every-steps 49152 --eval-episodes 20 --seed 1 --out-dir logs/td3_bench
python training/td3/scripts/benchmark_ppo.py --method ppo --backend cpu \
    --env-id myoElbowPose1D6MRandom-v0 --env-steps 196608 \
    --eval-every-steps 49152 --eval-episodes 20 --seed 1 --out-dir logs/td3_bench
myosuite-training-bench table logs/td3_bench
```

Checkpoints and evaluation logs will be pinned on a MyoHub Hugging Face repository at a
fixed revision before merge; no weights are committed to git.

## Tests

```bash
pytest training/td3/tests -m "not mjlab"
```
