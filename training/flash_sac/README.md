# FlashSAC for MyoSuite (`myosuite-flashsac`)

Fast, stable off-policy Soft Actor-Critic ([Kim, Lee et al., arXiv:2604.04539](https://arxiv.org/abs/2604.04539)) adapted for MyoSuite's musculoskeletal tasks on both the **CPU** (`gymnasium` vectorised `make_env`) and **GPU** (`mjlab` / MuJoCo Warp) backends.

This is a self-contained training project (`training/flash_sac/`, import name `myosuite_flashsac`), outside the installable `myosuite` runtime wheel; see [`docs/source/developer/training-guidelines.md`](../../docs/source/developer/training-guidelines.md). Trained policies export directly to standard MyoSuite `.onnx` checkpoint bundles (`myosuite.utils.onnx_checkpoint`) so `myosuite` loads and evaluates them without importing `myosuite_flashsac`.

## Attribution and Licensing

FlashSAC is an external research method, **not** an original MyoSuite algorithm:

> Donghu Kim, Youngdo Lee, Minho Park, Kinam Kim, I Made Aswin Nahrendra, Takuma Seno, Sehee Min, Daniel Palenicek, Florian Vogt, Danica Kragic, Jan Peters, Jaegul Choo, Hojoon Lee.
> **FlashSAC: Fast and Stable Off-Policy Reinforcement Learning for High-Dimensional Robot Control.** 2026.
> [arXiv:2604.04539](https://arxiv.org/abs/2604.04539) ·
> upstream repository: [github.com/Holiday-Robot/FlashSAC](https://github.com/Holiday-Robot/FlashSAC) (MIT License)

FlashSAC algorithm components are adapted from the MIT-licensed [`Holiday-Robot/FlashSAC`](https://github.com/Holiday-Robot/FlashSAC) repository (`Copyright (c) 2026 Holiday Robotics`, not the separate BSD-3-Clause `rsl_rl_flashsac` wrapper), and the circular n-step `SimpleReplayBuffer` in `myosuite_flashsac/buffer.py` is adapted from MIT-licensed [`younggyoseo/FastTD3`](https://github.com/younggyoseo/FastTD3) (`Copyright (c) 2025 Younggyo Seo`) and [`pytorch-labs/LeanRL`](https://github.com/pytorch-labs/LeanRL) (`Copyright (c) 2024 LeanRL developers`). All upstream MIT copyright and permission notices are preserved verbatim in [`LICENSE`](LICENSE) and in the adapted source files:

| File | Provenance & License | Contents |
| :--- | :--- | :--- |
| `myosuite_flashsac/networks.py` | Adapted from [`Holiday-Robot/FlashSAC` `flash_rl/agents/flashSAC/{layer,network,agent}.py` and `flash_rl/agents/utils/distribution.py`](https://github.com/Holiday-Robot/FlashSAC) (MIT, Copyright (c) 2026 Holiday Robotics) | `UnitLinear`, `UnitBatchNorm`, `UnitRMSNorm`, `FlashSACBlock` (4x inverted residual with post-step weight norm projection), `FlashSACActor`, fused ensemble `FlashSACDoubleCritic`, `FlashSACTemperature`, `ZetaNoiseSampler` |
| `myosuite_flashsac/buffer.py` | `RewardNormalizer` adapted from [`Holiday-Robot/FlashSAC` `flash_rl/agents/utils/reward_normalization.py`](https://github.com/Holiday-Robot/FlashSAC) (MIT, Copyright (c) 2026 Holiday Robotics); circular n-step `SimpleReplayBuffer` adapted from [`younggyoseo/FastTD3` `fast_td3/fast_td3_utils.py`](https://github.com/younggyoseo/FastTD3) and LeanRL (MIT, Copyright (c) 2025 Younggyo Seo; Copyright (c) 2024 LeanRL developers) | Vectorised circular `SimpleReplayBuffer` with n-step returns and truncation handling, adaptive return-variance `RewardNormalizer` |
| `myosuite_flashsac/train.py` | Categorical distributional critic, actor, temperature, and warmup-cosine LR update rules adapted from `Holiday-Robot/FlashSAC` `flash_rl/agents/flashSAC/agent.py` (MIT); CLI, logging, and Issue `#953` evaluation loop new for MyoSuite (Apache-2.0) | `FlashSACConfig`, off-policy training loop (`num_updates=1`), deterministic CPU evaluation (`final_step` + `any_step` solved rates), and `myosuite-flashsac` CLI |
| `myosuite_flashsac/env.py` | New MyoSuite code (Apache-2.0, Copyright (c) MyoSuite Authors) | Unified vectorised adapter over `myosuite.make_env` for `backend="cpu"` and `backend="mjlab"` (terminal-state capture before reset; CPU-twin `action_space` bounds with `MyoActionCfg` fallback for `mjlab`-only tasks) |
| `myosuite_flashsac/presets.py` | New MyoSuite code (Apache-2.0, Copyright (c) MyoSuite Authors) | Per-task categorical value support, inverted-residual block counts/widths, and target entropy presets for MyoSuite's 4 benchmark tasks |
| `myosuite_flashsac/onnx_export.py` | New MyoSuite code (Apache-2.0, Copyright (c) MyoSuite Authors) | Folds frozen `UnitBatchNorm` running statistics and action bounds into a parity-verified standalone `.onnx` checkpoint bundle |

## Install

From a local MyoSuite checkout:

```bash
# CPU installation (--no-deps preserves the local editable myosuite checkout; add [rl,onnx] to run scripts/benchmark_ppo.py)
pip install -e ".[onnx]" torch tyro onnx
pip install --no-deps -e training/flash_sac

# GPU (mjlab) installation
pip install -e ".[mjlab,onnx]" onnx
pip install --no-deps -e training/flash_sac
```

Or from Git without a local checkout:

```bash
pip install "myosuite[mjlab,onnx] @ git+https://github.com/MyoHub/myosuite.git@dev"
pip install "git+https://github.com/MyoHub/myosuite.git@dev#subdirectory=training/flash_sac"
```

## Usage

```bash
# CPU vectorised training (4 parallel Gymnasium envs; writes to logs/flashsac/<env_id>_cpu_s1 by default)
myosuite-flashsac --env-id myoElbowPose1D6MRandom-v0 --backend cpu --num-envs 4 --max-global-steps 4096

# GPU mjlab parallel training (512 envs on CUDA; buffer_size is per-env)
myosuite-flashsac --env-id myoElbowPose1D6MRandom-v0 --backend mjlab --num-envs 512 --max-global-steps 480 --batch-size 2048 --buffer-size 2048

# Verify and roll out the exported standalone ONNX bundle (<run_dir>/model_final.onnx) without myosuite_flashsac:
python -m myosuite.utils.export_onnx verify --onnx logs/flashsac/myoElbowPose1D6MRandom-v0_cpu_s1/model_final.onnx --env myoElbowPose1D6MRandom-v0
```

## Benchmark against PPO

Per [`docs/source/developer/training-guidelines.md`](../../docs/source/developer/training-guidelines.md) and [`MyoHub/myosuite#953`](https://github.com/MyoHub/myosuite/issues/953), `myosuite-flashsac` was benchmarked side by side against PPO (Stable-Baselines3 `PPO("MlpPolicy")` on CPU via `scripts/train_sb3.py::_make_vec_env`; RSL-RL `myo_ppo_runner_cfg` on `mjlab` GPU via `scripts/train_mjlab.py::run_train`) across all four canonical registered tasks with unmodified observations, actions, and rewards over 3 matched seeds (`seeds = 1, 2, 3`) and identical environment-step budgets.

**Summary:** At matched short-horizon step budgets, FlashSAC (`UTD = 1`) reaches higher final return/solve rate than CPU PPO on `myoElbowPose1D6MRandom-v0` (`100.0 ± 0.0%` vs `73.3 ± 27.2%` final solved; `100.0%` by `8,192` steps) and higher return on CPU and GPU `myoMimic-v0` (`3.78 ± 0.55` vs `2.29 ± 0.11` on CPU; `3.35 ± 0.46` vs `2.31 ± 0.20` on GPU) while running `1.22x` faster in pure training steps/s on GPU `myoElbowPose1D6MRandom-v0` (`58,648` vs `47,996` steps/s, reaching `96.7 ± 4.7%` vs `100.0 ± 0.0%` final solved at `245,760` steps after trailing PPO `30.0%` vs `100.0%` at `122,880` steps), whereas PPO achieves better final return on CPU `myoChallengeRelocateP1-v0` (`-3397.10` vs `-3814.35`, after FlashSAC peaks at `-1033.09` at `6,144` steps) and `myoFullBodyDirectional-v0` (`15.24` vs `3.44`), lower `myoMimic-v0` pose error (`mpjpe_mm` `89.4` vs `132.5` mm on CPU; `85.3` vs `120.2` mm on GPU), slightly higher pure training steps/s on GPU `myoMimic-v0` (`4,914` vs `4,546` steps/s), and `3.0x–6.2x` higher CPU steps/s (`1`-env SB3 PPO vs `4`-env FlashSAC).

**Hardware & Software:** NVIDIA GeForce RTX 5090 (32 GB VRAM), AMD Ryzen 9 9950X (16 physical cores / 32 threads; CPU runs pinned per 8-core CCD via `taskset` with `OMP_NUM_THREADS=8`), Linux x86\_64, Python `3.13.12`, PyTorch `2.13.0+cu129`, MuJoCo `4.0.1` (`mujoco<4` is currently pinned in root `pyproject.toml`), `mjlab 1.6.0`, `myo_sim 0.2.5`. Every checkpoint was evaluated deterministically on fresh seeded CPU episodes (`seed + 10000 + ep`, `20` episodes on Elbow, `16` on Relocate, `12` on Directional, `10` episodes and clips `0..9` via `--eval-mimic-clips 10` on `myoMimic-v0`), reporting both `final_step` and `any_step` solved rates (`#953`). `Peak Torch VRAM (MB)` reports `torch.cuda.max_memory_allocated()` (PyTorch's CUDA caching allocator; MuJoCo-Warp allocates simulation state separately). Both FlashSAC and GPU PPO `Train Wall (s)` measure pure training-loop time excluding environment/motion setup and CPU evaluation (`Perf/collection_time + Perf/learning_time` logged per iteration by `scripts/train_mjlab.py::run_train`; full `run_train` wall time including setup is `6.05s` on Elbow and `22.67s` on `myoMimic-v0`).

### CPU Results (All 4 Benchmark Tasks, 3 Seeds `mean ± std`)

| Task (`env_id`) | Budget (`env_steps`) | Method | Return (`mean ± std`) | Final Solved % | Any-Step Solved % | Train Wall (s) | Throughput (steps/s) | Peak RSS (MB) |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `myoElbowPose1D6MRandom-v0` | `16,384` | PPO (`sb3`) | `622.74 ± 95.62` | `73.3 ± 27.2%` | `98.3 ± 2.4%` | `6.04 ± 0.12` | `2,715.2 ± 53.4` | `1,365` |
| `myoElbowPose1D6MRandom-v0` | `16,384` | **FlashSAC** | **`765.13 ± 1.68`** | **`100.0 ± 0.0%`** | **`100.0 ± 0.0%`** | `18.89 ± 0.68` | `868.3 ± 30.6` | `1,707` |
| `myoChallengeRelocateP1-v0` | `8,192` | PPO (`sb3`) | **`-3397.10 ± 49.85`** | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `7.13 ± 0.14` | `1,150.1 ± 23.5` | `1,393` |
| `myoChallengeRelocateP1-v0` | `8,192` | **FlashSAC** | `-3814.35 ± 394.45` *(peak `-1033.09` @ `6,144`)* | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `44.23 ± 1.29` | `185.4 ± 5.4` | `1,770` |
| `myoFullBodyDirectional-v0` | `4,096` | PPO (`sb3`) | **`15.24 ± 0.15`** | `0.0 ± 0.0%` | `100.0 ± 0.0%` | `6.65 ± 0.24` | `616.4 ± 21.3` | `1,600` |
| `myoFullBodyDirectional-v0` | `4,096` | **FlashSAC** | `3.44 ± 18.16` | `0.0 ± 0.0%` | `100.0 ± 0.0%` | `36.22 ± 4.83` | `115.1 ± 15.0` | `2,275` |
| `myoMimic-v0` *(CPU)* | `4,096` | PPO (`sb3`) | `2.29 ± 0.11` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `12.08 ± 0.32` | `339.4 ± 9.0` | `3,136` |
| `myoMimic-v0` *(CPU)* | `4,096` | **FlashSAC** | **`3.78 ± 0.55`** | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `36.02 ± 0.91` | `113.8 ± 2.8` | `3,365` |

*`myoMimic-v0` CPU clip-tracking metrics (first `10` clips, `clips=range(10)`):* **FlashSAC** `norm_return = 0.057 ± 0.001`, `tracked_to_end = 0.0%`, `mpjpe_mm = 132.5 ± 4.0` vs **PPO** `norm_return = 0.036 ± 0.002`, `tracked_to_end = 0.0%`, `mpjpe_mm = 89.4 ± 8.7`.

### GPU `mjlab` Results (Registered `mjlab` Twins, 3 Seeds `mean ± std`)

| Task (`env_id`) | Envs / Budget | Method | Return (`mean ± std`) | Final Solved % | Any-Step Solved % | Train Wall (s) | Throughput (steps/s) | Peak Torch VRAM (MB) | GPU Hours / Seed |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `myoElbowPose1D6MRandom-v0` | `512` / `245,760` | PPO (`rsl_rl`) | **`770.66 ± 2.12`** | **`100.0 ± 0.0%`** | `100.0 ± 0.0%` | `5.12 ± 0.06` | `47,996.3 ± 551.1` | `91` | `0.0014` |
| `myoElbowPose1D6MRandom-v0` | `512` / `245,760` | **FlashSAC** | `697.52 ± 36.76` | `96.7 ± 4.7%` | `100.0 ± 0.0%` | **`4.19 ± 0.07`** | **`58,648.0 ± 979.7`** | `260` | **`0.0012`** |
| `myoMimic-v0` | `256` / `49,152` | PPO (`rsl_rl`) | `2.31 ± 0.20` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | **`10.00 ± 0.11`** | **`4,914.1 ± 51.7`** | `1,185` | **`0.0028`** |
| `myoMimic-v0` | `256` / `49,152` | **FlashSAC** | **`3.35 ± 0.46`** | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `10.81 ± 0.09` | `4,546.3 ± 39.2` | `4,204` | `0.0030` |

*`myoMimic-v0` GPU clip-tracking metrics (first `10` clips, `clips=range(10)`):* **FlashSAC** `norm_return = 0.054 ± 0.008`, `tracked_to_end = 0.0%`, `mpjpe_mm = 120.2 ± 13.4` vs **PPO** `norm_return = 0.035 ± 0.004`, `tracked_to_end = 0.0%`, `mpjpe_mm = 85.3 ± 12.8`.

### Learning Curves (vs Environment Steps and Pure Training Wall-Clock Time)

Intermediate CPU PPO checkpoints are evaluated via `_on_rollout_start` right after each completed PPO epoch, GPU PPO checkpoints are evaluated at exact `(it + 1) * steps_per_iter` milestones from `model_<it>.pt` snapshots with measured cumulative `Perf/collection_time + Perf/learning_time` wall-clock times from `scripts/train_mjlab.py::run_train`, and the final row at the full step budget reports the post-final-epoch evaluation matching the results table above.

#### CPU Learning Curves (3-seed `mean ± std`)

| Task | `env_steps` | PPO Wall (s) | PPO Return (`Final Solved %`) | FlashSAC Wall (s) | FlashSAC Return (`Final Solved %`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `myoElbowPose1D6MRandom-v0` | `4,096` | `2.01` | `85.80 ± 38.73` (`5.0%`) | `4.77` | `695.09 ± 69.16` (`85.0%`) |
| `myoElbowPose1D6MRandom-v0` | `8,192` | `3.35` | `298.62 ± 138.59` (`20.0%`) | `9.56` | `757.80 ± 1.65` (`100.0%`) |
| `myoElbowPose1D6MRandom-v0` | `12,288` | `4.70` | `504.70 ± 170.84` (`58.3%`) | `14.29` | `763.44 ± 1.60` (`100.0%`) |
| `myoElbowPose1D6MRandom-v0` | `16,384` | `6.04` | `622.74 ± 95.62` (`73.3%`) | `18.89` | `765.13 ± 1.68` (`100.0%`) |
| `myoChallengeRelocateP1-v0` | `2,048` | `2.19` | `-3501.18 ± 74.67` (`0.0%`) | `10.73` | `-3276.84 ± 1584.09` (`0.0%`) |
| `myoChallengeRelocateP1-v0` | `4,096` | `3.83` | `-3378.26 ± 176.69` (`0.0%`) | `21.68` | `-1581.61 ± 1377.38` (`0.0%`) |
| `myoChallengeRelocateP1-v0` | `6,144` | `5.48` | `-3388.97 ± 180.17` (`0.0%`) | `32.87` | `-1033.09 ± 709.04` (`0.0%`) |
| `myoChallengeRelocateP1-v0` | `8,192` | `7.13` | `-3397.10 ± 49.85` (`0.0%`) | `44.23` | `-3814.35 ± 394.45` (`0.0%`) |
| `myoFullBodyDirectional-v0` | `2,048` | `3.57` | `15.02 ± 0.11` (`0.0%`) | `17.65` | `8.61 ± 9.35` (`0.0%`) |
| `myoFullBodyDirectional-v0` | `4,096` | `6.65` | `15.24 ± 0.15` (`0.0%`) | `36.22` | `3.44 ± 18.16` (`0.0%`) |
| `myoMimic-v0` | `2,048` | `6.40` | `2.32 ± 0.10` (`0.0%`) | `17.99` | `3.28 ± 0.68` (`0.0%`) |
| `myoMimic-v0` | `4,096` | `12.08` | `2.29 ± 0.11` (`0.0%`) | `36.02` | `3.78 ± 0.55` (`0.0%`) |

#### GPU `mjlab` Learning Curves (3-seed `mean ± std`)

| Task | `env_steps` | PPO Wall (s) | PPO Return (`Final Solved %`) | FlashSAC Wall (s) | FlashSAC Return (`Final Solved %`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `myoElbowPose1D6MRandom-v0` | `61,440` | `1.38` | `520.62 ± 33.49` (`41.7%`) | `1.12` | `68.00 ± 41.00` (`11.7%`) |
| `myoElbowPose1D6MRandom-v0` | `122,880` | `2.63` | `757.51 ± 3.33` (`100.0%`) | `2.15` | `250.11 ± 91.36` (`30.0%`) |
| `myoElbowPose1D6MRandom-v0` | `184,320` | `3.88` | `767.33 ± 1.44` (`100.0%`) | `3.16` | `321.18 ± 170.32` (`45.0%`) |
| `myoElbowPose1D6MRandom-v0` | `245,760` | `5.12` | `770.66 ± 2.12` (`100.0%`) | `4.19` | `697.52 ± 36.76` (`96.7%`) |
| `myoMimic-v0` | `12,288` | `2.62` | `2.23 ± 0.12` (`0.0%`) | `2.77` | `3.31 ± 0.18` (`0.0%`) |
| `myoMimic-v0` | `24,576` | `5.08` | `2.22 ± 0.14` (`0.0%`) | `5.46` | `3.53 ± 0.08` (`0.0%`) |
| `myoMimic-v0` | `36,864` | `7.54` | `2.23 ± 0.13` (`0.0%`) | `8.14` | `3.49 ± 0.22` (`0.0%`) |
| `myoMimic-v0` | `49,152` | `10.00` | `2.31 ± 0.20` (`0.0%`) | `10.81` | `3.35 ± 0.46` (`0.0%`) |

### Benchmark Commands & Artifact Status

All FlashSAC and PPO rows, learning curves, `any_step` + `final_step` solved rates, `myoMimic-v0` clip-tracking metrics, and memory figures are produced by [`scripts/benchmark_ppo.py`](scripts/benchmark_ppo.py) (which writes isolated per-run directories under `<out_dir>/<backend>/<env_id>/<method>_s<seed>/`):

```bash
for seed in 1 2 3; do
  for method in ppo flashsac; do
    # CPU (all 4 benchmark tasks)
    python training/flash_sac/scripts/benchmark_ppo.py --method "$method" --backend cpu --env-id myoElbowPose1D6MRandom-v0 --num-envs 4 --env-steps 16384 --eval-every-steps 4096 --batch-size 256 --buffer-size 4096 --eval-episodes 20 --seed "$seed"
    python training/flash_sac/scripts/benchmark_ppo.py --method "$method" --backend cpu --env-id myoChallengeRelocateP1-v0 --num-envs 4 --env-steps 8192 --eval-every-steps 2048 --batch-size 256 --buffer-size 2048 --eval-episodes 16 --seed "$seed"
    python training/flash_sac/scripts/benchmark_ppo.py --method "$method" --backend cpu --env-id myoFullBodyDirectional-v0 --num-envs 4 --env-steps 4096 --eval-every-steps 2048 --batch-size 256 --buffer-size 2048 --eval-episodes 12 --seed "$seed"
    python training/flash_sac/scripts/benchmark_ppo.py --method "$method" --backend cpu --env-id myoMimic-v0 --num-envs 4 --env-steps 4096 --eval-every-steps 2048 --batch-size 256 --buffer-size 2048 --eval-episodes 10 --eval-mimic-clips 10 --seed "$seed"

    # GPU mjlab (both registered mjlab twins)
    python training/flash_sac/scripts/benchmark_ppo.py --method "$method" --backend mjlab --env-id myoElbowPose1D6MRandom-v0 --num-envs 512 --env-steps 245760 --eval-every-steps 61440 --batch-size 2048 --buffer-size 2048 --eval-episodes 20 --seed "$seed"
    python training/flash_sac/scripts/benchmark_ppo.py --method "$method" --backend mjlab --env-id myoMimic-v0 --num-envs 256 --env-steps 49152 --eval-every-steps 12288 --batch-size 2048 --buffer-size 1024 --eval-episodes 10 --eval-mimic-clips 10 --seed "$seed"
  done
done
```

> **Merge gates & artifact status (`training-guidelines.md`):**
> 1. `myoChallengeRelocateP1-v0` and `myoFullBodyDirectional-v0` have no `mjlab` twin registered on `dev`, so GPU results cover only the two tasks with registered `mjlab` twins (CPU training and evaluation cover all four required tasks); maintainer sign-off is required for any backend exception.
> 2. Per [`AGENTS.md`](../../AGENTS.md) (*Model weights*), no `.pt` or `.onnx` weight files are committed to git. Checkpoints and evaluation logs from the runs above are **not yet uploaded/pinned on Hugging Face** and require pinning to a `MyoHub` Hugging Face repository revision before merge.

## Tests

```bash
pytest training/flash_sac/tests -v
```
