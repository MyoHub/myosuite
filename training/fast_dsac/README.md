# FastDSAC for MyoSuite (`myosuite-fastdsac`)

Parallel off-policy Distributional Soft Actor-Critic with Dimension-wise Entropy Modulation ([Xue, Wang et al., arXiv:2603.12612](https://arxiv.org/abs/2603.12612)) adapted for MyoSuite's musculoskeletal tasks on both the **CPU** (`gymnasium` vectorised `make_env`) and **GPU** (`mjlab` / MuJoCo Warp) backends.

This is a self-contained training project (`training/fast_dsac/`, import name `myosuite_fastdsac`), outside the installable `myosuite` runtime wheel; see [`docs/source/developer/training-guidelines.md`](../../docs/source/developer/training-guidelines.md). Trained policies export directly to standard MyoSuite `.onnx` checkpoint bundles (`myosuite.utils.onnx_checkpoint`) so `myosuite` loads and evaluates them without importing `myosuite_fastdsac`.

## Attribution and Licensing

FastDSAC is an external research method, **not** an original MyoSuite algorithm:

> Jun Xue, Junze Wang, Xinming Zhang, Shanze Wang, Yanjun Chen, Wei Zhang.
> **FastDSAC: Unlocking the Potential of Maximum Entropy RL in High-Dimensional Humanoid Control.** 2026.
> [arXiv:2603.12612](https://arxiv.org/abs/2603.12612) ·
> upstream repository: [github.com/EIT-EAST-Lab/FastDSAC\_official](https://github.com/EIT-EAST-Lab/FastDSAC_official) (MIT License)

Upstream FastDSAC additionally incorporates and credits MIT / BSD-2-Clause / Apache-2.0 components from FastTD3 (`younggyoseo/FastTD3`), LeanRL (`pytorch-labs/LeanRL`), TD3 (`sfujim/TD3`), SAC (`haarnoja/sac`), SpinningUp, Stable-Baselines3, `pytorch_sac`, NVIDIA, and `google/reincarnating_rl`. All upstream copyright and third-party notices (`Copyright (c) 2026 FastDSAC authors and EIT-EAST-Lab`) are preserved verbatim in [`LICENSE`](LICENSE) and in the adapted source files:

| File | Provenance & License | Contents |
| :--- | :--- | :--- |
| `myosuite_fastdsac/networks.py` | Adapted from [`EIT-EAST-Lab/FastDSAC_official` `fast_sac/fast_sac.py` and `fast_sac/fast_sac_learned_temperature.py`](https://github.com/EIT-EAST-Lab/FastDSAC_official) (MIT, Copyright (c) 2026 FastDSAC authors and EIT-EAST-Lab) | `DEMActor` (Dimension-wise Entropy Modulation weights summing to `n_act`), `LearnedTempDEMActor`, fused twin `GaussianDistCritic` (`(mean, std)` Gaussian distributional value heads) |
| `myosuite_fastdsac/buffer.py` | Adapted from [`EIT-EAST-Lab/FastDSAC_official` `fast_sac/fast_sac_utils.py`](https://github.com/EIT-EAST-Lab/FastDSAC_official) (MIT, Copyright (c) 2026 FastDSAC authors and EIT-EAST-Lab; Copyright (c) 2025 Younggyo Seo; Copyright (c) 2024 LeanRL developers) | Vectorised circular `SimpleReplayBuffer` with n-step returns and truncation handling, `EmpiricalNormalization`, `RewardNormalizer` |
| `myosuite_fastdsac/train.py` | Variance-weighted Huber Gaussian distributional critic, DEM actor, and entropy-temperature (`alpha`) update equations adapted from `EIT-EAST-Lab/FastDSAC_official` `fast_sac/train.py` (MIT); CLI, logging, and Issue `#953` evaluation loop new for MyoSuite (Apache-2.0) | `FastDSACConfig`, off-policy training loop (`num_updates=2`, `policy_frequency=2`), deterministic CPU evaluation (`final_step` + `any_step` solved rates), and `myosuite-fastdsac` CLI |
| `myosuite_fastdsac/env.py` | New MyoSuite code (Apache-2.0, Copyright (c) MyoSuite Authors) | Unified vectorised adapter over `myosuite.make_env` for `backend="cpu"` and `backend="mjlab"` (terminal-state capture before reset; CPU-twin `action_space` bounds with `MyoActionCfg` fallback for `mjlab`-only tasks) |
| `myosuite_fastdsac/presets.py` | New MyoSuite code (Apache-2.0, Copyright (c) MyoSuite Authors) | Per-task network width, n-step horizon, reward scaling, and DEM entropy presets for MyoSuite's 4 benchmark tasks |
| `myosuite_fastdsac/onnx_export.py` | New MyoSuite code (Apache-2.0, Copyright (c) MyoSuite Authors) | Folds frozen `EmpiricalNormalization` + action bounds into a parity-verified standalone `.onnx` checkpoint bundle |

## Install

From a local MyoSuite checkout:

```bash
# CPU installation (--no-deps preserves the local editable myosuite checkout; add [rl,onnx] to run scripts/benchmark_ppo.py)
pip install -e ".[onnx]" torch tyro onnx
pip install --no-deps -e training/fast_dsac

# GPU (mjlab) installation
pip install -e ".[mjlab,onnx]" onnx
pip install --no-deps -e training/fast_dsac
```

Or from Git without a local checkout:

```bash
pip install "myosuite[mjlab,onnx] @ git+https://github.com/MyoHub/myosuite.git@dev"
pip install "git+https://github.com/MyoHub/myosuite.git@dev#subdirectory=training/fast_dsac"
```

## Usage

```bash
# CPU vectorised training (4 parallel Gymnasium envs; writes to logs/fastdsac/<env_id>_cpu_s1 by default)
myosuite-fastdsac --env-id myoElbowPose1D6MRandom-v0 --backend cpu --num-envs 4 --max-global-steps 4096

# GPU mjlab parallel training (512 envs on CUDA; buffer_size is per-env)
myosuite-fastdsac --env-id myoElbowPose1D6MRandom-v0 --backend mjlab --num-envs 512 --max-global-steps 480 --batch-size 2048 --buffer-size 2048

# Verify and roll out the exported standalone ONNX bundle (<run_dir>/model_final.onnx) without myosuite_fastdsac:
python -m myosuite.utils.export_onnx verify --onnx logs/fastdsac/myoElbowPose1D6MRandom-v0_cpu_s1/model_final.onnx --env myoElbowPose1D6MRandom-v0
```

## Benchmark against PPO

Per [`docs/source/developer/training-guidelines.md`](../../docs/source/developer/training-guidelines.md) and [`MyoHub/myosuite#953`](https://github.com/MyoHub/myosuite/issues/953), `myosuite-fastdsac` was benchmarked side by side against PPO (Stable-Baselines3 `PPO("MlpPolicy")` on CPU via `scripts/train_sb3.py::_make_vec_env`; RSL-RL `myo_ppo_runner_cfg` on `mjlab` GPU via `scripts/train_mjlab.py::run_train`) across all four canonical registered tasks with unmodified observations, actions, and rewards over 3 matched seeds (`seeds = 1, 2, 3`) and identical environment-step budgets.

**Summary:** At matched short-horizon step budgets, FastDSAC achieves higher final returns than PPO on 3 of 4 CPU tasks (`myoElbowPose1D6MRandom-v0`: `100.0 ± 0.0%` vs `73.3 ± 27.2%` final solved; `myoChallengeRelocateP1-v0`: `-1527.14 ± 418.54` vs `-3397.10 ± 49.85`; `myoMimic-v0`: `3.81 ± 0.40` vs `2.29 ± 0.11`) and on `mjlab` `myoMimic-v0` (`3.95 ± 0.56` vs `2.31 ± 0.20`, running `1.08x` faster at `51,723` vs `47,996` pure training steps/s on GPU Elbow where both reach `100.0%` final solved, though PPO reaches `100%` earlier at `122,880` vs `184,320` steps), whereas PPO achieves higher return on CPU `myoFullBodyDirectional-v0` (`15.24 ± 0.15` vs `3.31 ± 11.56`), lower `myoMimic-v0` pose error (`mpjpe_mm` `89.4` vs `131.4` mm on CPU; `85.3` vs `131.6` mm on GPU), slightly higher pure training steps/s on GPU `myoMimic-v0` (`4,914` vs `4,599` steps/s), and `4.1x–7.6x` higher CPU steps/s (`1`-env SB3 PPO vs `4`-env FastDSAC at `UTD = 2`).

**Hardware & Software:** NVIDIA GeForce RTX 5090 (32 GB VRAM), AMD Ryzen 9 9950X (16 physical cores / 32 threads; CPU runs pinned per 8-core CCD via `taskset` with `OMP_NUM_THREADS=8`), Linux x86\_64, Python `3.13.12`, PyTorch `2.13.0+cu129`, MuJoCo `4.0.1` (`mujoco<4` is currently pinned in root `pyproject.toml`), `mjlab 1.6.0`, `myo_sim 0.2.5`. Every checkpoint was evaluated deterministically on fresh seeded CPU episodes (`seed + 10000 + ep`, `20` episodes on Elbow, `16` on Relocate, `12` on Directional, `10` episodes and clips `0..9` via `--eval-mimic-clips 10` on `myoMimic-v0`), reporting both `final_step` and `any_step` solved rates (`#953`). `Peak Torch VRAM (MB)` reports `torch.cuda.max_memory_allocated()` (PyTorch's CUDA caching allocator; MuJoCo-Warp allocates simulation state separately). Both FastDSAC and GPU PPO `Train Wall (s)` measure pure training-loop time excluding environment/motion setup and CPU evaluation (`Perf/collection_time + Perf/learning_time` logged per iteration by `scripts/train_mjlab.py::run_train`; full `run_train` wall time including setup is `6.05s` on Elbow and `22.67s` on `myoMimic-v0`).

### CPU Results (All 4 Benchmark Tasks, 3 Seeds `mean ± std`)

| Task (`env_id`) | Budget (`env_steps`) | Method | Return (`mean ± std`) | Final Solved % | Any-Step Solved % | Train Wall (s) | Throughput (steps/s) | Peak RSS (MB) |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `myoElbowPose1D6MRandom-v0` | `16,384` | PPO (`sb3`) | `622.74 ± 95.62` | `73.3 ± 27.2%` | `98.3 ± 2.4%` | `6.04 ± 0.12` | `2,715.2 ± 53.4` | `1,365` |
| `myoElbowPose1D6MRandom-v0` | `16,384` | **FastDSAC** | **`763.03 ± 4.13`** | **`100.0 ± 0.0%`** | **`100.0 ± 0.0%`** | `24.63 ± 0.78` | `666.0 ± 20.8` | `1,704` |
| `myoChallengeRelocateP1-v0` | `8,192` | PPO (`sb3`) | `-3397.10 ± 49.85` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `7.13 ± 0.14` | `1,150.1 ± 23.5` | `1,393` |
| `myoChallengeRelocateP1-v0` | `8,192` | **FastDSAC** | **`-1527.14 ± 418.54`** | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `54.03 ± 1.42` | `151.7 ± 4.0` | `1,741` |
| `myoFullBodyDirectional-v0` | `4,096` | PPO (`sb3`) | **`15.24 ± 0.15`** | `0.0 ± 0.0%` | `100.0 ± 0.0%` | `6.65 ± 0.24` | `616.4 ± 21.3` | `1,600` |
| `myoFullBodyDirectional-v0` | `4,096` | **FastDSAC** | `3.31 ± 11.56` | `0.0 ± 0.0%` | `100.0 ± 0.0%` | `43.44 ± 1.68` | `94.4 ± 3.6` | `2,281` |
| `myoMimic-v0` *(CPU)* | `4,096` | PPO (`sb3`) | `2.29 ± 0.11` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `12.08 ± 0.32` | `339.4 ± 9.0` | `3,136` |
| `myoMimic-v0` *(CPU)* | `4,096` | **FastDSAC** | **`3.81 ± 0.40`** | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `71.94 ± 3.64` | `57.1 ± 2.8` | `3,443` |

*`myoMimic-v0` CPU clip-tracking metrics (first `10` clips, `clips=range(10)`):* **FastDSAC** `norm_return = 0.061 ± 0.004`, `tracked_to_end = 0.0%`, `mpjpe_mm = 131.4 ± 1.9` vs **PPO** `norm_return = 0.036 ± 0.002`, `tracked_to_end = 0.0%`, `mpjpe_mm = 89.4 ± 8.7`.

### GPU `mjlab` Results (Registered `mjlab` Twins, 3 Seeds `mean ± std`)

| Task (`env_id`) | Envs / Budget | Method | Return (`mean ± std`) | Final Solved % | Any-Step Solved % | Train Wall (s) | Throughput (steps/s) | Peak Torch VRAM (MB) | GPU Hours / Seed |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `myoElbowPose1D6MRandom-v0` | `512` / `245,760` | PPO (`rsl_rl`) | **`770.66 ± 2.12`** | **`100.0 ± 0.0%`** | `100.0 ± 0.0%` | `5.12 ± 0.06` | `47,996.3 ± 551.1` | `91` | `0.0014` |
| `myoElbowPose1D6MRandom-v0` | `512` / `245,760` | **FastDSAC** | `765.90 ± 2.55` | **`100.0 ± 0.0%`** | `100.0 ± 0.0%` | **`4.75 ± 0.01`** | **`51,722.8 ± 103.7`** | `208` | **`0.0013`** |
| `myoMimic-v0` | `256` / `49,152` | PPO (`rsl_rl`) | `2.31 ± 0.20` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | **`10.00 ± 0.11`** | **`4,914.1 ± 51.7`** | `1,185` | **`0.0028`** |
| `myoMimic-v0` | `256` / `49,152` | **FastDSAC** | **`3.95 ± 0.56`** | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `10.69 ± 0.08` | `4,598.5 ± 33.1` | `4,067` | `0.0030` |

*`myoMimic-v0` GPU clip-tracking metrics (first `10` clips, `clips=range(10)`):* **FastDSAC** `norm_return = 0.063 ± 0.002`, `tracked_to_end = 0.0%`, `mpjpe_mm = 131.6 ± 2.6` vs **PPO** `norm_return = 0.035 ± 0.004`, `tracked_to_end = 0.0%`, `mpjpe_mm = 85.3 ± 12.8`.

### Learning Curves (vs Environment Steps and Pure Training Wall-Clock Time)

Intermediate CPU PPO checkpoints are evaluated via `_on_rollout_start` right after each completed PPO epoch, GPU PPO checkpoints are evaluated at exact `(it + 1) * steps_per_iter` milestones from `model_<it>.pt` snapshots with measured cumulative `Perf/collection_time + Perf/learning_time` wall-clock times from `scripts/train_mjlab.py::run_train`, and the final row at the full step budget reports the post-final-epoch evaluation matching the results table above.

#### CPU Learning Curves (3-seed `mean ± std`)

| Task | `env_steps` | PPO Wall (s) | PPO Return (`Final Solved %`) | FastDSAC Wall (s) | FastDSAC Return (`Final Solved %`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `myoElbowPose1D6MRandom-v0` | `4,096` | `2.01` | `85.80 ± 38.73` (`5.0%`) | `6.03` | `698.44 ± 66.59` (`91.7%`) |
| `myoElbowPose1D6MRandom-v0` | `8,192` | `3.35` | `298.62 ± 138.59` (`20.0%`) | `12.21` | `758.57 ± 3.17` (`100.0%`) |
| `myoElbowPose1D6MRandom-v0` | `12,288` | `4.70` | `504.70 ± 170.84` (`58.3%`) | `18.39` | `762.74 ± 3.12` (`100.0%`) |
| `myoElbowPose1D6MRandom-v0` | `16,384` | `6.04` | `622.74 ± 95.62` (`73.3%`) | `24.63` | `763.03 ± 4.13` (`100.0%`) |
| `myoChallengeRelocateP1-v0` | `2,048` | `2.19` | `-3501.18 ± 74.67` (`0.0%`) | `13.05` | `-3846.74 ± 431.16` (`0.0%`) |
| `myoChallengeRelocateP1-v0` | `4,096` | `3.83` | `-3378.26 ± 176.69` (`0.0%`) | `26.34` | `-3069.48 ± 841.35` (`0.0%`) |
| `myoChallengeRelocateP1-v0` | `6,144` | `5.48` | `-3388.97 ± 180.17` (`0.0%`) | `40.26` | `-2955.12 ± 1293.25` (`0.0%`) |
| `myoChallengeRelocateP1-v0` | `8,192` | `7.13` | `-3397.10 ± 49.85` (`0.0%`) | `54.03` | `-1527.14 ± 418.54` (`0.0%`) |
| `myoFullBodyDirectional-v0` | `2,048` | `3.57` | `15.02 ± 0.11` (`0.0%`) | `21.21` | `-24.93 ± 14.43` (`0.0%`) |
| `myoFullBodyDirectional-v0` | `4,096` | `6.65` | `15.24 ± 0.15` (`0.0%`) | `43.44` | `3.31 ± 11.56` (`0.0%`) |
| `myoMimic-v0` | `2,048` | `6.40` | `2.32 ± 0.10` (`0.0%`) | `35.35` | `3.67 ± 0.38` (`0.0%`) |
| `myoMimic-v0` | `4,096` | `12.08` | `2.29 ± 0.11` (`0.0%`) | `71.94` | `3.81 ± 0.40` (`0.0%`) |

#### GPU `mjlab` Learning Curves (3-seed `mean ± std`)

| Task | `env_steps` | PPO Wall (s) | PPO Return (`Final Solved %`) | FastDSAC Wall (s) | FastDSAC Return (`Final Solved %`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `myoElbowPose1D6MRandom-v0` | `61,440` | `1.38` | `520.62 ± 33.49` (`41.7%`) | `1.29` | `19.82 ± 59.47` (`11.7%`) |
| `myoElbowPose1D6MRandom-v0` | `122,880` | `2.63` | `757.51 ± 3.33` (`100.0%`) | `2.46` | `231.71 ± 372.21` (`36.7%`) |
| `myoElbowPose1D6MRandom-v0` | `184,320` | `3.88` | `767.33 ± 1.44` (`100.0%`) | `3.60` | `766.94 ± 2.33` (`100.0%`) |
| `myoElbowPose1D6MRandom-v0` | `245,760` | `5.12` | `770.66 ± 2.12` (`100.0%`) | `4.75` | `765.90 ± 2.55` (`100.0%`) |
| `myoMimic-v0` | `12,288` | `2.62` | `2.23 ± 0.12` (`0.0%`) | `2.73` | `3.77 ± 0.32` (`0.0%`) |
| `myoMimic-v0` | `24,576` | `5.08` | `2.22 ± 0.14` (`0.0%`) | `5.39` | `3.69 ± 0.38` (`0.0%`) |
| `myoMimic-v0` | `36,864` | `7.54` | `2.23 ± 0.13` (`0.0%`) | `8.04` | `3.74 ± 0.41` (`0.0%`) |
| `myoMimic-v0` | `49,152` | `10.00` | `2.31 ± 0.20` (`0.0%`) | `10.69` | `3.95 ± 0.56` (`0.0%`) |

### Benchmark Commands & Artifact Status

All FastDSAC and PPO rows, learning curves, `any_step` + `final_step` solved rates, `myoMimic-v0` clip-tracking metrics, and memory figures are produced by [`scripts/benchmark_ppo.py`](scripts/benchmark_ppo.py) (which writes isolated per-run directories under `<out_dir>/<backend>/<env_id>/<method>_s<seed>/`):

```bash
for seed in 1 2 3; do
  for method in ppo fastdsac; do
    # CPU (all 4 benchmark tasks)
    python training/fast_dsac/scripts/benchmark_ppo.py --method "$method" --backend cpu --env-id myoElbowPose1D6MRandom-v0 --num-envs 4 --env-steps 16384 --eval-every-steps 4096 --batch-size 256 --buffer-size 4096 --eval-episodes 20 --seed "$seed"
    python training/fast_dsac/scripts/benchmark_ppo.py --method "$method" --backend cpu --env-id myoChallengeRelocateP1-v0 --num-envs 4 --env-steps 8192 --eval-every-steps 2048 --batch-size 256 --buffer-size 2048 --eval-episodes 16 --seed "$seed"
    python training/fast_dsac/scripts/benchmark_ppo.py --method "$method" --backend cpu --env-id myoFullBodyDirectional-v0 --num-envs 4 --env-steps 4096 --eval-every-steps 2048 --batch-size 256 --buffer-size 2048 --eval-episodes 12 --seed "$seed"
    python training/fast_dsac/scripts/benchmark_ppo.py --method "$method" --backend cpu --env-id myoMimic-v0 --num-envs 4 --env-steps 4096 --eval-every-steps 2048 --batch-size 256 --buffer-size 2048 --eval-episodes 10 --eval-mimic-clips 10 --seed "$seed"

    # GPU mjlab (both registered mjlab twins)
    python training/fast_dsac/scripts/benchmark_ppo.py --method "$method" --backend mjlab --env-id myoElbowPose1D6MRandom-v0 --num-envs 512 --env-steps 245760 --eval-every-steps 61440 --batch-size 2048 --buffer-size 2048 --eval-episodes 20 --seed "$seed"
    python training/fast_dsac/scripts/benchmark_ppo.py --method "$method" --backend mjlab --env-id myoMimic-v0 --num-envs 256 --env-steps 49152 --eval-every-steps 12288 --batch-size 2048 --buffer-size 1024 --eval-episodes 10 --eval-mimic-clips 10 --seed "$seed"
  done
done
```

> **Merge gates & artifact status (`training-guidelines.md`):**
> 1. `myoChallengeRelocateP1-v0` and `myoFullBodyDirectional-v0` have no `mjlab` twin registered on `dev`, so GPU results cover only the two tasks with registered `mjlab` twins (CPU training and evaluation cover all four required tasks); maintainer sign-off is required for any backend exception.
> 2. Per [`AGENTS.md`](../../AGENTS.md) (*Model weights*), no `.pt` or `.onnx` weight files are committed to git. Checkpoints and evaluation logs from the runs above are **not yet uploaded/pinned on Hugging Face** and require pinning to a `MyoHub` Hugging Face repository revision before merge.

## Tests

```bash
pytest training/fast_dsac/tests -v
```
