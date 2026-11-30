# Canonical Soft Actor-Critic (`training/sac`) for MyoSuite

Standalone, high-throughput distributional Soft Actor-Critic (`SAC`) training package (`myosuite-sac`) for MyoSuite CPU and `mjlab` GPU environments. Following [`docs/source/developer/training-guidelines.md`](../../docs/source/developer/training-guidelines.md), `training/sac/` provides MyoSuite's canonical `SAC` implementation with essential parameters rather than separate paper-branded trainers.

## Key Algorithmic Components & Attribution

`myosuite-sac` integrates complementary mechanisms validated on high-dimensional musculoskeletal control:

1. **Continuous Gaussian Distributional Twin Critic & Dimension-wise Entropy Modulation (`DEM`)** — adapted from **FastDSAC** (*Xue, Wang et al., "FastDSAC: Breaking the Speed Barrier of Distributional Soft Actor-Critic for Continuous Control", arXiv:2603.12612, 2026*; [`EIT-EAST-Lab/FastDSAC_official`](https://github.com/EIT-EAST-Lab/FastDSAC_official), **MIT License**):
   - Evaluates twin `(mean, std)` Q-distributions in fused batched GEMMs (`torch.baddbmm`) with bounded variance-ratio Huber loss — avoiding fixed `[-v, v]` C51 value-support clipping across tasks ranging from `-3500` contact penalties (`myoChallengeRelocateP1-v0`) to bounded tracking rewards (`myoMimic-v0`).
   - Allocates exploration entropy per muscle actuator (`softmax(logits / T) * n_act`) so postural/stance agonists can act deterministically while swing/synergist muscles explore.
2. **Hyperspherical Feature Bottleneck & Truncated-Zeta Temporal Noise Persistence** — adapted from **FlashSAC** (*Kim, Lee et al., "FlashSAC: Fast and Stable Off-Policy Reinforcement Learning for High-Dimensional Robot Control", arXiv:2604.04539, 2026*; [`Holiday-Robot/FlashSAC`](https://github.com/Holiday-Robot/FlashSAC), **MIT License**):
   - Projects pre-head representations onto the $\sqrt{d}$-hypersphere (`HypersphereNorm`, ONNX-native) to prevent high-UTD critic representation drift and late-training value collapse without stateful BatchNorm lag.
   - Repeats sampled action noise across heavy-tailed multi-step durations ($k \sim \text{Zeta}(\mu = 2.0)$, $1 \le k \le 16$) at zero parameter or host-sync cost so first-order muscle activation dynamics do not low-pass filter exploration into zero joint motion.
3. **Vectorised `n`-Step Circular Replay Buffer & Welford Observation Normalization** — adapted from [`younggyoseo/FastTD3`](https://github.com/younggyoseo/FastTD3) and [`pytorch-labs/LeanRL`](https://github.com/pytorch-labs/LeanRL) (**MIT License**; see [`LICENSE`](LICENSE)).
4. **MyoSuite Musculoskeletal Integration (`Apache-2.0`)** — unified CPU (`sync`/`async` Gymnasium) and `mjlab>=1.6` (`auto_reset=False` exact pre-reset `terminal_obs`) vector wrapper, actuator-count-adaptive network sizing (`n_act <= 16` vs `n_act > 16` without per-`env_id` lookup tables), optional `1 / n_act` initial temperature scaling (`--scale-alpha-by-action-dim`, `--target-sigma`), and standalone `.onnx` + deployment manifest export (`myosuite.utils.onnx_checkpoint`).

Full upstream MIT notices and the Apache-2.0 license text are included in [`LICENSE`](LICENSE).

## Installation

`myosuite-sac` uses `myosuite.utils.deployment_manifest` and `myosuite.utils.export_onnx` from `dev`, so install `myosuite` from the same checkout (or `dev`) before installing `training/sac`:

```bash
# From a MyoSuite checkout:
pip install -e .
pip install -e "training/sac[onnx,test]"

# Optional GPU mjlab backend (requires mjlab>=1.6) and PPO benchmark extras:
pip install -e "training/sac[mjlab,rl]"
```

## Quickstart

```bash
# Train on CPU (all 4 canonical benchmark tasks supported out of the box):
myosuite-sac --env-id myoElbowPose1D6MRandom-v0 --backend cpu --num-envs 4 --max-global-steps 4096

# Train on GPU via mjlab with torch.compile and bfloat16 AMP:
myosuite-sac --env-id myoElbowPose1D6MRandom-v0 --backend mjlab --num-envs 512 --max-global-steps 480 --batch-size 2048 --buffer-size 2048 --compile

# Verify and roll out the exported standalone ONNX bundle (<run_dir>/model_final.onnx) without myosuite_sac:
python -m myosuite.utils.export_onnx verify --onnx logs/sac/myoElbowPose1D6MRandom-v0_cpu_s1/model_final.onnx --env myoElbowPose1D6MRandom-v0

# Suggested starting flags for custom 200+-muscle locomotion tasks:
myosuite-sac --env-id myoMimic-v0 --backend mjlab --num-envs 256 --alpha-init 0.1 --scale-alpha-by-action-dim --target-sigma 0.15 --compile
```

## Benchmark against PPO

Per [`docs/source/developer/training-guidelines.md`](../../docs/source/developer/training-guidelines.md) and [`MyoHub/myosuite#953`](https://github.com/MyoHub/myosuite/issues/953), `myosuite-sac` was benchmarked side by side against PPO (Stable-Baselines3 `PPO("MlpPolicy")` on CPU via `scripts/train_sb3.py::_make_vec_env`; RSL-RL `myo_ppo_runner_cfg` on `mjlab` GPU via `scripts/train_mjlab.py::run_train`) across all four canonical registered tasks with unmodified observations, actions, and rewards over 3 matched seeds (`seeds = 1, 2, 3`) and identical environment-step budgets.

**Summary:** At matched step budgets, `myosuite-sac` (`num_updates = 2` gradient updates per vectorised step) achieves clearly higher final returns than CPU PPO on 3 of 4 canonical CPU benchmark tasks (`myoElbowPose1D6MRandom-v0`: `100.0 ± 0.0%` vs `73.3 ± 27.2%` final solved, reaching `100.0%` by `4,096` steps in `6.20s`; `myoChallengeRelocateP1-v0`: `-417.11 ± 132.44` vs `-3397.10 ± 49.85`; `myoMimic-v0`: `3.77 ± 0.37` vs `2.29 ± 0.11`) and comparable return within 3-seed variance on `myoFullBodyDirectional-v0` (`16.67 ± 7.36` vs `15.24 ± 0.15`, after trailing `4.84 ± 17.87` vs `15.02` at `2,048` steps), plus higher return than GPU PPO on `myoMimic-v0` (`3.84 ± 0.49` vs `2.31 ± 0.20`) while matching `100.0 ± 0.0%` final solved on GPU `myoElbowPose1D6MRandom-v0` by `122,880` steps (`764.63` vs `757.51` at `122,880`; `767.78 ± 5.08` vs `770.66 ± 2.12` at `245,760`), whereas PPO runs at higher raw environment steps/s (`4.3x–9.7x` on `1`-env CPU SB3; `1.2x–1.9x` across canonical and extended GPU runs) and lower `myoMimic-v0` pose error (`89.4` vs `129.6` mm on CPU; `85.3` vs `127.1` mm on GPU).

**Hardware & Software:** NVIDIA GeForce RTX 5090 (32 GB VRAM), AMD Ryzen 9 9950X (16 physical cores / 32 threads; CPU runs pinned per 8-core CCD via `taskset` with `OMP_NUM_THREADS=8`), Linux x86\_64, Python `3.13.12`, PyTorch `2.13.0+cu129`, MuJoCo `4.0.1` (`mujoco<4` is currently pinned in root `pyproject.toml`; `7/7` package tests also verified under `mujoco 3.11.0`), `mjlab 1.6.0`, `myo_sim 0.2.5`. Every checkpoint was evaluated deterministically on fresh seeded CPU episodes (`seed + 10000 + ep`, `20` episodes on Elbow, `16` on Relocate, `12` on Directional, `10` episodes and clips `0..9` via `--eval-mimic-clips 10` on `myoMimic-v0`), reporting both `final_step` and `any_step` solved rates (`#953`). `Peak Torch VRAM (MB)` reports `torch.cuda.max_memory_allocated()`. `Train Wall (s)` measures pure training-loop time excluding environment/motion setup, one-time `torch.compile` warmup, and CPU evaluation.

### CPU Results (All 4 Benchmark Tasks, 3 Seeds `mean ± std`)

| Task (`env_id`) | Envs / Budget (`env_steps`) | Method | Return (`mean ± std`) | Final Solved % | Any-Step Solved % | Train Wall (s) | Throughput (steps/s) | Peak RSS (MB) | CPU Core-h / Seed (8c) |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `myoElbowPose1D6MRandom-v0` | `1` / `16,384` | PPO (`sb3`) | `622.74 ± 95.62` | `73.3 ± 27.2%` | `98.3 ± 2.4%` | `6.04 ± 0.12` | `2,715.2 ± 53.4` | `1,365` | `0.013` |
| `myoElbowPose1D6MRandom-v0` | `4` / `16,384` | **SAC** | **`770.68 ± 2.10`** | **`100.0 ± 0.0%`** | **`100.0 ± 0.0%`** | `25.80 ± 0.42` | `635.1 ± 10.4` | `1,559` | `0.057` |
| `myoChallengeRelocateP1-v0` | `1` / `8,192` | PPO (`sb3`) | `-3397.10 ± 49.85` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `7.13 ± 0.14` | `1,150.1 ± 23.5` | `1,393` | `0.016` |
| `myoChallengeRelocateP1-v0` | `4` / `8,192` | **SAC** | **`-417.11 ± 132.44`** | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `51.19 ± 0.56` | `160.0 ± 1.7` | `1,604` | `0.114` |
| `myoFullBodyDirectional-v0` | `1` / `4,096` | PPO (`sb3`) | `15.24 ± 0.15` | `0.0 ± 0.0%` | `100.0 ± 0.0%` | `6.65 ± 0.24` | `616.4 ± 21.3` | `1,600` | `0.015` |
| `myoFullBodyDirectional-v0` | `4` / `4,096` | **SAC** | **`16.67 ± 7.36`** | `0.0 ± 0.0%` | `100.0 ± 0.0%` | `64.70 ± 2.68` | `63.4 ± 2.6` | `2,129` | `0.144` |
| `myoMimic-v0` *(CPU)* | `1` / `4,096` | PPO (`sb3`) | `2.29 ± 0.11` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `12.08 ± 0.32` | `339.4 ± 9.0` | `3,136` | `0.027` |
| `myoMimic-v0` *(CPU)* | `4` / `4,096` | **SAC** | **`3.77 ± 0.37`** | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `91.16 ± 2.94` | `45.0 ± 1.5` | `3,340` | `0.203` |

*`myoMimic-v0` CPU clip-tracking metrics (`clips=range(10)`):* **SAC** `norm_return = 0.059 ± 0.001`, `tracked_to_end = 0.0%`, `mpjpe_mm = 129.6 ± 3.3` vs **PPO** `norm_return = 0.036 ± 0.002`, `tracked_to_end = 0.0%`, `mpjpe_mm = 89.4 ± 8.7`.

### GPU `mjlab` Results (Registered `mjlab` Twins, `--compile`, 3 Seeds `mean ± std`)

| Task (`env_id`) | Envs / Budget | Method | Return (`mean ± std`) | Final Solved % | Any-Step Solved % | Train Wall (s) | Throughput (steps/s) | Peak Torch VRAM (MB) | GPU Hours / Seed |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `myoElbowPose1D6MRandom-v0` | `512` / `245,760` | PPO (`rsl_rl`) | **`770.66 ± 2.12`** | **`100.0 ± 0.0%`** | `100.0 ± 0.0%` | **`5.12 ± 0.06`** | **`47,996.3 ± 551.1`** | `91` | **`0.0014`** |
| `myoElbowPose1D6MRandom-v0` | `512` / `245,760` | **SAC** | `767.78 ± 5.08` | **`100.0 ± 0.0%`** | `100.0 ± 0.0%` | `7.35 ± 2.34` *(`5.24s` warm)* | `36,556.8 ± 9,921.6` *(`46,860` warm)* | `294` | `0.0020` |
| `myoMimic-v0` | `256` / `49,152` | PPO (`rsl_rl`) | `2.31 ± 0.20` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | **`10.00 ± 0.11`** | **`4,914.1 ± 51.7`** | `1,185` | **`0.0028`** |
| `myoMimic-v0` | `256` / `49,152` | **SAC** | **`3.84 ± 0.49`** | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `12.58 ± 2.27` *(`10.96s` warm)* | `4,023.4 ± 643.6` *(`4,485` warm)* | `4,059` | `0.0035` |

*`myoMimic-v0` GPU clip-tracking metrics (`clips=range(10)`):* **SAC** `norm_return = 0.060 ± 0.001`, `tracked_to_end = 0.0%`, `mpjpe_mm = 127.1 ± 2.0` vs **PPO** `norm_return = 0.035 ± 0.004`, `tracked_to_end = 0.0%`, `mpjpe_mm = 85.3 ± 12.8`.

### Learning Curves (vs Environment Steps and Pure Training Wall-Clock Time)

#### CPU Learning Curves (3-seed `mean ± std`)

| Task | `env_steps` | PPO Wall (s) | PPO Return (`Final Solved %`) | SAC Wall (s) | SAC Return (`Final Solved %`) |
| :--- | ---: | ---: | :--- | ---: | :--- |
| `myoElbowPose1D6MRandom-v0` | `4,096` | `2.01` | `85.80 ± 38.73` (`5.0%`) | `6.20` | **`747.67 ± 9.98` (`100.0%`)** |
| `myoElbowPose1D6MRandom-v0` | `8,192` | `3.35` | `298.62 ± 138.59` (`20.0%`) | `12.54` | `761.31 ± 1.99` (`100.0%`) |
| `myoElbowPose1D6MRandom-v0` | `12,288` | `4.70` | `504.70 ± 170.84` (`58.3%`) | `19.19` | `766.69 ± 2.53` (`100.0%`) |
| `myoElbowPose1D6MRandom-v0` | `16,384` | `6.04` | `622.74 ± 95.62` (`73.3%`) | `25.80` | **`770.68 ± 2.10` (`100.0%`)** |
| `myoChallengeRelocateP1-v0` | `2,048` | `2.19` | `-3501.18 ± 74.67` (`0.0%`) | `11.77` | `-1747.80 ± 1510.21` (`0.0%`) |
| `myoChallengeRelocateP1-v0` | `4,096` | `3.83` | `-3378.26 ± 176.69` (`0.0%`) | `24.29` | `-605.18 ± 339.43` (`0.0%`) |
| `myoChallengeRelocateP1-v0` | `6,144` | `5.48` | `-3388.97 ± 180.17` (`0.0%`) | `37.39` | `-426.12 ± 145.19` (`0.0%`) |
| `myoChallengeRelocateP1-v0` | `8,192` | `7.13` | `-3397.10 ± 49.85` (`0.0%`) | `51.19` | **`-417.11 ± 132.44` (`0.0%`)** |
| `myoFullBodyDirectional-v0` | `2,048` | `3.57` | `15.02 ± 0.11` (`0.0%`) | `34.30` | `4.84 ± 17.87` (`0.0%`) |
| `myoFullBodyDirectional-v0` | `4,096` | `6.65` | `15.24 ± 0.15` (`0.0%`) | `64.70` | **`16.67 ± 7.36` (`0.0%`)** |
| `myoMimic-v0` | `2,048` | `6.40` | `2.32 ± 0.10` (`0.0%`) | `45.97` | `3.76 ± 0.52` (`0.0%`) |
| `myoMimic-v0` | `4,096` | `12.08` | `2.29 ± 0.11` (`0.0%`) | `91.16` | **`3.77 ± 0.37` (`0.0%`)** |

#### GPU `mjlab` Learning Curves (3-seed `mean ± std`)

| Task | `env_steps` | PPO Wall (s) | PPO Return (`Final Solved %`) | SAC Wall (s) | SAC Return (`Final Solved %`) |
| :--- | ---: | ---: | :--- | ---: | :--- |
| `myoElbowPose1D6MRandom-v0` | `61,440` | `1.38` | `520.62 ± 33.49` (`41.7%`) | `2.65` | `149.25 ± 98.29` (`23.3%`) |
| `myoElbowPose1D6MRandom-v0` | `122,880` | `2.63` | `757.51 ± 3.33` (`100.0%`) | `4.18` | **`764.63 ± 5.48` (`100.0%`)** |
| `myoElbowPose1D6MRandom-v0` | `184,320` | `3.88` | `767.33 ± 1.44` (`100.0%`) | `5.78` | `765.89 ± 6.97` (`100.0%`) |
| `myoElbowPose1D6MRandom-v0` | `245,760` | `5.12` | `770.66 ± 2.12` (`100.0%`) | `7.35` | `767.78 ± 5.08` (`100.0%`) |
| `myoMimic-v0` | `12,288` | `2.62` | `2.23 ± 0.12` (`0.0%`) | `3.26` | `3.69 ± 0.29` (`0.0%`) |
| `myoMimic-v0` | `24,576` | `5.08` | `2.22 ± 0.14` (`0.0%`) | `5.97` | `3.59 ± 0.24` (`0.0%`) |
| `myoMimic-v0` | `36,864` | `7.54` | `2.23 ± 0.13` (`0.0%`) | `9.25` | `3.39 ± 0.11` (`0.0%`) |
| `myoMimic-v0` | `49,152` | `10.00` | `2.31 ± 0.20` (`0.0%`) | `12.58` | **`3.84 ± 0.49` (`0.0%`)** |

### Extended Registered-Task Benchmarks vs PPO

Additional 3-seed (`seeds = 1, 2, 3`) runs via [`scripts/benchmark_ppo.py`](scripts/benchmark_ppo.py) on 3D fingertip reaching (`myoFingerReachRandom-v0`), longer-horizon motion tracking (`myoMimic-v0` `196,608` steps), and lower-body locomotion (`myoLegDirectionalForward-v0`):

| Backend | Task (`env_id`) | Envs / Step Budget | PPO Return (`Final` / `Any %`) | PPO Wall / `sps` | **SAC** Return (`Final` / `Any %`) | **SAC** Wall / `sps` | SAC Compute / Seed |
| :--- | :--- | ---: | :--- | ---: | :--- | ---: | ---: |
| CPU | `myoFingerReachRandom-v0` | `4` / `16,384` | `-21.05 ± 0.19` (`0.0%` / `0.0%`) | `6.28s` (`2,611`) | **`214.87 ± 63.60`** (`6.7%` / **`31.7%`**) | `26.77 ± 0.62s` (`612`) | `0.059` CPU core-h |
| CPU | `myoFingerReachRandom-v0` | `4` / `32,768` | `-20.79 ± 3.20` (`0.0%` / `0.0%`) | `11.92s` (`2,749`) | **`378.08 ± 67.01`** (**`26.7%` / `55.0%`**) | `53.86 ± 1.60s` (`609`) | `0.120` CPU core-h |
| GPU `mjlab` | `myoFingerReachRandom-v0` | `512` / `491,520` | `346.88 ± 22.72` (`16.7%` / `51.7%`) | `12.10s` (`40,627`) | **`354.06 ± 12.12`** (`16.7%` / **`71.7%`**) | `22.40 ± 4.99s` (`23,250`) | `0.0062` GPU-h |
| GPU `mjlab` | `myoMimic-v0` (`354M`) | `256` / `196,608` | `2.77 ± 0.49` (`0.0%`) | `38.98s` (`5,043`) | **`3.88 ± 0.42`** (`0.0%`, `131.4 mm`) | `75.11 ± 1.41s` (`2,619`) | `0.0209` GPU-h |
| GPU `mjlab` | `myoLegDirectionalForward-v0` (`80M`) | `512` / `245,760` | **`50.90 ± 4.93`** (`0.0%`) | `6.91s` (`35,596`) | `29.90 ± 0.06` (`0.0%`) | `10.58 ± 1.69s` (`23,877`) | `0.0029` GPU-h |

**Aggregate Compute Budgets & Training Times (All Reported Runs, 3 Seeds Each):**
* **CPU (`18` runs / method across `6` task-budget rows, `245,760` total env steps / method, pinned to 8 Ryzen 9 9950X physical cores):** **SAC** `15.67 min` (`940.4s`) pure training wall time (`2.09` CPU core-hours total; `11.64 min` / `1.55` core-hours for the 4 canonical tasks) vs **PPO (`sb3`)** `2.51 min` (`150.3s`, `0.33` CPU core-hours total).
* **GPU `mjlab` (`15` runs / method across `5` task-budget rows, `3,686,400` total env steps / method on 1× RTX 5090):** **SAC** `6.40 min` (`384.1s`) pure training wall time (`0.107` GPU-hours total; `1.00 min` / `0.017` GPU-hours for the 2 canonical `mjlab` tasks) vs **PPO (`rsl_rl`)** `3.66 min` (`219.3s`, `0.061` GPU-hours total).

### Reproducing All Benchmark Rows

```bash
for seed in 1 2 3; do
  for method in ppo sac; do
    # Canonical CPU tasks
    python training/sac/scripts/benchmark_ppo.py --method "$method" --backend cpu --env-id myoElbowPose1D6MRandom-v0 --num-envs 4 --env-steps 16384 --eval-every-steps 4096 --batch-size 256 --buffer-size 4096 --num-updates 2 --eval-episodes 20 --seed "$seed"
    python training/sac/scripts/benchmark_ppo.py --method "$method" --backend cpu --env-id myoChallengeRelocateP1-v0 --num-envs 4 --env-steps 8192 --eval-every-steps 2048 --batch-size 256 --buffer-size 2048 --num-updates 2 --eval-episodes 16 --seed "$seed"
    python training/sac/scripts/benchmark_ppo.py --method "$method" --backend cpu --env-id myoFullBodyDirectional-v0 --num-envs 4 --env-steps 4096 --eval-every-steps 2048 --batch-size 256 --buffer-size 2048 --num-updates 2 --eval-episodes 12 --seed "$seed"
    python training/sac/scripts/benchmark_ppo.py --method "$method" --backend cpu --env-id myoMimic-v0 --num-envs 4 --env-steps 4096 --eval-every-steps 2048 --batch-size 256 --buffer-size 2048 --num-updates 2 --eval-episodes 10 --eval-mimic-clips 10 --seed "$seed"

    # Canonical GPU mjlab tasks
    python training/sac/scripts/benchmark_ppo.py --method "$method" --backend mjlab --env-id myoElbowPose1D6MRandom-v0 --num-envs 512 --env-steps 245760 --eval-every-steps 61440 --batch-size 2048 --buffer-size 2048 --num-updates 2 --compile --eval-episodes 20 --seed "$seed"
    python training/sac/scripts/benchmark_ppo.py --method "$method" --backend mjlab --env-id myoMimic-v0 --num-envs 256 --env-steps 49152 --eval-every-steps 12288 --batch-size 2048 --buffer-size 1024 --num-updates 2 --compile --eval-episodes 10 --eval-mimic-clips 10 --seed "$seed"

    # Extended tasks
    python training/sac/scripts/benchmark_ppo.py --method "$method" --backend cpu --env-id myoFingerReachRandom-v0 --num-envs 4 --env-steps 16384 --eval-every-steps 4096 --batch-size 256 --buffer-size 4096 --num-updates 2 --eval-episodes 20 --seed "$seed"
    python training/sac/scripts/benchmark_ppo.py --method "$method" --backend cpu --env-id myoFingerReachRandom-v0 --num-envs 4 --env-steps 32768 --eval-every-steps 8192 --batch-size 256 --buffer-size 8192 --num-updates 2 --eval-episodes 20 --seed "$seed"
    python training/sac/scripts/benchmark_ppo.py --method "$method" --backend mjlab --env-id myoFingerReachRandom-v0 --num-envs 512 --env-steps 491520 --eval-every-steps 122880 --batch-size 2048 --buffer-size 2048 --num-updates 2 --compile --eval-episodes 20 --seed "$seed"
    python training/sac/scripts/benchmark_ppo.py --method "$method" --backend mjlab --env-id myoMimic-v0 --num-envs 256 --env-steps 196608 --eval-every-steps 49152 --batch-size 2048 --buffer-size 2048 --num-updates 2 --compile --eval-episodes 10 --eval-mimic-clips 10 --seed "$seed"
    python training/sac/scripts/benchmark_ppo.py --method "$method" --backend mjlab --env-id myoLegDirectionalForward-v0 --num-envs 512 --env-steps 245760 --eval-every-steps 49152 --batch-size 2048 --buffer-size 2048 --num-updates 2 --compile --eval-episodes 12 --seed "$seed"
  done
done
```

> **Merge gates & artifact status (`training-guidelines.md`):**
> 1. `myoChallengeRelocateP1-v0` and `myoFullBodyDirectional-v0` have no `mjlab` twin registered on `dev`, so GPU results cover the tasks with registered `mjlab` twins while CPU training and evaluation cover all four required tasks.
> 2. Per [`AGENTS.md`](../../AGENTS.md) (*Model weights*), no `.pt` or `.onnx` weight files are committed to git. Checkpoints and evaluation logs require pinning to a `MyoHub` Hugging Face repository revision before merge.

## Tests

```bash
pytest training/sac/tests -v
```
