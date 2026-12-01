# Canonical Soft Actor-Critic (`training/sac`) for MyoSuite

Standalone, high-throughput distributional Soft Actor-Critic (`SAC`) training package (`myosuite-sac`) for MyoSuite CPU and `mjlab` GPU environments. Following [`docs/source/developer/training-guidelines.md`](../../docs/source/developer/training-guidelines.md) (`#961` / Discussion `#965`), `training/sac/` provides MyoSuite's canonical `SAC` implementation with essential parameters rather than separate paper-branded trainers (complementing the generic Stable-Baselines3 CPU CLI wrapper `scripts/train_sb3.py --algo sac`, which wraps vanilla single-step CPU SB3 SAC without `mjlab` GPU vectorisation, distributional critics, or temporal Zeta noise).

## Key Algorithmic Components & Attribution

`myosuite-sac` integrates complementary mechanisms validated on high-dimensional musculoskeletal control:

1. **Continuous Gaussian Distributional Twin Critic & Dimension-wise Entropy Modulation (`DEM`)** — adapted from **FastDSAC** (*Xue, Wang et al., "FastDSAC: Breaking the Speed Barrier of Distributional Soft Actor-Critic for Continuous Control", arXiv:2603.12612, 2026*; [`EIT-EAST-Lab/FastDSAC_official`](https://github.com/EIT-EAST-Lab/FastDSAC_official), **MIT License**; building on the DSAC-T twin Gaussian distributional formulation of *Duan et al., IEEE TPAMI 2025*):
   - Evaluates twin `(mean, std)` Q-distributions in fused batched GEMMs (`torch.baddbmm`) with bounded variance-ratio Huber loss — avoiding fixed `[-v, v]` C51 value-support clipping across tasks ranging from `-3500` contact penalties (`myoChallengeRelocateP1-v0`) to `>10,000` locomotion returns (`myoLegRoughTerrainWalk-v0`).
   - Allocates exploration entropy per muscle actuator (clipping temperature-scaled DEM logits to `[-3, 3]`, modulating them per environment by `[0.5, 1.5]`, and applying `softmax * n_act`) so postural/stance agonists can act deterministically while swing/synergist muscles explore.
2. **Signed Bottleneck Hyperspherical Normalization & Truncated-Zeta Temporal Noise Persistence** — adapted from **FlashSAC** (*Kim, Lee et al., "FlashSAC: Fast and Stable Off-Policy Reinforcement Learning for High-Dimensional Robot Control", arXiv:2604.04539, 2026*; [`Holiday-Robot/FlashSAC`](https://github.com/Holiday-Robot/FlashSAC), **MIT License**):
   - Projects bottleneck pre-head representations (`h3 = max(16, hidden_dim // 4, min(256, n_act))`) onto the full signed $\sqrt{d}$-hypersphere (`HypersphereNorm -> SiLU`, ONNX-native) while keeping fast `ReLU` hidden trunks — preventing high-UTD critic drift and positive-orthant rank collapse on `200+`-muscle models without CPU slowdown.
   - Repeats sampled action noise across heavy-tailed multi-step durations ($k \sim \text{Zeta}(\mu = 2.0)$, $1 \le k \le 16$) at zero parameter or host-sync cost so first-order muscle activation dynamics do not low-pass filter exploration into zero joint motion.
3. **Vectorised `n`-Step Circular Replay Buffer & Welford Observation Normalization** — adapted from [`younggyoseo/FastTD3`](https://github.com/younggyoseo/FastTD3) and [`pytorch-labs/LeanRL`](https://github.com/pytorch-labs/LeanRL) (**MIT License**). Both now live in the shared [`training/common`](../common) package (`myosuite-training`), whose [`LICENSE`](../common/LICENSE) carries their notices.
4. **MyoSuite Musculoskeletal Integration (`Apache-2.0`)** — unified CPU (`sync`/`async` Gymnasium) and `mjlab>=1.6` (`auto_reset=False` exact pre-reset `terminal_obs`) vector wrapper (`myosuite_training.adapters.VecEnvAdapter`), backend-aware replay defaults (`batch_size=4096, num_updates=8` on `mjlab` GPU; `batch_size=256, num_updates=2` on CPU), actuator-count-adaptive network sizing without per-`env_id` lookup tables, and standalone `.onnx` + deployment manifest export (`myosuite_training.artifacts`, built on `myosuite.utils.onnx_checkpoint`).

Full upstream MIT notices and the Apache-2.0 license text are included in [`LICENSE`](LICENSE).

## Installation

`myosuite-sac` depends on the shared `myosuite-training` package in [`training/common`](../common), which is not on PyPI yet, so install MyoSuite, then `training/common`, then `training/sac` from the same checkout or git revision (`uv pip install -e training/sac` picks up `training/common` from the checkout). `require_myosuite_apis()` checks the MyoSuite APIs it uses before a run starts:

```bash
# From a MyoSuite checkout (or install all three from the same git revision):
pip install -e .
pip install -e "training/common[torch,onnx,test]"
pip install -e "training/sac[onnx,test]"

# Optional GPU mjlab backend (requires mjlab>=1.6) and PPO benchmark extras:
pip install -e "training/sac[mjlab,rl]"
```

## Quickstart

```bash
# Train on CPU (all 4 canonical benchmark tasks supported out of the box):
myosuite-sac --env-id myoElbowPose1D6MRandom-v0 --backend cpu --num-envs 4 --max-global-steps 4096

# Train a 39-muscle hand reaching policy on GPU via mjlab (512 parallel envs, 1.23M steps):
myosuite-sac --env-id myoHandReachRandom-v0 --backend mjlab --num-envs 512 --max-global-steps 2400 --compile

# Verify and roll out the exported standalone ONNX bundle (<run_dir>/model_final.onnx) without myosuite_sac:
python -m myosuite.utils.export_onnx verify --onnx logs/sac/myoHandReachRandom-v0_mjlab_s1/model_final.onnx --env myoHandReachRandom-v0
```

## Benchmark against PPO

Per [`docs/source/developer/training-guidelines.md`](../../docs/source/developer/training-guidelines.md) (`#961`) and [`MyoHub/myosuite#953`](https://github.com/MyoHub/myosuite/issues/953), `myosuite-sac` was benchmarked side by side against PPO (Stable-Baselines3 `PPO("MlpPolicy")` on CPU via `scripts/train_sb3.py::_make_vec_env`; RSL-RL `myo_ppo_runner_cfg` on `mjlab` GPU via `scripts/train_mjlab.py::run_train`) across:

1. **Realistic Multi-Million-Step Multi-DoF GPU `mjlab` Tasks (`512` parallel envs, `1.23M–2.46M` steps, `39–354` muscles)** — testing off-policy sample reuse where musculoskeletal simulation dominates wall-clock cost, and
2. **Canonical 4-Task Reference Suite (`CPU` + registered `mjlab` twins)** — covering the 4-task baseline suite in `training-guidelines.md`.

All runs used unmodified environment observations, actions, and rewards over 3 matched seeds (`seeds = 1, 2, 3`) and identical environment-step budgets.

> **`myoMimic-v0` returns need a rerun.** The runs below used the trainer's earlier evaluator, which reused one environment for all evaluation episodes, so `myoMimic-v0`'s adaptive start states (return-based bins, resets near recent failures) let each policy's earlier episodes move its later starts. Evaluation now goes through `myosuite_training.evaluation`, which draws Mimic starts uniformly. The clip-tracking metrics (MPJPE, normalized return, tracked to end) play every clip from its start and were not affected, and the change applies to `myoMimic-v0` only.

**Summary of Realistic GPU `mjlab` Results:** While on-policy PPO (`rsl_rl`) runs `1.6x–1.9x` faster per raw environment step on `512` GPU envs, `myosuite-sac` (`num_updates = 8, batch_size = 4096`) reuses expensive coupled-tendon and contact transitions from replay to achieve **substantially higher final returns and solve rates on the 39–50 muscle manipulation tasks — surpassing PPO's final (`1.23M`-step) return in `2.3x–2.4x` less wall-clock time — and solves rough-terrain locomotion on 2 of 3 seeds (`66.7 ± 47.1%`)**:
- **`myoHandReachRandom-v0` (`39` coupled hand muscles, `1.23M` steps):** **SAC** solves **`45.0 ± 21.6%` final / `76.7 ± 6.2%` any-step** (`575.23 ± 73.73` return in `86.00s`) while **PPO** reaches `0.0 ± 0.0%` final / `1.7 ± 2.4%` any-step (`196.19 ± 120.77` in `47.50s`); SAC already reaches **`409.42 ± 22.21` (`11.7%` any-step) in `20.49s`** (`2.3x` faster wall-clock than PPO's `47.50s` final return).
- **`myoArmReachRandom-v0` (`50` upper-limb muscles, `1.23M` steps):** **SAC** solves **`35.0 ± 16.3%` final / `65.0 ± 4.1%` any-step** (`+464.45 ± 92.73` in `99.49s`) while **PPO** stays at `0.0%` (`-68.46 ± 9.66` in `61.23s`); SAC surpasses PPO's final return by its first checkpoint (`-26.97` in **`25.31s`**, `2.4x` faster than `61.23s`).
- **`myoHandPoseRandom-v0` (`39` coupled hand muscles, `1.23M` steps):** **SAC** reaches **`-165.99 ± 9.16`** (`67.15s`, already `-229.26` in **`17.02s`** — `2.3x` faster than PPO's `39.55s` final `-288.73 ± 6.71`).
- **`myoLegRoughTerrainWalk-v0` (`80` leg+torso muscles, `2.46M` steps):** From scratch (no reference motion or pretraining), **SAC** reaches **`66.7 ± 47.1%` final / `66.7 ± 47.1%` any-step solved** (`8,479.40 ± 5,284.26` in `214.35s`, reaching `476.38` at `53.11s`) while **PPO** peaks at `204.11 ± 13.22` (`28.66s`) before degrading to `48.67 ± 14.92` (`0.0%` solved at `111.43s`).
- **`myoChallengeTableTennisP0-v0` (`275` muscles) & `myoChallengeChaseTagFBP2-v0` (`354` muscles, `2.46M` steps):** On TableTennis, SAC has a higher mean return with overlapping 3-seed variance (`197.69 ± 70.00` in `264.79s`, reaching `174.33 ± 62.84` at `63.76s` vs PPO `157.04 ± 18.59` in `144.65s`); on sparse adversarial ChaseTag without curriculum, PPO ends slightly higher (`-83.75 ± 3.73` in `152.86s` vs SAC `-87.55 ± 1.49` in `289.36s`, with SAC peaking at `-69.38 ± 15.04` at `1.84M` steps).

**Hardware & Software:** 1× NVIDIA GeForce RTX 5090 (32 GB VRAM, uncontended exclusive GPU runs), AMD Ryzen 9 9950X (16 physical cores / 32 threads; CPU runs pinned per 8-core CCD via `taskset -c 0-7` with `OMP_NUM_THREADS=8`), Linux x86\_64, Python `3.13.12`, PyTorch `2.13.0+cu129`, MuJoCo `4.0.1` (`mujoco<4` is currently pinned in root `pyproject.toml`; `10/10` package tests also verified under `mujoco 3.11.0`), `mjlab 1.6.0`, `myo_sim 0.2.5`. Every checkpoint was evaluated deterministically on fresh seeded CPU episodes (`seed + 10000 + ep`), reporting both `final_step` and `any_step` solved rates (`#953`). `Peak Torch VRAM (MB)` reports `torch.cuda.max_memory_allocated()`. `Train Wall (s)` measures pure training-loop time excluding environment/motion setup, one-time `torch.compile` warmup, and CPU evaluation.

### 1. Realistic Multi-DoF GPU `mjlab` Results (`512` Envs, `--compile`, 3 Seeds `mean ± std`)

| Task (`env_id`) | Muscles / Budget | Method | Return (`mean ± std`) | Final Solved % | Any-Step Solved % | Train Wall (s) | Throughput (steps/s) | Peak Torch VRAM (MB) | GPU Hours / Seed |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `myoHandReachRandom-v0` | `39M` / `1,228,800` | PPO (`rsl_rl`) | `196.19 ± 120.77` | `0.0 ± 0.0%` | `1.7 ± 2.4%` | `47.50 ± 0.14` | `25,869.4 ± 75.1` | `138` | `0.0132` |
| `myoHandReachRandom-v0` | `39M` / `1,228,800` | **SAC** | **`575.23 ± 73.73`** | **`45.0 ± 21.6%`** | **`76.7 ± 6.2%`** | `86.00 ± 13.21` | `14,601.9 ± 2,036.9` | `2,435` | `0.0239` |
| `myoArmReachRandom-v0` | `50M` / `1,228,800` | PPO (`rsl_rl`) | `-68.46 ± 9.66` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `61.23 ± 0.52` | `20,068.8 ± 169.6` | `205` | `0.0170` |
| `myoArmReachRandom-v0` | `50M` / `1,228,800` | **SAC** | **`464.45 ± 92.73`** | **`35.0 ± 16.3%`** | **`65.0 ± 4.1%`** | `99.49 ± 12.68` | `12,538.5 ± 1,473.2` | `2,140` | `0.0276` |
| `myoHandPoseRandom-v0` | `39M` / `1,228,800` | PPO (`rsl_rl`) | `-288.73 ± 6.71` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `39.55 ± 0.44` | `31,077.1 ± 352.4` | `111` | `0.0110` |
| `myoHandPoseRandom-v0` | `39M` / `1,228,800` | **SAC** | **`-165.99 ± 9.16`** | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `67.15 ± 0.95` | `18,304.0 ± 257.3` | `2,322` | `0.0187` |
| `myoLegRoughTerrainWalk-v0` | `80M` / `2,457,600` | PPO (`rsl_rl`) | `48.67 ± 14.92` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `111.43 ± 0.71` | `22,055.1 ± 140.4` | `242` | `0.0310` |
| `myoLegRoughTerrainWalk-v0` | `80M` / `2,457,600` | **SAC** | **`8,479.40 ± 5,284.26`** | **`66.7 ± 47.1%`** | **`66.7 ± 47.1%`** | `214.35 ± 6.44` | `11,475.7 ± 345.8` | `7,386` | `0.0595` |
| `myoChallengeTableTennisP0-v0` | `275M` / `2,457,600` | PPO (`rsl_rl`) | `157.04 ± 18.59` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `144.65 ± 0.29` | `16,989.5 ± 34.5` | `348` | `0.0402` |
| `myoChallengeTableTennisP0-v0` | `275M` / `2,457,600` | **SAC** | **`197.69 ± 70.00`** | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `264.79 ± 0.52` | `9,281.3 ± 18.4` | `9,207` | `0.0736` |
| `myoChallengeChaseTagFBP2-v0` | `354M` / `2,457,600` | PPO (`rsl_rl`) | **`-83.75 ± 3.73`** | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `152.86 ± 0.40` | `16,078.0 ± 42.5` | `476` | `0.0425` |
| `myoChallengeChaseTagFBP2-v0` | `354M` / `2,457,600` | **SAC** | `-87.55 ± 1.49` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `289.36 ± 1.48` | `8,493.5 ± 43.4` | `11,760` | `0.0804` |

#### Realistic GPU `mjlab` Learning Curves (vs Steps and Pure Training Wall-Clock Time, 3-seed `mean ± std`)

| Task | `env_steps` | PPO Wall (s) | PPO Return (`Final` / `Any %`) | SAC Wall (s) | SAC Return (`Final` / `Any %`) |
| :--- | ---: | ---: | :--- | ---: | :--- |
| `myoHandReachRandom-v0` | `307,200` | `11.85` | `-8.50 ± 3.95` (`0.0%` / `0.0%`) | **`20.49`** | **`409.42 ± 22.21` (`6.7%` / `11.7%`)** |
| `myoHandReachRandom-v0` | `614,400` | `23.98` | `12.34 ± 19.38` (`0.0%` / `0.0%`) | `43.38` | `410.41 ± 29.84` (`8.3%` / `18.3%`) |
| `myoHandReachRandom-v0` | `921,600` | `35.73` | `93.59 ± 30.81` (`0.0%` / `0.0%`) | `66.32` | `490.55 ± 70.77` (`30.0%` / `56.7%`) |
| `myoHandReachRandom-v0` | `1,228,800` | `47.50` | `196.19 ± 120.77` (`0.0%` / `1.7%`) | `86.00` | **`575.23 ± 73.73` (`45.0%` / `76.7%`)** |
| `myoArmReachRandom-v0` | `307,200` | `15.62` | `-77.96 ± 3.49` (`0.0%` / `0.0%`) | **`25.31`** | **`-26.97 ± 3.99` (`0.0%` / `0.0%`)** |
| `myoArmReachRandom-v0` | `614,400` | `30.95` | `-86.81 ± 15.14` (`0.0%` / `0.0%`) | `52.11` | `-4.26 ± 14.78` (`0.0%` / `5.0%`) |
| `myoArmReachRandom-v0` | `921,600` | `46.15` | `-86.00 ± 13.96` (`0.0%` / `0.0%`) | `77.03` | `303.52 ± 135.62` (`28.3%` / `46.7%`) |
| `myoArmReachRandom-v0` | `1,228,800` | `61.23` | `-68.46 ± 9.66` (`0.0%` / `0.0%`) | `99.49` | **`464.45 ± 92.73` (`35.0%` / `65.0%`)** |
| `myoHandPoseRandom-v0` | `307,200` | `9.97` | `-298.98 ± 3.47` (`0.0%` / `0.0%`) | **`17.02`** | **`-229.26 ± 7.10` (`0.0%` / `0.0%`)** |
| `myoHandPoseRandom-v0` | `614,400` | `20.10` | `-295.60 ± 4.78` (`0.0%` / `0.0%`) | `33.70` | `-206.68 ± 6.22` (`0.0%` / `0.0%`) |
| `myoHandPoseRandom-v0` | `921,600` | `29.83` | `-294.61 ± 5.48` (`0.0%` / `0.0%`) | `50.40` | `-181.61 ± 2.25` (`0.0%` / `0.0%`) |
| `myoHandPoseRandom-v0` | `1,228,800` | `39.55` | `-288.73 ± 6.71` (`0.0%` / `0.0%`) | `67.15` | **`-165.99 ± 9.16` (`0.0%` / `0.0%`)** |
| `myoLegRoughTerrainWalk-v0` | `614,400` | `28.66` | `204.11 ± 13.22` (`0.0%` / `0.0%`) | **`53.11`** | **`476.38 ± 109.70` (`0.0%` / `0.0%`)** |
| `myoLegRoughTerrainWalk-v0` | `1,228,800` | `56.36` | `166.87 ± 4.82` (`0.0%` / `0.0%`) | `107.19` | `1,135.41 ± 316.66` (`0.0%` / `22.2%`) |
| `myoLegRoughTerrainWalk-v0` | `1,843,200` | `83.86` | `108.78 ± 12.12` (`0.0%` / `0.0%`) | `161.43` | `6,616.78 ± 4,048.70` (`27.8%` / `63.9%`) |
| `myoLegRoughTerrainWalk-v0` | `2,457,600` | `111.43` | `48.67 ± 14.92` (`0.0%` / `0.0%`) | `214.35` | **`8,479.40 ± 5,284.26` (`66.7%` / `66.7%`)** |
| `myoChallengeTableTennisP0-v0` | `614,400` | `35.27` | `108.13 ± 4.26` (`0.0%` / `0.0%`) | **`63.76`** | **`174.33 ± 62.84` (`0.0%` / `0.0%`)** |
| `myoChallengeTableTennisP0-v0` | `1,228,800` | `70.87` | `135.73 ± 0.92` (`0.0%` / `0.0%`) | `130.65` | `144.42 ± 10.00` (`0.0%` / `0.0%`) |
| `myoChallengeTableTennisP0-v0` | `1,843,200` | `107.33` | `163.66 ± 8.58` (`0.0%` / `0.0%`) | `197.68` | `157.21 ± 29.16` (`0.0%` / `0.0%`) |
| `myoChallengeTableTennisP0-v0` | `2,457,600` | `144.65` | `157.04 ± 18.59` (`0.0%` / `0.0%`) | `264.79` | **`197.69 ± 70.00` (`0.0%` / `0.0%`)** |
| `myoChallengeChaseTagFBP2-v0` | `614,400` | `38.43` | `-80.86 ± 9.32` (`0.0%` / `0.0%`) | `72.24` | `-71.98 ± 3.56` (`0.0%` / `0.0%`) |
| `myoChallengeChaseTagFBP2-v0` | `1,228,800` | `76.40` | `-80.55 ± 9.77` (`0.0%` / `0.0%`) | `144.44` | `-73.69 ± 2.77` (`0.0%` / `0.0%`) |
| `myoChallengeChaseTagFBP2-v0` | `1,843,200` | `114.74` | `-84.57 ± 2.89` (`0.0%` / `0.0%`) | `217.01` | **`-69.38 ± 15.04` (`0.0%` / `0.0%`)** |
| `myoChallengeChaseTagFBP2-v0` | `2,457,600` | `152.86` | **`-83.75 ± 3.73` (`0.0%` / `0.0%`)** | `289.36` | `-87.55 ± 1.49` (`0.0%` / `0.0%`) |

### 2. Canonical 4-Task Reference Suite (CPU & GPU `mjlab`, 3 Seeds `mean ± std`)

#### Canonical CPU Results (`num_updates = 2, batch_size = 256`)

| Task (`env_id`) | Envs / Budget (`env_steps`) | Method | Return (`mean ± std`) | Final Solved % | Any-Step Solved % | Train Wall (s) | Throughput (steps/s) | Peak RSS (MB) | CPU Core-h / Seed (8c) |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `myoElbowPose1D6MRandom-v0` | `1` / `16,384` | PPO (`sb3`) | `622.74 ± 95.62` | `73.3 ± 27.2%` | `98.3 ± 2.4%` | `5.83 ± 0.04` | `2,812.2 ± 20.4` | `1,240` | `0.013` |
| `myoElbowPose1D6MRandom-v0` | `4` / `16,384` | **SAC** | **`768.17 ± 0.70`** | **`100.0 ± 0.0%`** | **`100.0 ± 0.0%`** | `24.96 ± 0.07` | `656.5 ± 1.9` | `1,559` | `0.055` |
| `myoChallengeRelocateP1-v0` | `1` / `8,192` | PPO (`sb3`) | `-3,397.10 ± 49.85` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `6.91 ± 0.02` | `1,184.9 ± 2.6` | `1,261` | `0.015` |
| `myoChallengeRelocateP1-v0` | `4` / `8,192` | **SAC** | **`-375.53 ± 72.39`** | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `49.60 ± 0.42` | `165.2 ± 1.4` | `1,601` | `0.110` |
| `myoFullBodyDirectional-v0` | `1` / `4,096` | PPO (`sb3`) | **`15.24 ± 0.15`** | `0.0 ± 0.0%` | `100.0 ± 0.0%` | `6.62 ± 0.07` | `619.3 ± 7.0` | `1,469` | `0.015` |
| `myoFullBodyDirectional-v0` | `4` / `4,096` | **SAC** | `11.83 ± 6.00` *(`17.11 ± 2.18` @ `2,048`)* | `0.0 ± 0.0%` | `100.0 ± 0.0%` | `40.87 ± 0.23` | `100.2 ± 0.6` | `2,142` | `0.091` |
| `myoMimic-v0` *(CPU)* | `1` / `4,096` | PPO (`sb3`) | `2.29 ± 0.11` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `11.57 ± 0.05` | `353.9 ± 1.4` | `3,029` | `0.026` |
| `myoMimic-v0` *(CPU)* | `4` / `4,096` | **SAC** | **`3.90 ± 0.53`** | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `66.44 ± 0.38` | `61.7 ± 0.4` | `3,349` | `0.148` |

*`myoMimic-v0` CPU clip-tracking metrics (`clips=range(10)`):* **SAC** `norm_return = 0.060 ± 0.000`, `tracked_to_end = 0.0%`, `mpjpe_mm = 130.6 ± 0.6` vs **PPO** `norm_return = 0.036 ± 0.002`, `tracked_to_end = 0.0%`, `mpjpe_mm = 89.4 ± 8.7`.

#### Canonical GPU `mjlab` Results (`num_updates = 2, batch_size = 2048, --compile`)

| Task (`env_id`) | Envs / Budget | Method | Return (`mean ± std`) | Final Solved % | Any-Step Solved % | Train Wall (s) | Throughput (steps/s) | Peak Torch VRAM (MB) | GPU Hours / Seed |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `myoElbowPose1D6MRandom-v0` | `512` / `245,760` | PPO (`rsl_rl`) | `769.98 ± 1.95` | **`100.0 ± 0.0%`** | `100.0 ± 0.0%` | `5.40 ± 0.04` | `45,502.2 ± 318.0` | `91` | `0.0015` |
| `myoElbowPose1D6MRandom-v0` | `512` / `245,760` | **SAC** | **`774.05 ± 0.55`** | **`100.0 ± 0.0%`** | `100.0 ± 0.0%` | **`5.26 ± 0.96`** | **`48,177.1 ± 7,803.2`** | `290` | **`0.0015`** |
| `myoMimic-v0` | `256` / `49,152` | PPO (`rsl_rl`) | `2.34 ± 0.23` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | **`9.99 ± 0.05`** | **`4,920.6 ± 23.4`** | `1,185` | **`0.0028`** |
| `myoMimic-v0` | `256` / `49,152` | **SAC** | **`3.99 ± 0.62`** | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `11.56 ± 1.12` | `4,288.4 ± 389.7` | `4,060` | `0.0032` |

*`myoMimic-v0` GPU clip-tracking metrics (`clips=range(10)`):* **SAC** `norm_return = 0.060 ± 0.001`, `tracked_to_end = 0.0%`, `mpjpe_mm = 130.5 ± 2.3` vs **PPO** `norm_return = 0.037 ± 0.005`, `tracked_to_end = 0.0%`, `mpjpe_mm = 98.9 ± 25.8`.

#### Canonical CPU & GPU Learning Curves (3-seed `mean ± std`)

| Backend / Task | `env_steps` | PPO Wall (s) | PPO Return (`Final Solved %`) | SAC Wall (s) | SAC Return (`Final Solved %`) |
| :--- | ---: | ---: | :--- | ---: | :--- |
| CPU `myoElbowPose1D6MRandom-v0` | `4,096` | `1.80` | `85.80 ± 38.73` (`5.0%`) | `6.11` | **`752.75 ± 8.55` (`100.0%`)** |
| CPU `myoElbowPose1D6MRandom-v0` | `8,192` | `3.13` | `298.62 ± 138.59` (`20.0%`) | `12.38` | `763.03 ± 3.59` (`100.0%`) |
| CPU `myoElbowPose1D6MRandom-v0` | `12,288` | `4.48` | `504.70 ± 170.84` (`58.3%`) | `18.68` | `765.14 ± 5.37` (`100.0%`) |
| CPU `myoElbowPose1D6MRandom-v0` | `16,384` | `5.83` | `622.74 ± 95.62` (`73.3%`) | `24.96` | **`768.17 ± 0.70` (`100.0%`)** |
| CPU `myoChallengeRelocateP1-v0` | `2,048` | `2.07` | `-3,501.18 ± 74.67` (`0.0%`) | `11.64` | `-3,029.06 ± 1,227.39` (`0.0%`) |
| CPU `myoChallengeRelocateP1-v0` | `4,096` | `3.68` | `-3,378.26 ± 176.69` (`0.0%`) | `23.99` | `-1,922.65 ± 1,158.48` (`0.0%`) |
| CPU `myoChallengeRelocateP1-v0` | `6,144` | `5.29` | `-3,388.97 ± 180.17` (`0.0%`) | `36.69` | `-505.05 ± 235.05` (`0.0%`) |
| CPU `myoChallengeRelocateP1-v0` | `8,192` | `6.91` | `-3,397.10 ± 49.85` (`0.0%`) | `49.60` | **`-375.53 ± 72.39` (`0.0%`)** |
| CPU `myoFullBodyDirectional-v0` | `2,048` | `3.54` | `15.02 ± 0.11` (`0.0%`) | `19.31` | **`17.11 ± 2.18` (`0.0%`)** |
| CPU `myoFullBodyDirectional-v0` | `4,096` | `6.62` | **`15.24 ± 0.15` (`0.0%`)** | `40.87` | `11.83 ± 6.00` (`0.0%`) |
| CPU `myoMimic-v0` | `2,048` | `6.00` | `2.32 ± 0.10` (`0.0%`) | `33.03` | `3.84 ± 0.51` (`0.0%`) |
| CPU `myoMimic-v0` | `4,096` | `11.57` | `2.29 ± 0.11` (`0.0%`) | `66.44` | **`3.90 ± 0.53` (`0.0%`)** |
| GPU `myoElbowPose1D6MRandom-v0` | `61,440` | `1.72` | `525.40 ± 41.05` (`43.3%`) | `1.80` | **`764.52 ± 2.40` (`100.0%`)** |
| GPU `myoElbowPose1D6MRandom-v0` | `122,880` | `2.94` | `757.82 ± 3.49` (`100.0%`) | `3.07` | `771.48 ± 0.61` (`100.0%`) |
| GPU `myoElbowPose1D6MRandom-v0` | `184,320` | `4.16` | `766.72 ± 1.80` (`100.0%`) | `4.17` | `773.30 ± 0.79` (`100.0%`) |
| GPU `myoElbowPose1D6MRandom-v0` | `245,760` | `5.40` | `769.98 ± 1.95` (`100.0%`) | `5.26` | **`774.05 ± 0.55` (`100.0%`)** |
| GPU `myoMimic-v0` | `12,288` | `2.61` | `2.32 ± 0.10` (`0.0%`) | `3.61` | `3.96 ± 0.62` (`0.0%`) |
| GPU `myoMimic-v0` | `24,576` | `5.08` | `2.39 ± 0.16` (`0.0%`) | `6.28` | `3.82 ± 0.40` (`0.0%`) |
| GPU `myoMimic-v0` | `36,864` | `7.53` | `2.31 ± 0.20` (`0.0%`) | `8.92` | `3.95 ± 0.57` (`0.0%`) |
| GPU `myoMimic-v0` | `49,152` | `9.99` | `2.34 ± 0.23` (`0.0%`) | `11.56` | **`3.99 ± 0.62` (`0.0%`)** |

### Aggregate Compute Budgets & Training Times (All Reported Stock Runs, 3 Seeds Each)

- **CPU (`12` runs / method across `4` canonical task rows, `98,304` total env steps / method, pinned to 8 Ryzen 9 9950X physical cores):** **SAC** `9.09 min` (`545.6s`) pure training wall time (`1.21` CPU core-hours total) vs **PPO (`sb3`, `1` env)** `1.55 min` (`92.8s`, `0.21` CPU core-hours total).
- **GPU `mjlab` (`24` runs / method across `8` task rows — `6` realistic multi-million-step tasks + `2` canonical short-budget tasks — `34,062,336` total env steps / method on 1× RTX 5090):** **SAC** `51.90 min` (`3,113.9s`) pure training wall time (`0.865` GPU-hours total; `51.06 min` / `0.851` GPU-hours for the 6 realistic tasks and `0.84 min` / `0.014` GPU-hours for the 2 canonical tasks) vs **PPO (`rsl_rl`)** `28.63 min` (`1,717.8s`, `0.477` GPU-hours total).

### Reproducing All Benchmark Rows

```bash
for seed in 1 2 3; do
  for method in ppo sac; do
    cpu_envs=$([ "$method" = "ppo" ] && echo 1 || echo 4)

    # 1. Realistic multi-million-step GPU mjlab tasks (512 envs, batch_size=4096, num_updates=8)
    python training/sac/scripts/benchmark_ppo.py --method "$method" --backend mjlab --env-id myoHandReachRandom-v0 --num-envs 512 --env-steps 1228800 --eval-every-steps 307200 --batch-size 4096 --buffer-size 4096 --num-updates 8 --compile --eval-episodes 20 --seed "$seed"
    python training/sac/scripts/benchmark_ppo.py --method "$method" --backend mjlab --env-id myoArmReachRandom-v0 --num-envs 512 --env-steps 1228800 --eval-every-steps 307200 --batch-size 4096 --buffer-size 4096 --num-updates 8 --compile --eval-episodes 20 --seed "$seed"
    python training/sac/scripts/benchmark_ppo.py --method "$method" --backend mjlab --env-id myoHandPoseRandom-v0 --num-envs 512 --env-steps 1228800 --eval-every-steps 307200 --batch-size 4096 --buffer-size 4096 --num-updates 8 --compile --eval-episodes 20 --seed "$seed"
    python training/sac/scripts/benchmark_ppo.py --method "$method" --backend mjlab --env-id myoLegRoughTerrainWalk-v0 --num-envs 512 --env-steps 2457600 --eval-every-steps 614400 --batch-size 4096 --buffer-size 4096 --num-updates 8 --compile --eval-episodes 12 --seed "$seed"
    python training/sac/scripts/benchmark_ppo.py --method "$method" --backend mjlab --env-id myoChallengeTableTennisP0-v0 --num-envs 512 --env-steps 2457600 --eval-every-steps 614400 --batch-size 4096 --buffer-size 4096 --num-updates 8 --compile --eval-episodes 20 --seed "$seed"
    python training/sac/scripts/benchmark_ppo.py --method "$method" --backend mjlab --env-id myoChallengeChaseTagFBP2-v0 --num-envs 512 --env-steps 2457600 --eval-every-steps 614400 --batch-size 4096 --buffer-size 4096 --num-updates 8 --compile --eval-episodes 16 --seed "$seed"

    # 2. Canonical CPU tasks (pinned to 8 physical cores with OMP_NUM_THREADS=8)
    OMP_NUM_THREADS=8 taskset -c 0-7 python training/sac/scripts/benchmark_ppo.py --method "$method" --backend cpu --env-id myoElbowPose1D6MRandom-v0 --num-envs "$cpu_envs" --env-steps 16384 --eval-every-steps 4096 --batch-size 256 --buffer-size 4096 --num-updates 2 --eval-episodes 20 --seed "$seed"
    OMP_NUM_THREADS=8 taskset -c 0-7 python training/sac/scripts/benchmark_ppo.py --method "$method" --backend cpu --env-id myoChallengeRelocateP1-v0 --num-envs "$cpu_envs" --env-steps 8192 --eval-every-steps 2048 --batch-size 256 --buffer-size 2048 --num-updates 2 --eval-episodes 16 --seed "$seed"
    OMP_NUM_THREADS=8 taskset -c 0-7 python training/sac/scripts/benchmark_ppo.py --method "$method" --backend cpu --env-id myoFullBodyDirectional-v0 --num-envs "$cpu_envs" --env-steps 4096 --eval-every-steps 2048 --batch-size 256 --buffer-size 2048 --num-updates 2 --eval-episodes 12 --seed "$seed"
    OMP_NUM_THREADS=8 taskset -c 0-7 python training/sac/scripts/benchmark_ppo.py --method "$method" --backend cpu --env-id myoMimic-v0 --num-envs "$cpu_envs" --env-steps 4096 --eval-every-steps 2048 --batch-size 256 --buffer-size 2048 --num-updates 2 --eval-episodes 10 --eval-mimic-clips 10 --seed "$seed"

    # 3. Canonical GPU mjlab tasks
    python training/sac/scripts/benchmark_ppo.py --method "$method" --backend mjlab --env-id myoElbowPose1D6MRandom-v0 --num-envs 512 --env-steps 245760 --eval-every-steps 61440 --batch-size 2048 --buffer-size 2048 --num-updates 2 --compile --eval-episodes 20 --seed "$seed"
    python training/sac/scripts/benchmark_ppo.py --method "$method" --backend mjlab --env-id myoMimic-v0 --num-envs 256 --env-steps 49152 --eval-every-steps 12288 --batch-size 2048 --buffer-size 1024 --num-updates 2 --compile --eval-episodes 10 --eval-mimic-clips 10 --seed "$seed"
  done
done
```

> **Merge gates & artifact status (`training-guidelines.md`):**
> 1. `myoChallengeRelocateP1-v0` and `myoFullBodyDirectional-v0` have no `mjlab` twin registered on `dev`, so GPU results cover the canonical tasks with registered `mjlab` twins plus 6 multi-DoF `mjlab` tasks (`39–354` muscles), while CPU training and evaluation cover all four canonical tasks.
> 2. Per [`AGENTS.md`](../../AGENTS.md) (*Model weights*), no `.pt` or `.onnx` weight files are committed to git. Checkpoints and evaluation logs require pinning to a `MyoHub` Hugging Face repository revision before final merge out of Draft.

## Tests

```bash
pytest training/sac/tests -v
```
