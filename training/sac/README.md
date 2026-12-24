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

## Long runs

| Flag | Effect |
| :--- | :--- |
| `--max-grad-norm 5.0` | clips the critic and actor gradient norms (off by default) |
| `--max-wall-minutes 30` | stops training after this wall time, then evaluates and exports; `summary.json` records the steps done and `stopped_by_wall` |
| `--checkpoint-every 1000` | writes `training_state.pt` every 1000 vector steps (always at the end) |
| `--resume RUN_DIR` | continues from that file; `--max-global-steps` is the total budget |

`training_state.pt` holds networks, optimizers, normalizers and random states, but not the
replay buffer: a resumed run starts new episodes and refills the buffer for
`--learning-starts` steps before updating, so it is not bit-identical to an uninterrupted one.

## Benchmark against PPO

Per [`docs/source/developer/training-guidelines.md`](../../docs/source/developer/training-guidelines.md) (`#961`) and [`MyoHub/myosuite#953`](https://github.com/MyoHub/myosuite/issues/953), `myosuite-sac` was benchmarked side by side against PPO (Stable-Baselines3 `PPO("MlpPolicy")` on CPU via `scripts/train_sb3.py::_make_vec_env`; RSL-RL `myo_ppo_runner_cfg` on `mjlab` GPU via `scripts/train_mjlab.py::run_train`) on:

1. **Six multi-DoF GPU `mjlab` tasks** (`512` parallel envs, `1.23M` to `2.46M` steps, `39` to `354` muscles), where the simulation dominates the wall time and replay reuse matters;
2. **the four canonical tasks** of `training-guidelines.md` (CPU, plus the registered `mjlab` twins);
3. **the same four tasks at the longer budgets of the TD3 benchmark** (`training/td3`), for a comparison across trainers.

All runs use the environments' observations, actions and rewards unchanged, 3 matched seeds (`1, 2, 3`) and the same environment-step budget per task. Every checkpoint is evaluated deterministically on fresh seeded CPU episodes (`seed + 10000 + ep`) through `myosuite_training.evaluation`, which draws `myoMimic-v0` starts uniformly; final-step and any-step solved rates are both reported (`#953`).

**Summary** (rerun of 2026-12-06):
- **Reaching and posing (`39` to `50` muscles):** SAC ends far above PPO. `myoHandReachRandom-v0`: `570.20 ± 24.25` (`45.0%` final / `85.0%` any-step solved) vs `168.15 ± 74.80` (`0.0%` / `1.7%`). `myoArmReachRandom-v0`: `575.86 ± 78.42` (`53.3%` / `65.0%`) vs `-61.10 ± 4.28` (`0.0%`). `myoHandPoseRandom-v0`: `-171.61 ± 6.15` vs `-286.89 ± 0.80` (neither solves). On all three, SAC's first checkpoint (`307,200` steps, `17` to `23` s) is already above PPO's final return.
- **Rough-terrain walking (`80` muscles, from scratch):** SAC reaches `4,568.32 ± 1,843.19` with `52.8%` any-step but `0.0%` final success; PPO peaks at `222.39` (`614,400` steps) and ends at `50.26 ± 14.99`.
- **TableTennis and ChaseTag (`275` / `354` muscles):** no clear difference at this budget. TableTennis: PPO `158.18 ± 43.99`, SAC `146.85 ± 5.61` (SAC is higher at the earlier checkpoints). ChaseTag: `-83.25 ± 3.48` vs `-81.84 ± 8.25`.
- **Canonical tasks:** both solve `myoElbowPose1D6MRandom-v0` (SAC with the higher return); on `myoChallengeRelocateP1-v0` SAC's return is ten times better (`-325` vs `-3,429`), neither solves. PPO is better on `myoFullBodyDirectional-v0` (`15.28 ± 0.17` vs `8.82 ± 14.10`; `20.11` vs `-22.95` at the TD3 budget). On `myoMimic-v0` SAC has the higher return and normalized clip return but the larger position error at the short budgets (CPU `127` vs `98` mm, GPU `127` vs `81` mm); at the TD3 budgets the errors are equal within the seed spread (`167` vs `166` mm, `182` vs `175` mm). Neither tracks a clip to its end.
- **Cost:** per environment step, SAC takes `1.4x` to `1.9x` PPO's wall time on the six multi-DoF GPU tasks, `0.9x` to `1.1x` on the canonical GPU tasks, and `7x` to `15x` on the CPU (4 SAC envs against PPO's 1).
- **Against the first run** (MuJoCo 4.0.1, pinned CPU cores): the CPU Elbow learning curves of both methods reproduce to the digit, and most GPU rows agree within the seed spread. Three differ: ArmReach (SAC `575.86` now, `464.45` then), rough-terrain walking (SAC `4,568` with `0%` final success now, `8,479` with `66.7%` then) and TableTennis (SAC `146.85` now, `197.69` then, so no longer ahead of PPO).

**Hardware and software:** 1× NVIDIA GeForce RTX 5090 (32 GB), AMD Ryzen 9 9950X (16 cores / 32 threads), Linux x86\_64, Python `3.13.12`, PyTorch `2.13.0+cu129`, MuJoCo `3.11.0`, mujoco-warp `3.11.0`, `mjlab 1.6.0`, `myo_sim 0.2.5`, Stable-Baselines3 `2.7.1`; code at `b2acb023`; later commits add `--overlap` (now on by default on CUDA; these tables were measured without it) and leave the benchmarked settings unchanged. GPU runs one at a time. CPU runs four at a time with `OMP_NUM_THREADS=4` each, on a host shared with other jobs, so their wall times and throughput are only indicative. `Peak torch VRAM (MB)` is `torch.cuda.max_memory_allocated()`. `Train wall (s)` is the training loop alone, without environment and motion setup, the one-time `torch.compile` warmup and the CPU evaluation. Returns are `mean ± std` over the 3 seeds; bold marks the higher mean return.

### 1. Multi-DoF GPU `mjlab` tasks (`512` envs, `batch_size = 4096`, `num_updates = 8`, `--compile`)

| Task (`env_id`) | Muscles / budget | Method | Return | Final solved | Any-step solved | Train wall (s) | Steps/s | Peak torch VRAM (MB) | GPU hours / seed |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `myoHandReachRandom-v0` | `39` / `1,228,800` | PPO (`rsl_rl`) | `168.15 ± 74.80` | `0.0 ± 0.0%` | `1.7 ± 2.4%` | `48.64 ± 1.02` | `25,276.7 ± 531.8` | `138` | `0.0135` |
| `myoHandReachRandom-v0` | `39` / `1,228,800` | SAC | **`570.20 ± 24.25`** | `45.0 ± 8.2%` | `85.0 ± 10.8%` | `77.30 ± 1.67` | `15,904.2 ± 348.3` | `2,386` | `0.0215` |
| `myoArmReachRandom-v0` | `50` / `1,228,800` | PPO (`rsl_rl`) | `-61.10 ± 4.28` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `63.15 ± 0.61` | `19,460.9 ± 189.4` | `205` | `0.0175` |
| `myoArmReachRandom-v0` | `50` / `1,228,800` | SAC | **`575.86 ± 78.42`** | `53.3 ± 12.5%` | `65.0 ± 7.1%` | `90.45 ± 1.23` | `13,588.4 ± 183.3` | `2,139` | `0.0251` |
| `myoHandPoseRandom-v0` | `39` / `1,228,800` | PPO (`rsl_rl`) | `-286.89 ± 0.80` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `40.12 ± 0.51` | `30,630.0 ± 383.6` | `111` | `0.0111` |
| `myoHandPoseRandom-v0` | `39` / `1,228,800` | SAC | **`-171.61 ± 6.15`** | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `67.11 ± 0.43` | `18,312.1 ± 115.9` | `2,265` | `0.0186` |
| `myoLegRoughTerrainWalk-v0` | `80` / `2,457,600` | PPO (`rsl_rl`) | `50.26 ± 14.99` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `110.70 ± 0.21` | `22,200.5 ± 41.2` | `242` | `0.0308` |
| `myoLegRoughTerrainWalk-v0` | `80` / `2,457,600` | SAC | **`4,568.32 ± 1,843.19`** | `0.0 ± 0.0%` | `52.8 ± 10.4%` | `201.91 ± 0.45` | `12,171.6 ± 27.1` | `7,355` | `0.0561` |
| `myoChallengeTableTennisP0-v0` | `275` / `2,457,600` | PPO (`rsl_rl`) | **`158.18 ± 43.99`** | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `135.30 ± 0.47` | `18,165.0 ± 62.6` | `348` | `0.0376` |
| `myoChallengeTableTennisP0-v0` | `275` / `2,457,600` | SAC | `146.85 ± 5.61` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `242.04 ± 1.29` | `10,153.9 ± 54.2` | `9,205` | `0.0672` |
| `myoChallengeChaseTagFBP2-v0` | `354` / `2,457,600` | PPO (`rsl_rl`) | `-83.25 ± 3.48` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `148.35 ± 0.08` | `16,566.4 ± 9.5` | `476` | `0.0412` |
| `myoChallengeChaseTagFBP2-v0` | `354` / `2,457,600` | SAC | **`-81.84 ± 8.25`** | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `277.36 ± 1.27` | `8,861.0 ± 40.5` | `11,767` | `0.0770` |

#### Learning curves

| Task | `env_steps` | PPO wall (s) | PPO return (final / any-step solved) | SAC wall (s) | SAC return (final / any-step solved) |
| :--- | ---: | ---: | :--- | ---: | :--- |
| `myoHandReachRandom-v0` | `307,200` | `12.27` | `-11.11 ± 5.37` (`0.0%` / `0.0%`) | `20.21` | `411.21 ± 20.16` (`8.3%` / `15.0%`) |
| `myoHandReachRandom-v0` | `614,400` | `24.41` | `7.10 ± 15.54` (`0.0%` / `0.0%`) | `39.58` | `395.63 ± 5.66` (`1.7%` / `18.3%`) |
| `myoHandReachRandom-v0` | `921,600` | `36.60` | `34.91 ± 15.73` (`0.0%` / `0.0%`) | `58.51` | `501.16 ± 67.14` (`25.0%` / `56.7%`) |
| `myoHandReachRandom-v0` | `1,228,800` | `48.64` | `168.15 ± 74.80` (`0.0%` / `1.7%`) | `77.30` | `570.20 ± 24.25` (`45.0%` / `85.0%`) |
| `myoArmReachRandom-v0` | `307,200` | `15.81` | `-79.66 ± 4.08` (`0.0%` / `0.0%`) | `23.30` | `-28.29 ± 2.12` (`0.0%` / `0.0%`) |
| `myoArmReachRandom-v0` | `614,400` | `31.65` | `-82.57 ± 7.66` (`0.0%` / `0.0%`) | `45.69` | `14.53 ± 24.74` (`0.0%` / `10.0%`) |
| `myoArmReachRandom-v0` | `921,600` | `47.49` | `-85.28 ± 13.82` (`0.0%` / `0.0%`) | `68.05` | `240.53 ± 59.27` (`11.7%` / `41.7%`) |
| `myoArmReachRandom-v0` | `1,228,800` | `63.15` | `-61.10 ± 4.28` (`0.0%` / `0.0%`) | `90.45` | `575.86 ± 78.42` (`53.3%` / `65.0%`) |
| `myoHandPoseRandom-v0` | `307,200` | `10.22` | `-299.71 ± 3.23` (`0.0%` / `0.0%`) | `16.99` | `-229.75 ± 3.28` (`0.0%` / `0.0%`) |
| `myoHandPoseRandom-v0` | `614,400` | `20.31` | `-295.09 ± 3.39` (`0.0%` / `0.0%`) | `33.75` | `-201.09 ± 2.57` (`0.0%` / `0.0%`) |
| `myoHandPoseRandom-v0` | `921,600` | `30.25` | `-295.43 ± 3.67` (`0.0%` / `0.0%`) | `50.47` | `-183.93 ± 4.52` (`0.0%` / `0.0%`) |
| `myoHandPoseRandom-v0` | `1,228,800` | `40.12` | `-286.89 ± 0.80` (`0.0%` / `0.0%`) | `67.11` | `-171.61 ± 6.15` (`0.0%` / `0.0%`) |
| `myoLegRoughTerrainWalk-v0` | `614,400` | `28.58` | `222.39 ± 13.06` (`0.0%` / `0.0%`) | `49.94` | `512.60 ± 68.69` (`0.0%` / `0.0%`) |
| `myoLegRoughTerrainWalk-v0` | `1,228,800` | `56.07` | `186.11 ± 18.91` (`0.0%` / `0.0%`) | `100.84` | `1,145.01 ± 215.54` (`0.0%` / `11.1%`) |
| `myoLegRoughTerrainWalk-v0` | `1,843,200` | `83.37` | `95.60 ± 5.02` (`0.0%` / `0.0%`) | `150.73` | `1,925.25 ± 96.19` (`0.0%` / `38.9%`) |
| `myoLegRoughTerrainWalk-v0` | `2,457,600` | `110.70` | `50.26 ± 14.99` (`0.0%` / `0.0%`) | `201.91` | `4,568.32 ± 1,843.19` (`0.0%` / `52.8%`) |
| `myoChallengeTableTennisP0-v0` | `614,400` | `33.97` | `97.21 ± 4.32` (`0.0%` / `0.0%`) | `59.83` | `159.81 ± 16.63` (`0.0%` / `0.0%`) |
| `myoChallengeTableTennisP0-v0` | `1,228,800` | `67.72` | `101.99 ± 4.83` (`0.0%` / `0.0%`) | `120.72` | `187.75 ± 60.33` (`0.0%` / `0.0%`) |
| `myoChallengeTableTennisP0-v0` | `1,843,200` | `101.54` | `133.18 ± 14.26` (`0.0%` / `0.0%`) | `181.17` | `192.77 ± 62.89` (`0.0%` / `0.0%`) |
| `myoChallengeTableTennisP0-v0` | `2,457,600` | `135.30` | `158.18 ± 43.99` (`0.0%` / `0.0%`) | `242.04` | `146.85 ± 5.61` (`0.0%` / `0.0%`) |
| `myoChallengeChaseTagFBP2-v0` | `614,400` | `37.23` | `-82.33 ± 6.13` (`0.0%` / `0.0%`) | `69.28` | `-73.92 ± 7.81` (`0.0%` / `0.0%`) |
| `myoChallengeChaseTagFBP2-v0` | `1,228,800` | `74.11` | `-81.52 ± 8.61` (`0.0%` / `0.0%`) | `138.41` | `-76.27 ± 5.96` (`0.0%` / `0.0%`) |
| `myoChallengeChaseTagFBP2-v0` | `1,843,200` | `111.12` | `-77.97 ± 12.11` (`0.0%` / `0.0%`) | `207.92` | `-85.52 ± 3.01` (`0.0%` / `0.0%`) |
| `myoChallengeChaseTagFBP2-v0` | `2,457,600` | `148.35` | `-83.25 ± 3.48` (`0.0%` / `0.0%`) | `277.36` | `-81.84 ± 8.25` (`0.0%` / `0.0%`) |

### 2. Canonical four tasks

#### CPU (`num_updates = 2`, `batch_size = 256`)

| Task (`env_id`) | Envs / budget | Method | Return | Final solved | Any-step solved | Train wall (s) | Steps/s | Peak RSS (MB) | CPU core-hours / seed (4 threads) |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `myoElbowPose1D6MRandom-v0` | `1` / `16,384` | PPO (`sb3`) | `622.74 ± 95.62` | `73.3 ± 27.2%` | `98.3 ± 2.4%` | `6.32 ± 0.16` | `2,594.5 ± 65.7` | `1,266` | `0.007` |
| `myoElbowPose1D6MRandom-v0` | `4` / `16,384` | SAC | **`768.17 ± 0.70`** | `100.0 ± 0.0%` | `100.0 ± 0.0%` | `44.07 ± 9.42` | `387.3 ± 72.9` | `1,591` | `0.049` |
| `myoChallengeRelocateP1-v0` | `1` / `8,192` | PPO (`sb3`) | `-3,428.60 ± 105.88` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `7.22 ± 0.14` | `1,134.5 ± 22.3` | `1,281` | `0.008` |
| `myoChallengeRelocateP1-v0` | `4` / `8,192` | SAC | **`-325.07 ± 24.58`** | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `90.60 ± 9.89` | `91.4 ± 9.3` | `1,665` | `0.101` |
| `myoFullBodyDirectional-v0` | `1` / `4,096` | PPO (`sb3`) | **`15.28 ± 0.17`** | `0.0 ± 0.0%` | `100.0 ± 0.0%` | `7.44 ± 0.54` | `553.3 ± 38.0` | `1,483` | `0.008` |
| `myoFullBodyDirectional-v0` | `4` / `4,096` | SAC | `8.82 ± 14.10` | `0.0 ± 0.0%` | `100.0 ± 0.0%` | `72.97 ± 6.14` | `56.5 ± 4.5` | `2,145` | `0.081` |
| `myoMimic-v0` | `1` / `4,096` | PPO (`sb3`) | `2.32 ± 0.15` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `12.84 ± 1.91` | `325.5 ± 43.7` | `3,092` | `0.014` |
| `myoMimic-v0` | `4` / `4,096` | SAC | **`4.10 ± 0.22`** | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `105.11 ± 7.96` | `39.2 ± 2.8` | `3,395` | `0.117` |

*`myoMimic-v0` clip tracking (`clips=range(10)`, every clip from its start):* PPO (`sb3`) `norm_return = 0.037 ± 0.001`, `tracked_to_end = 0.0 ± 0.0%`, `mpjpe_mm = 98.1 ± 1.6`; SAC `norm_return = 0.061 ± 0.001`, `tracked_to_end = 0.0 ± 0.0%`, `mpjpe_mm = 127.2 ± 3.2`.

#### GPU `mjlab` (`num_updates = 2`, `batch_size = 2048`, `--compile`)

| Task (`env_id`) | Envs / budget | Method | Return | Final solved | Any-step solved | Train wall (s) | Steps/s | Peak torch VRAM (MB) | GPU hours / seed |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `myoElbowPose1D6MRandom-v0` | `512` / `245,760` | PPO (`rsl_rl`) | `768.99 ± 2.48` | `100.0 ± 0.0%` | `100.0 ± 0.0%` | `5.55 ± 0.14` | `44,305.6 ± 1,105.9` | `91` | `0.0015` |
| `myoElbowPose1D6MRandom-v0` | `512` / `245,760` | SAC | **`773.94 ± 0.67`** | `100.0 ± 0.0%` | `100.0 ± 0.0%` | `4.99 ± 0.02` | `49,226.5 ± 241.7` | `202` | `0.0014` |
| `myoMimic-v0` | `256` / `49,152` | PPO (`rsl_rl`) | `2.20 ± 0.27` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `9.87 ± 0.15` | `4,981.1 ± 77.7` | `941` | `0.0027` |
| `myoMimic-v0` | `256` / `49,152` | SAC | **`4.13 ± 0.18`** | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `10.67 ± 0.08` | `4,606.0 ± 36.5` | `4,062` | `0.0030` |

*`myoMimic-v0` clip tracking (`clips=range(10)`, every clip from its start):* PPO (`rsl_rl`) `norm_return = 0.033 ± 0.002`, `tracked_to_end = 0.0 ± 0.0%`, `mpjpe_mm = 80.9 ± 14.3`; SAC `norm_return = 0.061 ± 0.000`, `tracked_to_end = 0.0 ± 0.0%`, `mpjpe_mm = 126.8 ± 0.7`.

`myoChallengeRelocateP1-v0` and `myoFullBodyDirectional-v0` have no `mjlab` twin.

#### Learning curves

| Task | `env_steps` | PPO wall (s) | PPO return (final / any-step solved) | SAC wall (s) | SAC return (final / any-step solved) |
| :--- | ---: | ---: | :--- | ---: | :--- |
| CPU `myoElbowPose1D6MRandom-v0` | `4,096` | `1.61` | `85.80 ± 38.73` (`5.0%` / `50.0%`) | `10.23` | `752.75 ± 8.55` (`100.0%` / `100.0%`) |
| CPU `myoElbowPose1D6MRandom-v0` | `8,192` | `3.18` | `298.62 ± 138.59` (`20.0%` / `75.0%`) | `20.88` | `763.03 ± 3.59` (`100.0%` / `100.0%`) |
| CPU `myoElbowPose1D6MRandom-v0` | `12,288` | `4.75` | `504.70 ± 170.84` (`58.3%` / `91.7%`) | `32.05` | `765.14 ± 5.37` (`100.0%` / `100.0%`) |
| CPU `myoElbowPose1D6MRandom-v0` | `16,384` | `6.32` | `622.74 ± 95.62` (`73.3%` / `98.3%`) | `44.07` | `768.17 ± 0.70` (`100.0%` / `100.0%`) |
| CPU `myoChallengeRelocateP1-v0` | `2,048` | `1.84` | `-3,195.14 ± 96.94` (`0.0%` / `0.0%`) | `19.82` | `-3,231.72 ± 411.47` (`0.0%` / `0.0%`) |
| CPU `myoChallengeRelocateP1-v0` | `4,096` | `3.63` | `-3,543.21 ± 54.32` (`0.0%` / `0.0%`) | `41.66` | `-448.52 ± 49.29` (`0.0%` / `0.0%`) |
| CPU `myoChallengeRelocateP1-v0` | `6,144` | `5.44` | `-3,469.17 ± 24.06` (`0.0%` / `0.0%`) | `65.23` | `-337.44 ± 28.03` (`0.0%` / `0.0%`) |
| CPU `myoChallengeRelocateP1-v0` | `8,192` | `7.22` | `-3,428.60 ± 105.88` (`0.0%` / `0.0%`) | `90.60` | `-325.07 ± 24.58` (`0.0%` / `0.0%`) |
| CPU `myoFullBodyDirectional-v0` | `2,048` | `3.74` | `14.94 ± 0.13` (`0.0%` / `100.0%`) | `34.47` | `16.97 ± 1.15` (`0.0%` / `100.0%`) |
| CPU `myoFullBodyDirectional-v0` | `4,096` | `7.44` | `15.28 ± 0.17` (`0.0%` / `100.0%`) | `72.97` | `8.82 ± 14.10` (`0.0%` / `100.0%`) |
| CPU `myoMimic-v0` | `2,048` | `6.42` | `2.24 ± 0.11` (`0.0%` / `0.0%`) | `54.98` | `4.01 ± 0.13` (`0.0%` / `0.0%`) |
| CPU `myoMimic-v0` | `4,096` | `12.84` | `2.32 ± 0.15` (`0.0%` / `0.0%`) | `105.11` | `4.10 ± 0.22` (`0.0%` / `0.0%`) |
| GPU `myoElbowPose1D6MRandom-v0` | `61,440` | `1.51` | `440.66 ± 167.25` (`55.0%` / `85.0%`) | `1.45` | `764.60 ± 2.37` (`100.0%` / `100.0%`) |
| GPU `myoElbowPose1D6MRandom-v0` | `122,880` | `2.86` | `753.74 ± 6.58` (`100.0%` / `100.0%`) | `2.62` | `771.55 ± 0.54` (`100.0%` / `100.0%`) |
| GPU `myoElbowPose1D6MRandom-v0` | `184,320` | `4.19` | `765.84 ± 2.53` (`100.0%` / `100.0%`) | `3.81` | `773.46 ± 0.81` (`100.0%` / `100.0%`) |
| GPU `myoElbowPose1D6MRandom-v0` | `245,760` | `5.55` | `768.99 ± 2.48` (`100.0%` / `100.0%`) | `4.99` | `773.94 ± 0.67` (`100.0%` / `100.0%`) |
| GPU `myoMimic-v0` | `12,288` | `2.60` | `2.17 ± 0.22` (`0.0%` / `0.0%`) | `2.85` | `4.15 ± 0.31` (`0.0%` / `0.0%`) |
| GPU `myoMimic-v0` | `24,576` | `5.03` | `2.16 ± 0.24` (`0.0%` / `0.0%`) | `5.46` | `4.11 ± 0.20` (`0.0%` / `0.0%`) |
| GPU `myoMimic-v0` | `36,864` | `7.45` | `2.15 ± 0.24` (`0.0%` / `0.0%`) | `8.06` | `4.13 ± 0.26` (`0.0%` / `0.0%`) |
| GPU `myoMimic-v0` | `49,152` | `9.87` | `2.20 ± 0.27` (`0.0%` / `0.0%`) | `10.67` | `4.13 ± 0.18` (`0.0%` / `0.0%`) |

### 3. Canonical four tasks at the TD3 benchmark's budgets

The flags of section 2, with the budgets of `training/td3`'s benchmark (CPU: `196,608` steps for Elbow and Relocate, `98,304` for Directional and Mimic; GPU: `983,040` for Elbow on `512` envs, `1,966,080` for Mimic on `256` envs).

| Task (`env_id`) | Envs / budget | Method | Return | Final solved | Any-step solved | Train wall (s) | Steps/s | Peak RSS (MB) | CPU core-hours / seed (4 threads) |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `myoElbowPose1D6MRandom-v0` | `1` / `196,608` | PPO (`sb3`) | `772.24 ± 2.91` | `100.0 ± 0.0%` | `100.0 ± 0.0%` | `73.48 ± 3.26` | `2,680.9 ± 116.3` | `1,261` | `0.082` |
| `myoElbowPose1D6MRandom-v0` | `4` / `196,608` | SAC | **`777.60 ± 0.82`** | `100.0 ± 0.0%` | `100.0 ± 0.0%` | `783.29 ± 69.13` | `252.9 ± 21.2` | `1,589` | `0.870` |
| `myoChallengeRelocateP1-v0` | `1` / `196,608` | PPO (`sb3`) | `-4,566.23 ± 250.82` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `172.72 ± 6.15` | `1,139.8 ± 40.3` | `1,290` | `0.192` |
| `myoChallengeRelocateP1-v0` | `4` / `196,608` | SAC | **`-339.61 ± 27.88`** | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `2,636.10 ± 126.93` | `74.8 ± 3.6` | `1,661` | `2.929` |
| `myoFullBodyDirectional-v0` | `1` / `98,304` | PPO (`sb3`) | **`20.11 ± 0.95`** | `0.0 ± 0.0%` | `100.0 ± 0.0%` | `174.43 ± 15.21` | `567.7 ± 47.5` | `1,519` | `0.194` |
| `myoFullBodyDirectional-v0` | `4` / `98,304` | SAC | `-22.95 ± 27.49` | `0.0 ± 0.0%` | `100.0 ± 0.0%` | `2,063.30 ± 136.14` | `47.8 ± 3.1` | `2,177` | `2.293` |
| `myoMimic-v0` | `1` / `98,304` | PPO (`sb3`) | `3.89 ± 0.41` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `339.05 ± 31.13` | `292.3 ± 25.4` | `3,090` | `0.377` |
| `myoMimic-v0` | `4` / `98,304` | SAC | **`5.23 ± 0.13`** | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `3,132.99 ± 162.72` | `31.5 ± 1.7` | `3,415` | `3.481` |

*`myoMimic-v0` clip tracking (`clips=range(10)`, every clip from its start):* PPO (`sb3`) `norm_return = 0.075 ± 0.022`, `tracked_to_end = 0.0 ± 0.0%`, `mpjpe_mm = 166.0 ± 46.7`; SAC `norm_return = 0.129 ± 0.014`, `tracked_to_end = 0.0 ± 0.0%`, `mpjpe_mm = 167.1 ± 8.9`.

| Task (`env_id`) | Envs / budget | Method | Return | Final solved | Any-step solved | Train wall (s) | Steps/s | Peak torch VRAM (MB) | GPU hours / seed |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `myoElbowPose1D6MRandom-v0` | `512` / `983,040` | PPO (`rsl_rl`) | `770.51 ± 1.22` | `100.0 ± 0.0%` | `100.0 ± 0.0%` | `21.00 ± 0.15` | `46,810.6 ± 342.4` | `91` | `0.0058` |
| `myoElbowPose1D6MRandom-v0` | `512` / `983,040` | SAC | **`773.85 ± 1.06`** | `100.0 ± 0.0%` | `100.0 ± 0.0%` | `19.87 ± 0.59` | `49,525.4 ± 1,450.8` | `233` | `0.0055` |
| `myoMimic-v0` | `256` / `1,966,080` | PPO (`rsl_rl`) | `5.09 ± 0.21` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `384.29 ± 2.65` | `5,116.3 ± 35.5` | `941` | `0.1067` |
| `myoMimic-v0` | `256` / `1,966,080` | SAC | **`8.07 ± 0.24`** | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `424.80 ± 7.92` | `4,629.9 ± 85.2` | `4,063` | `0.1180` |

*`myoMimic-v0` clip tracking (`clips=range(10)`, every clip from its start):* PPO (`rsl_rl`) `norm_return = 0.107 ± 0.008`, `tracked_to_end = 0.0 ± 0.0%`, `mpjpe_mm = 174.7 ± 14.9`; SAC `norm_return = 0.239 ± 0.013`, `tracked_to_end = 0.0 ± 0.0%`, `mpjpe_mm = 181.6 ± 16.3`.

### Compute (sections 1 and 2, 3 seeds each)

- **CPU** (12 runs per method, `98,304` env steps per method): SAC `15.6 min` (`938.3 s`) of training time, PPO (`sb3`, `1` env) `1.7 min` (`101.5 s`).
- **GPU `mjlab`** (24 runs per method, `34,062,336` env steps per method on 1× RTX 5090): SAC `48.6 min` (`2,915.5 s`, `0.81` GPU-hours), PPO (`rsl_rl`) `28.1 min` (`1,685.1 s`, `0.47` GPU-hours).

### Stepping while updating (`--overlap`)

`--overlap` steps the environments while the updates of the same step run in a second thread, on a second CUDA stream (`training/common`'s `OverlappedUpdates`, shared with `training/td3`; on by default on CUDA, `--no-overlap` turns it off; CPU runs step and update in turn). What changes in the learning: the updates sample the buffer as it was before the step, so a new transition is first used one step later, and they draw their random numbers (batch indices and policy noise) from their own generator, seeded with `--seed`. The policy that acts is the same. The first updates, which compile, run alone. Milliseconds per vector step with `--compile`, RTX 5090, `mjlab` (steady state, from runs of 100 and 300 steps):

| Task | Environments, batch, updates per step | Without | With `--overlap` |
| :--- | :--- | ---: | ---: |
| `myoElbowPose1D6MRandom-v0` | 512, 8192, 2 | 1.93 | 1.39 |
| `myoElbowPose1D6MRandom-v0` | 4096, 32768, 8 | 35.5 | 32.7 |
| `myoHandPoseRandom-v0` | 1024, 8192, 2 | 4.40 | 2.82 |
| `myoLegWalk-v0` | 1024, 8192, 2 | 5.86 | 3.80 |
| `myoMimic-v0` | 256, 8192, 2 | 51.8 | 48.1 |

With 4096 `myoMimic-v0` environments the default replay buffer (`--buffer-size 4096` per environment) does not fit in the GPU's memory, so that row was not measured. Same number of steps, without `--compile`, mean (range) over seeds:

| Task | | Without | With `--overlap` |
| :--- | :--- | ---: | ---: |
| Elbow, 512 environments, 1,920 steps, seeds 1 to 5 | training time | 21.1 s (21.0 to 21.2) | 13.2 s (13.2 to 13.3) |
| | return at the end | 774.1 (773.4 to 775.3) | 774.8 (772.3 to 775.6) |
| Mimic, 256 environments, 7,680 steps, seeds 1 and 2 | training time | 469 s (469 to 470) | 430 s (429 to 431) |
| | return at the end | 7.19 (7.10 to 7.29) | 6.88 (6.73 to 7.04) |
| | position error, clips 0 to 9 | 177 mm (165 to 190) | 175 mm (163 to 187) |

All Elbow runs end 100 % solved. Seeded runs with and without `--overlap` are not comparable draw by draw, because the updates use their own generator.

### Reproducing All Benchmark Rows

The tables above were measured before `--overlap` became the default; add `--no-overlap` to the SAC commands to reproduce them exactly.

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
