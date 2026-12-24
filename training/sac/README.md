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

**Summary** (sections 1 and 3 on GPU: 24 December 2026; section 2 and all CPU rows: 6 December 2026):
- **Reaching and posing (`39` to `50` muscles):** SAC ends far above PPO. `myoHandReachRandom-v0`: `644.42 ± 46.42` (`63.3%` final / `85.0%` any-step solved) vs `201.50 ± 101.75` (`0.0%` / `1.7%`). `myoArmReachRandom-v0`: `520.80 ± 68.33` (`46.7%` / `56.7%`) vs `-62.52 ± 4.35` (`0.0%`). `myoHandPoseRandom-v0`: `-165.37 ± 4.87` vs `-286.47 ± 3.91` (neither solves). On all three, SAC's first checkpoint (`307,200` steps, `16` to `23` s) is already above PPO's final return.
- **Rough-terrain walking (`80` muscles, from scratch):** SAC reaches `4,933.75 ± 2,117.09` with `63.9%` any-step but only `2.8%` final success, with a large spread between seeds; PPO is highest at its first checkpoint (`614,400` steps) and ends at `70.13 ± 11.52`.
- **TableTennis and ChaseTag (`275` / `354` muscles):** nothing is solved. On TableTennis PPO ends higher (`196.14 ± 28.68` vs `142.88 ± 13.48`), although SAC is higher at the three earlier checkpoints. On ChaseTag SAC is slightly higher (`-76.47 ± 8.11` vs `-85.29 ± 0.85`), about the size of its seed spread.
- **Canonical tasks:** both solve `myoElbowPose1D6MRandom-v0` (SAC with the higher return); on `myoChallengeRelocateP1-v0` SAC's return is ten times better (`-325` vs `-3,429`), neither solves. PPO is better on `myoFullBodyDirectional-v0` (`15.28 ± 0.17` vs `8.82 ± 14.10`; `20.11` vs `-22.95` at the TD3 budget). On `myoMimic-v0` SAC has the higher return and normalized clip return but the larger position error at the short budgets (CPU `127` vs `98` mm, GPU `127` vs `81` mm); at the TD3 budgets the errors are equal (CPU `167` vs `166` mm, GPU `160` vs `160` mm). Neither tracks a clip to its end.
- **Cost:** per environment step, SAC takes `1.3x` to `1.7x` PPO's wall time on the six multi-DoF GPU tasks, `0.7x` (Elbow) and `1.1x` (Mimic) on the canonical GPU tasks at the TD3 budgets, and `7x` to `15x` on the CPU (4 SAC envs against PPO's 1).

**Hardware and software:** 1× NVIDIA GeForce RTX 5090 (32 GB), AMD Ryzen 9 9950X (16 cores / 32 threads), Linux x86\_64, Python `3.13.12`, PyTorch `2.13.0+cu129`, MuJoCo `3.11.0`, mujoco-warp `3.11.0`, `mjlab 1.6.0`, Stable-Baselines3 `2.7.1`. Section 1 and the GPU table of section 3: code at `c8a0edce`, `myo_sim 0.3.0`, with `--overlap` (the default on CUDA). Section 2 and the CPU table of section 3: code at `b2acb023`, `myo_sim 0.2.5`, before `--overlap` existed. GPU runs one at a time. CPU runs four at a time with `OMP_NUM_THREADS=4` each, on a host shared with other jobs, so their wall times and throughput are only indicative. `Peak torch VRAM (MB)` is `torch.cuda.max_memory_allocated()`. `Train wall (s)` is the training loop alone, without environment and motion setup, the one-time `torch.compile` warmup and the CPU evaluation. Returns are `mean ± std` (population) over the 3 seeds; bold marks the higher mean return.

### 1. Multi-DoF GPU `mjlab` tasks (`512` envs, `batch_size = 4096`, `num_updates = 8`, `--compile`)

| Task (`env_id`) | Muscles / budget | Method | Return | Final solved | Any-step solved | Train wall (s) | Steps/s | Peak torch VRAM (MB) | GPU hours / seed |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `myoHandReachRandom-v0` | `39` / `1,228,800` | PPO (`rsl_rl`) | `201.50 ± 101.75` | `0.0 ± 0.0%` | `1.7 ± 2.4%` | `50.30 ± 0.06` | `24,429.0 ± 31.3` | `138` | `0.0140` |
| `myoHandReachRandom-v0` | `39` / `1,228,800` | SAC | **`644.42 ± 46.42`** | `63.3 ± 12.5%` | `85.0 ± 10.8%` | `73.79 ± 1.57` | `16,661.0 ± 348.4` | `2,482` | `0.0205` |
| `myoArmReachRandom-v0` | `50` / `1,228,800` | PPO (`rsl_rl`) | `-62.52 ± 4.35` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `66.05 ± 0.06` | `18,602.9 ± 16.0` | `205` | `0.0183` |
| `myoArmReachRandom-v0` | `50` / `1,228,800` | SAC | **`520.80 ± 68.33`** | `46.7 ± 4.7%` | `56.7 ± 4.7%` | `89.04 ± 1.40` | `13,804.2 ± 215.2` | `2,263` | `0.0247` |
| `myoHandPoseRandom-v0` | `39` / `1,228,800` | PPO (`rsl_rl`) | `-286.47 ± 3.91` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `42.33 ± 0.00` | `29,029.1 ± 2.5` | `111` | `0.0118` |
| `myoHandPoseRandom-v0` | `39` / `1,228,800` | SAC | **`-165.37 ± 4.87`** | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `63.75 ± 0.51` | `19,277.8 ± 152.7` | `2,320` | `0.0177` |
| `myoLegRoughTerrainWalk-v0` | `80` / `2,457,600` | PPO (`rsl_rl`) | `70.13 ± 11.52` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `117.94 ± 0.08` | `20,837.9 ± 13.9` | `242` | `0.0328` |
| `myoLegRoughTerrainWalk-v0` | `80` / `2,457,600` | SAC | **`4,933.75 ± 2,117.09`** | `2.8 ± 3.9%` | `63.9 ± 30.7%` | `194.98 ± 3.46` | `12,608.5 ± 222.7` | `7,419` | `0.0542` |
| `myoChallengeTableTennisP0-v0` | `275` / `2,457,600` | PPO (`rsl_rl`) | **`196.14 ± 28.68`** | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `146.39 ± 0.55` | `16,788.1 ± 63.1` | `348` | `0.0407` |
| `myoChallengeTableTennisP0-v0` | `275` / `2,457,600` | SAC | `142.88 ± 13.48` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `250.62 ± 1.25` | `9,806.3 ± 48.6` | `9,336` | `0.0696` |
| `myoChallengeChaseTagFBP2-v0` | `354` / `2,457,600` | PPO (`rsl_rl`) | `-85.29 ± 0.85` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `157.90 ± 0.30` | `15,563.9 ± 29.9` | `476` | `0.0439` |
| `myoChallengeChaseTagFBP2-v0` | `354` / `2,457,600` | SAC | **`-76.47 ± 8.11`** | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `258.70 ± 0.58` | `9,500.0 ± 21.4` | `11,829` | `0.0719` |

#### Learning curves

| Task | `env_steps` | PPO wall (s) | PPO return (final / any-step solved) | SAC wall (s) | SAC return (final / any-step solved) |
| :--- | ---: | ---: | :--- | ---: | :--- |
| `myoHandReachRandom-v0` | `307,200` | `12.64` | `-11.79 ± 4.28` (`0.0%` / `0.0%`) | `19.54` | `397.78 ± 5.20` (`3.3%` / `11.7%`) |
| `myoHandReachRandom-v0` | `614,400` | `25.25` | `9.90 ± 10.39` (`0.0%` / `0.0%`) | `37.65` | `397.15 ± 17.97` (`3.3%` / `13.3%`) |
| `myoHandReachRandom-v0` | `921,600` | `37.76` | `76.77 ± 44.79` (`0.0%` / `0.0%`) | `55.72` | `501.17 ± 12.40` (`26.7%` / `70.0%`) |
| `myoHandReachRandom-v0` | `1,228,800` | `50.30` | `201.50 ± 101.75` (`0.0%` / `1.7%`) | `73.79` | `644.42 ± 46.42` (`63.3%` / `85.0%`) |
| `myoArmReachRandom-v0` | `307,200` | `16.49` | `-80.15 ± 5.09` (`0.0%` / `0.0%`) | `23.37` | `-32.27 ± 1.20` (`0.0%` / `0.0%`) |
| `myoArmReachRandom-v0` | `614,400` | `33.25` | `-83.79 ± 11.45` (`0.0%` / `0.0%`) | `45.30` | `1.48 ± 13.82` (`0.0%` / `5.0%`) |
| `myoArmReachRandom-v0` | `921,600` | `49.70` | `-81.68 ± 9.98` (`0.0%` / `0.0%`) | `67.17` | `269.27 ± 106.13` (`18.3%` / `40.0%`) |
| `myoArmReachRandom-v0` | `1,228,800` | `66.05` | `-62.52 ± 4.35` (`0.0%` / `0.0%`) | `89.04` | `520.80 ± 68.33` (`46.7%` / `56.7%`) |
| `myoHandPoseRandom-v0` | `307,200` | `10.77` | `-300.30 ± 3.23` (`0.0%` / `0.0%`) | `16.48` | `-228.58 ± 5.62` (`0.0%` / `0.0%`) |
| `myoHandPoseRandom-v0` | `614,400` | `21.33` | `-297.99 ± 2.51` (`0.0%` / `0.0%`) | `32.27` | `-201.71 ± 3.09` (`0.0%` / `0.0%`) |
| `myoHandPoseRandom-v0` | `921,600` | `31.81` | `-295.69 ± 6.73` (`0.0%` / `0.0%`) | `48.01` | `-184.78 ± 2.73` (`0.0%` / `0.0%`) |
| `myoHandPoseRandom-v0` | `1,228,800` | `42.33` | `-286.47 ± 3.91` (`0.0%` / `0.0%`) | `63.75` | `-165.37 ± 4.87` (`0.0%` / `0.0%`) |
| `myoLegRoughTerrainWalk-v0` | `614,400` | `30.39` | `202.17 ± 3.41` (`0.0%` / `0.0%`) | `49.41` | `531.08 ± 77.95` (`0.0%` / `0.0%`) |
| `myoLegRoughTerrainWalk-v0` | `1,228,800` | `59.83` | `186.65 ± 12.57` (`0.0%` / `0.0%`) | `97.88` | `1,008.39 ± 63.24` (`0.0%` / `0.0%`) |
| `myoLegRoughTerrainWalk-v0` | `1,843,200` | `88.90` | `118.22 ± 24.11` (`0.0%` / `0.0%`) | `146.27` | `1,634.49 ± 532.42` (`0.0%` / `30.6%`) |
| `myoLegRoughTerrainWalk-v0` | `2,457,600` | `117.94` | `70.13 ± 11.52` (`0.0%` / `0.0%`) | `194.98` | `4,933.75 ± 2,117.09` (`2.8%` / `63.9%`) |
| `myoChallengeTableTennisP0-v0` | `614,400` | `36.73` | `97.87 ± 3.06` (`0.0%` / `0.0%`) | `61.93` | `176.62 ± 31.66` (`0.0%` / `0.0%`) |
| `myoChallengeTableTennisP0-v0` | `1,228,800` | `73.15` | `102.08 ± 3.35` (`0.0%` / `0.0%`) | `124.93` | `255.91 ± 44.58` (`0.0%` / `0.0%`) |
| `myoChallengeTableTennisP0-v0` | `1,843,200` | `109.76` | `130.49 ± 14.03` (`0.0%` / `0.0%`) | `187.70` | `202.11 ± 52.31` (`0.0%` / `0.0%`) |
| `myoChallengeTableTennisP0-v0` | `2,457,600` | `146.39` | `196.14 ± 28.68` (`0.0%` / `0.0%`) | `250.62` | `142.88 ± 13.48` (`0.0%` / `0.0%`) |
| `myoChallengeChaseTagFBP2-v0` | `614,400` | `39.25` | `-83.44 ± 5.98` (`0.0%` / `0.0%`) | `64.71` | `-77.07 ± 7.41` (`0.0%` / `0.0%`) |
| `myoChallengeChaseTagFBP2-v0` | `1,228,800` | `78.69` | `-80.76 ± 6.64` (`0.0%` / `0.0%`) | `129.02` | `-85.47 ± 2.12` (`0.0%` / `0.0%`) |
| `myoChallengeChaseTagFBP2-v0` | `1,843,200` | `118.22` | `-79.28 ± 9.28` (`0.0%` / `0.0%`) | `193.76` | `-81.99 ± 8.38` (`0.0%` / `0.0%`) |
| `myoChallengeChaseTagFBP2-v0` | `2,457,600` | `157.90` | `-85.29 ± 0.85` (`0.0%` / `0.0%`) | `258.70` | `-76.47 ± 8.11` (`0.0%` / `0.0%`) |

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

The flags of section 2, with the budgets of `training/td3`'s benchmark (CPU: `196,608` steps for Elbow and Relocate, `98,304` for Directional and Mimic; GPU: `983,040` for Elbow on `512` envs, `1,966,080` for Mimic on `256` envs). The CPU rows are means over few evaluation episodes per seed (Elbow and Relocate 4, Directional 5, Mimic 6), the GPU rows over 20 (Elbow) and 14 (Mimic).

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
| `myoElbowPose1D6MRandom-v0` | `512` / `983,040` | PPO (`rsl_rl`) | `769.04 ± 1.60` | `100.0 ± 0.0%` | `100.0 ± 0.0%` | `22.16 ± 0.20` | `44,363.6 ± 403.2` | `91` | `0.0062` |
| `myoElbowPose1D6MRandom-v0` | `512` / `983,040` | SAC | **`773.35 ± 1.30`** | `100.0 ± 0.0%` | `100.0 ± 0.0%` | `15.25 ± 1.08` | `64,783.2 ± 4,381.1` | `297` | `0.0042` |
| `myoMimic-v0` | `256` / `1,966,080` | PPO (`rsl_rl`) | `4.82 ± 0.06` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `403.83 ± 1.05` | `4,868.6 ± 12.6` | `941` | `0.1122` |
| `myoMimic-v0` | `256` / `1,966,080` | SAC | **`7.89 ± 0.42`** | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `432.95 ± 1.45` | `4,541.2 ± 15.2` | `4,129` | `0.1203` |

*`myoMimic-v0` clip tracking (`clips=range(10)`, every clip from its start):* PPO (`rsl_rl`) `norm_return = 0.100 ± 0.002`, `tracked_to_end = 0.0 ± 0.0%`, `mpjpe_mm = 159.7 ± 9.4`; SAC `norm_return = 0.214 ± 0.013`, `tracked_to_end = 0.0 ± 0.0%`, `mpjpe_mm = 160.0 ± 8.3`.

### Compute (3 seeds each)

- **CPU, section 2** (12 runs per method, `98,304` env steps per method): SAC `15.6 min` (`938.3 s`) of training time, PPO (`sb3`, `1` env) `1.7 min` (`101.5 s`).
- **GPU `mjlab`, sections 1 and 3** (24 runs per method, `42,024,960` env steps per method on 1× RTX 5090): SAC `69.0 min` (`4,137.2 s`, `1.15` GPU-hours), PPO (`rsl_rl`) `50.3 min` (`3,020.7 s`, `0.84` GPU-hours).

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

The GPU rows of section 2 were measured without `--overlap`, now the default; add `--no-overlap` to their SAC commands to reproduce them.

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

    # 2. Canonical GPU mjlab tasks, short budgets
    python training/sac/scripts/benchmark_ppo.py --method "$method" --backend mjlab --env-id myoElbowPose1D6MRandom-v0 --num-envs 512 --env-steps 245760 --eval-every-steps 61440 --batch-size 2048 --buffer-size 2048 --num-updates 2 --compile --eval-episodes 20 --seed "$seed"
    python training/sac/scripts/benchmark_ppo.py --method "$method" --backend mjlab --env-id myoMimic-v0 --num-envs 256 --env-steps 49152 --eval-every-steps 12288 --batch-size 2048 --buffer-size 1024 --num-updates 2 --compile --eval-episodes 10 --eval-mimic-clips 10 --seed "$seed"

    # 3. The TD3 benchmark's budgets, GPU then CPU
    python training/sac/scripts/benchmark_ppo.py --method "$method" --backend mjlab --env-id myoElbowPose1D6MRandom-v0 --num-envs 512 --env-steps 983040 --eval-every-steps 245760 --batch-size 2048 --buffer-size 2048 --num-updates 2 --compile --eval-episodes 20 --seed "$seed" --out-dir logs/bench_long
    python training/sac/scripts/benchmark_ppo.py --method "$method" --backend mjlab --env-id myoMimic-v0 --num-envs 256 --env-steps 1966080 --eval-every-steps 491520 --batch-size 2048 --buffer-size 1024 --num-updates 2 --compile --eval-episodes 14 --eval-mimic-clips 10 --seed "$seed" --out-dir logs/bench_long
    python training/sac/scripts/benchmark_ppo.py --method "$method" --backend cpu --env-id myoElbowPose1D6MRandom-v0 --num-envs "$cpu_envs" --env-steps 196608 --eval-every-steps 49152 --batch-size 256 --buffer-size 4096 --num-updates 2 --eval-episodes 4 --seed "$seed" --out-dir logs/bench_long
    python training/sac/scripts/benchmark_ppo.py --method "$method" --backend cpu --env-id myoChallengeRelocateP1-v0 --num-envs "$cpu_envs" --env-steps 196608 --eval-every-steps 49152 --batch-size 256 --buffer-size 2048 --num-updates 2 --eval-episodes 4 --seed "$seed" --out-dir logs/bench_long
    python training/sac/scripts/benchmark_ppo.py --method "$method" --backend cpu --env-id myoFullBodyDirectional-v0 --num-envs "$cpu_envs" --env-steps 98304 --eval-every-steps 24576 --batch-size 256 --buffer-size 2048 --num-updates 2 --eval-episodes 5 --seed "$seed" --out-dir logs/bench_long
    python training/sac/scripts/benchmark_ppo.py --method "$method" --backend cpu --env-id myoMimic-v0 --num-envs "$cpu_envs" --env-steps 98304 --eval-every-steps 24576 --batch-size 256 --buffer-size 2048 --num-updates 2 --eval-episodes 6 --seed "$seed" --out-dir logs/bench_long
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
