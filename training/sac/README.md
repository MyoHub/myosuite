# Canonical Soft Actor-Critic (`training/sac`) for MyoSuite

Standalone, high-throughput distributional Soft Actor-Critic (`SAC`) training package (`myosuite-sac`) for MyoSuite CPU and `mjlab` GPU environments. Following [`docs/source/developer/training-guidelines.md`](../../docs/source/developer/training-guidelines.md) (`#961` / Discussion `#965`), `training/sac/` provides MyoSuite's canonical `SAC` implementation with essential parameters rather than separate paper-branded trainers (complementing the generic Stable-Baselines3 CPU CLI wrapper `scripts/train_sb3.py --algo sac`, which wraps vanilla single-step CPU SB3 SAC without `mjlab` GPU vectorisation, distributional critics, or temporal Zeta noise).

## Key Algorithmic Components & Attribution

`myosuite-sac` combines these mechanisms from the literature. The benefits named below are the papers' motivation; this package has no ablation of them:

1. **Continuous Gaussian Distributional Twin Critic & Dimension-wise Entropy Modulation (`DEM`)** — adapted from **FastDSAC** (*Xue, Wang et al., "FastDSAC: Breaking the Speed Barrier of Distributional Soft Actor-Critic for Continuous Control", arXiv:2603.12612, 2026*; [`EIT-EAST-Lab/FastDSAC_official`](https://github.com/EIT-EAST-Lab/FastDSAC_official), **MIT License**; building on the DSAC-T twin Gaussian distributional formulation of *Duan et al., IEEE TPAMI 2025*):
   - Evaluates twin `(mean, std)` Q-distributions in fused batched GEMMs (`torch.baddbmm`) with bounded variance-ratio Huber loss — avoiding fixed `[-v, v]` C51 value-support clipping across tasks ranging from `-3500` contact penalties (`myoChallengeRelocateP1-v0`) to `>10,000` locomotion returns (`myoLegRoughTerrainWalk-v0`).
   - Allocates exploration entropy per muscle actuator (clipping temperature-scaled DEM logits to `[-3, 3]`, modulating them per environment by `[0.5, 1.5]`, and applying `softmax * n_act`) so postural/stance agonists can act deterministically while swing/synergist muscles explore.
2. **Signed Bottleneck Hyperspherical Normalization & Truncated-Zeta Temporal Noise Persistence** — adapted from **FlashSAC** (*Kim, Lee et al., "FlashSAC: Fast and Stable Off-Policy Reinforcement Learning for High-Dimensional Robot Control", arXiv:2604.04539, 2026*; [`Holiday-Robot/FlashSAC`](https://github.com/Holiday-Robot/FlashSAC), **MIT License**):
   - Projects bottleneck pre-head representations (`h3 = max(16, hidden_dim // 4, min(256, n_act))`) onto the full signed $\sqrt{d}$-hypersphere (`HypersphereNorm -> SiLU`, ONNX-native) while keeping fast `ReLU` hidden trunks — meant to limit critic drift at high update-to-data ratios and rank collapse.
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
2. **the four canonical tasks** of `training-guidelines.md` (CPU, plus the registered `mjlab` twins).

All runs use the environments' observations, actions and rewards unchanged, 3 matched seeds (`1, 2, 3`) and the same environment-step budget per task. Every checkpoint is evaluated deterministically on fresh seeded CPU episodes (`seed + 10000 + ep`) through `myosuite_training.evaluation`, which draws `myoMimic-v0` starts uniformly; final-step and any-step solved rates are both reported (`#953`).

**Summary** (24 December 2026):
- **Reaching and posing (`39` to `50` muscles):** SAC ends far above PPO. `myoHandReachRandom-v0`: `644.42 ± 56.85` (`63.3%` final / `85.0%` any-step solved) vs `201.50 ± 124.62` (`0.0%` / `1.7%`). `myoArmReachRandom-v0`: `520.80 ± 83.69` (`46.7%` / `56.7%`) vs `-62.52 ± 5.33` (`0.0%`). `myoHandPoseRandom-v0`: `-165.37 ± 5.97` vs `-286.47 ± 4.78` (neither solves).
- **Rough-terrain walking (`80` muscles, from scratch):** SAC reaches `4,933.75 ± 2,592.89` with `63.9%` any-step but only `2.8%` final success, with a large spread between seeds; PPO is highest at its first checkpoint (`614,400` steps) and ends at `70.13 ± 14.11`.
- **TableTennis and ChaseTag (`275` / `354` muscles):** nothing is solved. On TableTennis PPO ends higher (`196.14 ± 35.12` vs `142.88 ± 16.51`), although SAC is higher at the three earlier checkpoints. On ChaseTag SAC is slightly higher (`-76.47 ± 9.94` vs `-85.29 ± 1.05`), about the size of its seed spread.
- **Canonical tasks:** both solve `myoElbowPose1D6MRandom-v0`, SAC with a slightly higher return. **`myoChallengeRelocateP1-v0` is no win for SAC**, although its return is less negative (`-304` vs `-4,165`): every step costs reward, and the episode ends when the palm is more than 0.5 m from the object. SAC ends it after `10` of `150` steps, PPO uses all `150`; per step both collect about the same (`-29.6` and `-27.8`). Neither solves it. **PPO is better on `myoFullBodyDirectional-v0`** (`18.99 ± 1.73` vs `-31.88 ± 33.79`), although SAC's episodes are longer (`92` vs `49` steps). On `myoMimic-v0` SAC has the higher return and normalized clip return (CPU `5.64` vs `4.09`, GPU `7.89` vs `4.82`); its position error is lower on the CPU (`142` vs `180` mm, with a wide PPO spread) and equal on the GPU (`160` mm). Neither tracks a clip to its end.
- **Cost:** per environment step, SAC takes `1.3x` to `1.7x` PPO's wall time on the six multi-DoF GPU tasks, `0.7x` (Elbow) and `1.1x` (Mimic) on the canonical GPU tasks, and `8x` to `13x` on the CPU (4 SAC envs against PPO's 1).

**Hardware and software:** 1× NVIDIA GeForce RTX 5090 (32 GB), AMD Ryzen 9 9950X (16 cores / 32 threads), Linux x86\_64, Python `3.13.12`, PyTorch `2.13.0+cu129`, MuJoCo `3.11.0`, mujoco-warp `3.11.0`, `mjlab 1.6.0`, Stable-Baselines3 `2.7.1`, `myo_sim 0.3.0`, code at `c8a0edce`, with `--overlap` on the GPU (the default on CUDA). GPU runs one at a time. CPU runs three at a time with `OMP_NUM_THREADS=4` each, on a host shared with other jobs, so their wall times and throughput are only indicative. `Peak torch VRAM (MB)` is `torch.cuda.max_memory_allocated()`. `Train wall (s)` is the training loop alone, without environment and motion setup, the one-time `torch.compile` warmup and the CPU evaluation. Returns are `mean ± std` (sample, as `myosuite-training-bench table` prints it) over the 3 seeds; bold marks the higher mean return, except where it only comes from ending episodes early.

### 1. Multi-DoF GPU `mjlab` tasks (`512` envs, `batch_size = 4096`, `num_updates = 8`, `--compile`)

| Task (`env_id`) | Muscles / budget | Method | Return | Final solved | Any-step solved | Episode steps | Train wall (s) | Steps/s | Peak torch VRAM (MB) | GPU hours / seed |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `myoHandReachRandom-v0` | `39` / `1,228,800` | PPO (`rsl_rl`) | `201.50 ± 124.62` | `0.0 ± 0.0%` | `1.7 ± 2.9%` | `100.0 ± 0.0` | `50.30 ± 0.08` | `24,429.0 ± 38.3` | `138` | `0.0140` |
| `myoHandReachRandom-v0` | `39` / `1,228,800` | SAC | **`644.42 ± 56.85`** | `63.3 ± 15.3%` | `85.0 ± 13.2%` | `100.0 ± 0.0` | `73.79 ± 1.92` | `16,661.0 ± 426.7` | `2,482` | `0.0205` |
| `myoArmReachRandom-v0` | `50` / `1,228,800` | PPO (`rsl_rl`) | `-62.52 ± 5.33` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `150.0 ± 0.0` | `66.05 ± 0.07` | `18,602.9 ± 19.5` | `205` | `0.0183` |
| `myoArmReachRandom-v0` | `50` / `1,228,800` | SAC | **`520.80 ± 83.69`** | `46.7 ± 5.8%` | `56.7 ± 5.8%` | `150.0 ± 0.0` | `89.04 ± 1.72` | `13,804.2 ± 263.6` | `2,263` | `0.0247` |
| `myoHandPoseRandom-v0` | `39` / `1,228,800` | PPO (`rsl_rl`) | `-286.47 ± 4.78` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `100.0 ± 0.0` | `42.33 ± 0.00` | `29,029.1 ± 3.0` | `111` | `0.0118` |
| `myoHandPoseRandom-v0` | `39` / `1,228,800` | SAC | **`-165.37 ± 5.97`** | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `100.0 ± 0.0` | `63.75 ± 0.62` | `19,277.8 ± 187.1` | `2,320` | `0.0177` |
| `myoLegRoughTerrainWalk-v0` | `80` / `2,457,600` | PPO (`rsl_rl`) | `70.13 ± 14.11` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `27.7 ± 0.5` | `117.94 ± 0.10` | `20,837.9 ± 17.0` | `242` | `0.0328` |
| `myoLegRoughTerrainWalk-v0` | `80` / `2,457,600` | SAC | **`4,933.75 ± 2,592.89`** | `2.8 ± 4.8%` | `63.9 ± 37.6%` | `425.8 ± 180.7` | `194.98 ± 4.24` | `12,608.5 ± 272.8` | `7,419` | `0.0542` |
| `myoChallengeTableTennisP0-v0` | `275` / `2,457,600` | PPO (`rsl_rl`) | **`196.14 ± 35.12`** | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `85.3 ± 28.9` | `146.39 ± 0.68` | `16,788.1 ± 77.3` | `348` | `0.0407` |
| `myoChallengeTableTennisP0-v0` | `275` / `2,457,600` | SAC | `142.88 ± 16.51` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `95.7 ± 9.2` | `250.62 ± 1.53` | `9,806.3 ± 59.5` | `9,336` | `0.0696` |
| `myoChallengeChaseTagFBP2-v0` | `354` / `2,457,600` | PPO (`rsl_rl`) | `-85.29 ± 1.05` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `79.8 ± 10.8` | `157.90 ± 0.37` | `15,563.9 ± 36.6` | `476` | `0.0439` |
| `myoChallengeChaseTagFBP2-v0` | `354` / `2,457,600` | SAC | **`-76.47 ± 9.94`** | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `98.0 ± 18.5` | `258.70 ± 0.72` | `9,500.0 ± 26.3` | `11,829` | `0.0719` |

#### Learning curves

| Task | `env_steps` | PPO wall (s) | PPO return (final / any-step solved) | SAC wall (s) | SAC return (final / any-step solved) |
| :--- | ---: | ---: | :--- | ---: | :--- |
| `myoHandReachRandom-v0` | `307,200` | `12.64` | `-11.79 ± 5.24` (`0.0%` / `0.0%`) | `19.54` | `397.78 ± 6.36` (`3.3%` / `11.7%`) |
| `myoHandReachRandom-v0` | `614,400` | `25.25` | `9.90 ± 12.73` (`0.0%` / `0.0%`) | `37.65` | `397.15 ± 22.01` (`3.3%` / `13.3%`) |
| `myoHandReachRandom-v0` | `921,600` | `37.76` | `76.77 ± 54.86` (`0.0%` / `0.0%`) | `55.72` | `501.17 ± 15.18` (`26.7%` / `70.0%`) |
| `myoHandReachRandom-v0` | `1,228,800` | `50.30` | `201.50 ± 124.62` (`0.0%` / `1.7%`) | `73.79` | `644.42 ± 56.85` (`63.3%` / `85.0%`) |
| `myoArmReachRandom-v0` | `307,200` | `16.49` | `-80.15 ± 6.24` (`0.0%` / `0.0%`) | `23.37` | `-32.27 ± 1.47` (`0.0%` / `0.0%`) |
| `myoArmReachRandom-v0` | `614,400` | `33.25` | `-83.79 ± 14.02` (`0.0%` / `0.0%`) | `45.30` | `1.48 ± 16.93` (`0.0%` / `5.0%`) |
| `myoArmReachRandom-v0` | `921,600` | `49.70` | `-81.68 ± 12.22` (`0.0%` / `0.0%`) | `67.17` | `269.27 ± 129.99` (`18.3%` / `40.0%`) |
| `myoArmReachRandom-v0` | `1,228,800` | `66.05` | `-62.52 ± 5.33` (`0.0%` / `0.0%`) | `89.04` | `520.80 ± 83.69` (`46.7%` / `56.7%`) |
| `myoHandPoseRandom-v0` | `307,200` | `10.77` | `-300.30 ± 3.96` (`0.0%` / `0.0%`) | `16.48` | `-228.58 ± 6.88` (`0.0%` / `0.0%`) |
| `myoHandPoseRandom-v0` | `614,400` | `21.33` | `-297.99 ± 3.07` (`0.0%` / `0.0%`) | `32.27` | `-201.71 ± 3.78` (`0.0%` / `0.0%`) |
| `myoHandPoseRandom-v0` | `921,600` | `31.81` | `-295.69 ± 8.24` (`0.0%` / `0.0%`) | `48.01` | `-184.78 ± 3.34` (`0.0%` / `0.0%`) |
| `myoHandPoseRandom-v0` | `1,228,800` | `42.33` | `-286.47 ± 4.78` (`0.0%` / `0.0%`) | `63.75` | `-165.37 ± 5.97` (`0.0%` / `0.0%`) |
| `myoLegRoughTerrainWalk-v0` | `614,400` | `30.39` | `202.17 ± 4.17` (`0.0%` / `0.0%`) | `49.41` | `531.08 ± 95.47` (`0.0%` / `0.0%`) |
| `myoLegRoughTerrainWalk-v0` | `1,228,800` | `59.83` | `186.65 ± 15.39` (`0.0%` / `0.0%`) | `97.88` | `1,008.39 ± 77.45` (`0.0%` / `0.0%`) |
| `myoLegRoughTerrainWalk-v0` | `1,843,200` | `88.90` | `118.22 ± 29.53` (`0.0%` / `0.0%`) | `146.27` | `1,634.49 ± 652.08` (`0.0%` / `30.6%`) |
| `myoLegRoughTerrainWalk-v0` | `2,457,600` | `117.94` | `70.13 ± 14.11` (`0.0%` / `0.0%`) | `194.98` | `4,933.75 ± 2,592.89` (`2.8%` / `63.9%`) |
| `myoChallengeTableTennisP0-v0` | `614,400` | `36.73` | `97.87 ± 3.75` (`0.0%` / `0.0%`) | `61.93` | `176.62 ± 38.78` (`0.0%` / `0.0%`) |
| `myoChallengeTableTennisP0-v0` | `1,228,800` | `73.15` | `102.08 ± 4.10` (`0.0%` / `0.0%`) | `124.93` | `255.91 ± 54.60` (`0.0%` / `0.0%`) |
| `myoChallengeTableTennisP0-v0` | `1,843,200` | `109.76` | `130.49 ± 17.18` (`0.0%` / `0.0%`) | `187.70` | `202.11 ± 64.07` (`0.0%` / `0.0%`) |
| `myoChallengeTableTennisP0-v0` | `2,457,600` | `146.39` | `196.14 ± 35.12` (`0.0%` / `0.0%`) | `250.62` | `142.88 ± 16.51` (`0.0%` / `0.0%`) |
| `myoChallengeChaseTagFBP2-v0` | `614,400` | `39.25` | `-83.44 ± 7.33` (`0.0%` / `0.0%`) | `64.71` | `-77.07 ± 9.07` (`0.0%` / `0.0%`) |
| `myoChallengeChaseTagFBP2-v0` | `1,228,800` | `78.69` | `-80.76 ± 8.13` (`0.0%` / `0.0%`) | `129.02` | `-85.47 ± 2.60` (`0.0%` / `0.0%`) |
| `myoChallengeChaseTagFBP2-v0` | `1,843,200` | `118.22` | `-79.28 ± 11.36` (`0.0%` / `0.0%`) | `193.76` | `-81.99 ± 10.26` (`0.0%` / `0.0%`) |
| `myoChallengeChaseTagFBP2-v0` | `2,457,600` | `157.90` | `-85.29 ± 1.05` (`0.0%` / `0.0%`) | `258.70` | `-76.47 ± 9.94` (`0.0%` / `0.0%`) |

### 2. Canonical four tasks

Whole PPO rollouts and whole SAC vector steps, so both arms run exactly the same number of environment steps. `myoChallengeRelocateP1-v0` and `myoFullBodyDirectional-v0` have no `mjlab` twin.

#### CPU (`num_updates = 2`, `batch_size = 256`)

| Task (`env_id`) | Envs / budget | Method | Return | Final solved | Any-step solved | Episode steps | Train wall (s) | Steps/s | Peak RSS (MB) | CPU core-hours / seed (4 threads) |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `myoElbowPose1D6MRandom-v0` | `1` / `196,608` | PPO (`sb3`) | `770.58 ± 1.64` | `100.0 ± 0.0%` | `100.0 ± 0.0%` | `100.0 ± 0.0` | `77.75 ± 3.11` | `2,531.4 ± 103.5` | `1,248` | `0.086` |
| `myoElbowPose1D6MRandom-v0` | `4` / `196,608` | SAC | **`777.05 ± 1.26`** | `100.0 ± 0.0%` | `100.0 ± 0.0%` | `100.0 ± 0.0` | `608.50 ± 47.67` | `324.5 ± 26.5` | `1,557` | `0.676` |
| `myoChallengeRelocateP1-v0` | `1` / `196,608` | PPO (`sb3`) | `-4,164.95 ± 243.88` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `150.0 ± 0.0` | `178.32 ± 4.64` | `1,103.0 ± 28.4` | `1,283` | `0.198` |
| `myoChallengeRelocateP1-v0` | `4` / `196,608` | SAC | `-303.52 ± 15.13` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `10.2 ± 0.4` | `2,294.29 ± 4.85` | `85.7 ± 0.2` | `1,654` | `2.549` |
| `myoFullBodyDirectional-v0` | `1` / `98,304` | PPO (`sb3`) | **`18.99 ± 1.73`** | `0.0 ± 0.0%` | `100.0 ± 0.0%` | `49.2 ± 1.5` | `180.93 ± 2.59` | `543.4 ± 7.7` | `1,516` | `0.201` |
| `myoFullBodyDirectional-v0` | `4` / `98,304` | SAC | `-31.88 ± 33.79` | `0.0 ± 0.0%` | `100.0 ± 0.0%` | `91.7 ± 17.8` | `1,869.60 ± 15.90` | `52.6 ± 0.4` | `2,162` | `2.077` |
| `myoMimic-v0` | `1` / `98,304` | PPO (`sb3`) | `4.09 ± 0.31` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `42.3 ± 3.8` | `368.40 ± 4.68` | `266.9 ± 3.4` | `2,967` | `0.409` |
| `myoMimic-v0` | `4` / `98,304` | SAC | **`5.64 ± 0.50`** | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `52.9 ± 2.0` | `2,820.09 ± 18.90` | `34.9 ± 0.2` | `3,255` | `3.133` |

*`myoMimic-v0` clip tracking (`clips=range(10)`, every clip from its start):* PPO (`sb3`) `norm_return = 0.077 ± 0.004`, `tracked_to_end = 0.0 ± 0.0%`, `mpjpe_mm = 180.0 ± 30.4`; SAC `norm_return = 0.136 ± 0.004`, `tracked_to_end = 0.0 ± 0.0%`, `mpjpe_mm = 142.3 ± 16.4`.

#### GPU `mjlab` (`num_updates = 2`, `batch_size = 2048`, `--compile`)

| Task (`env_id`) | Envs / budget | Method | Return | Final solved | Any-step solved | Episode steps | Train wall (s) | Steps/s | Peak torch VRAM (MB) | GPU hours / seed |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `myoElbowPose1D6MRandom-v0` | `512` / `983,040` | PPO (`rsl_rl`) | `769.04 ± 1.96` | `100.0 ± 0.0%` | `100.0 ± 0.0%` | `100.0 ± 0.0` | `22.16 ± 0.25` | `44,363.6 ± 493.8` | `91` | `0.0062` |
| `myoElbowPose1D6MRandom-v0` | `512` / `983,040` | SAC | **`773.35 ± 1.59`** | `100.0 ± 0.0%` | `100.0 ± 0.0%` | `100.0 ± 0.0` | `15.25 ± 1.33` | `64,783.2 ± 5,365.8` | `297` | `0.0042` |
| `myoMimic-v0` | `256` / `1,966,080` | PPO (`rsl_rl`) | `4.82 ± 0.08` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `43.2 ± 2.5` | `403.83 ± 1.28` | `4,868.6 ± 15.4` | `941` | `0.1122` |
| `myoMimic-v0` | `256` / `1,966,080` | SAC | **`7.89 ± 0.51`** | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `64.8 ± 2.1` | `432.95 ± 1.78` | `4,541.2 ± 18.6` | `4,129` | `0.1203` |

*`myoMimic-v0` clip tracking (`clips=range(10)`, every clip from its start):* PPO (`rsl_rl`) `norm_return = 0.100 ± 0.002`, `tracked_to_end = 0.0 ± 0.0%`, `mpjpe_mm = 159.7 ± 11.5`; SAC `norm_return = 0.214 ± 0.016`, `tracked_to_end = 0.0 ± 0.0%`, `mpjpe_mm = 160.0 ± 10.1`.

#### Learning curves

| Task | `env_steps` | PPO wall (s) | PPO return (final / any-step solved) | SAC wall (s) | SAC return (final / any-step solved) |
| :--- | ---: | ---: | :--- | ---: | :--- |
| CPU `myoElbowPose1D6MRandom-v0` | `49,152` | `19.70` | `740.21 ± 13.62` (`100.0%` / `100.0%`) | `151.72` | `774.73 ± 2.44` (`100.0%` / `100.0%`) |
| CPU `myoElbowPose1D6MRandom-v0` | `98,304` | `38.78` | `764.85 ± 3.90` (`100.0%` / `100.0%`) | `306.81` | `775.70 ± 1.32` (`100.0%` / `100.0%`) |
| CPU `myoElbowPose1D6MRandom-v0` | `147,456` | `58.00` | `768.86 ± 2.31` (`100.0%` / `100.0%`) | `458.60` | `776.91 ± 0.57` (`100.0%` / `100.0%`) |
| CPU `myoElbowPose1D6MRandom-v0` | `196,608` | `77.75` | `770.58 ± 1.64` (`100.0%` / `100.0%`) | `608.50` | `777.05 ± 1.26` (`100.0%` / `100.0%`) |
| CPU `myoChallengeRelocateP1-v0` | `49,152` | `44.51` | `-3,817.67 ± 411.49` (`0.0%` / `0.0%`) | `542.62` | `-295.01 ± 2.08` (`0.0%` / `0.0%`) |
| CPU `myoChallengeRelocateP1-v0` | `98,304` | `88.87` | `-3,751.51 ± 375.97` (`0.0%` / `0.0%`) | `1,125.62` | `-295.01 ± 2.08` (`0.0%` / `0.0%`) |
| CPU `myoChallengeRelocateP1-v0` | `147,456` | `133.75` | `-3,933.12 ± 363.46` (`0.0%` / `0.0%`) | `1,708.76` | `-295.01 ± 2.08` (`0.0%` / `0.0%`) |
| CPU `myoChallengeRelocateP1-v0` | `196,608` | `178.32` | `-4,164.95 ± 243.88` (`0.0%` / `0.0%`) | `2,294.29` | `-303.52 ± 15.13` (`0.0%` / `0.0%`) |
| CPU `myoFullBodyDirectional-v0` | `24,576` | `46.01` | `17.29 ± 0.62` (`0.0%` / `100.0%`) | `429.83` | `-6.45 ± 34.24` (`0.0%` / `100.0%`) |
| CPU `myoFullBodyDirectional-v0` | `49,152` | `90.32` | `18.97 ± 1.20` (`0.0%` / `100.0%`) | `902.17` | `-30.72 ± 37.43` (`0.0%` / `100.0%`) |
| CPU `myoFullBodyDirectional-v0` | `73,728` | `136.03` | `19.10 ± 1.72` (`0.0%` / `100.0%`) | `1,383.86` | `-13.21 ± 30.12` (`0.0%` / `100.0%`) |
| CPU `myoFullBodyDirectional-v0` | `98,304` | `180.93` | `18.99 ± 1.73` (`0.0%` / `100.0%`) | `1,869.60` | `-31.88 ± 33.79` (`0.0%` / `100.0%`) |
| CPU `myoMimic-v0` | `24,576` | `90.88` | `3.50 ± 0.71` (`0.0%` / `0.0%`) | `728.59` | `4.55 ± 0.08` (`0.0%` / `0.0%`) |
| CPU `myoMimic-v0` | `49,152` | `182.94` | `4.07 ± 0.19` (`0.0%` / `0.0%`) | `1,456.08` | `5.29 ± 0.17` (`0.0%` / `0.0%`) |
| CPU `myoMimic-v0` | `73,728` | `275.39` | `4.43 ± 0.35` (`0.0%` / `0.0%`) | `2,144.69` | `5.52 ± 0.58` (`0.0%` / `0.0%`) |
| CPU `myoMimic-v0` | `98,304` | `368.40` | `4.09 ± 0.31` (`0.0%` / `0.0%`) | `2,820.09` | `5.64 ± 0.50` (`0.0%` / `0.0%`) |
| GPU `myoElbowPose1D6MRandom-v0` | `245,760` | `5.88` | `769.17 ± 2.06` (`100.0%` / `100.0%`) | `4.79` | `773.53 ± 1.48` (`100.0%` / `100.0%`) |
| GPU `myoElbowPose1D6MRandom-v0` | `491,520` | `11.30` | `770.13 ± 2.71` (`100.0%` / `100.0%`) | `8.27` | `774.00 ± 1.41` (`100.0%` / `100.0%`) |
| GPU `myoElbowPose1D6MRandom-v0` | `737,280` | `16.71` | `769.76 ± 2.84` (`100.0%` / `100.0%`) | `11.75` | `773.44 ± 1.10` (`100.0%` / `100.0%`) |
| GPU `myoElbowPose1D6MRandom-v0` | `983,040` | `22.16` | `769.04 ± 1.96` (`100.0%` / `100.0%`) | `15.25` | `773.35 ± 1.59` (`100.0%` / `100.0%`) |
| GPU `myoMimic-v0` | `491,520` | `100.77` | `4.36 ± 0.31` (`0.0%` / `0.0%`) | `108.33` | `6.59 ± 0.35` (`0.0%` / `0.0%`) |
| GPU `myoMimic-v0` | `983,040` | `201.36` | `5.10 ± 0.03` (`0.0%` / `0.0%`) | `217.01` | `7.30 ± 0.48` (`0.0%` / `0.0%`) |
| GPU `myoMimic-v0` | `1,474,560` | `302.56` | `4.95 ± 0.27` (`0.0%` / `0.0%`) | `325.24` | `7.70 ± 0.64` (`0.0%` / `0.0%`) |
| GPU `myoMimic-v0` | `1,966,080` | `403.83` | `4.82 ± 0.08` (`0.0%` / `0.0%`) | `432.95` | `7.89 ± 0.51` (`0.0%` / `0.0%`) |

### Compute (3 seeds each)

- **CPU** (12 runs per method, `1,769,472` env steps per method): SAC `6.3 h` (`22,777.4 s`) of training time, PPO (`sb3`, `1` env) `40.3 min` (`2,416.2 s`).
- **GPU `mjlab`** (24 runs per method, `42,024,960` env steps per method on 1× RTX 5090): SAC `69.0 min` (`4,137.2 s`, `1.15` GPU-hours), PPO (`rsl_rl`) `50.3 min` (`3,020.7 s`, `0.84` GPU-hours).

### Stepping while updating (`--overlap`)

`--overlap` steps the environments while the updates of the same step run in a second thread, on a second CUDA stream (`training/common`'s `OverlappedUpdates`; on by default on CUDA, `--no-overlap` turns it off; CPU runs step and update in turn). What changes in the learning: the updates sample the buffer as it was before the step, so a new transition is first used one step later, and they draw their random numbers (batch indices and policy noise) from their own generator, seeded with `--seed`. The policy that acts is the same. The first updates, which compile, run alone. Milliseconds per vector step with `--compile`, RTX 5090, `mjlab` (steady state, from runs of 100 and 300 steps):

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

    # 2. Canonical four tasks, CPU (4 threads per run) then GPU
    OMP_NUM_THREADS=4 python training/sac/scripts/benchmark_ppo.py --method "$method" --backend cpu --env-id myoElbowPose1D6MRandom-v0 --num-envs "$cpu_envs" --env-steps 196608 --eval-every-steps 49152 --batch-size 256 --buffer-size 4096 --num-updates 2 --eval-episodes 20 --seed "$seed"
    OMP_NUM_THREADS=4 python training/sac/scripts/benchmark_ppo.py --method "$method" --backend cpu --env-id myoChallengeRelocateP1-v0 --num-envs "$cpu_envs" --env-steps 196608 --eval-every-steps 49152 --batch-size 256 --buffer-size 2048 --num-updates 2 --eval-episodes 16 --seed "$seed"
    OMP_NUM_THREADS=4 python training/sac/scripts/benchmark_ppo.py --method "$method" --backend cpu --env-id myoFullBodyDirectional-v0 --num-envs "$cpu_envs" --env-steps 98304 --eval-every-steps 24576 --batch-size 256 --buffer-size 2048 --num-updates 2 --eval-episodes 12 --seed "$seed"
    OMP_NUM_THREADS=4 python training/sac/scripts/benchmark_ppo.py --method "$method" --backend cpu --env-id myoMimic-v0 --num-envs "$cpu_envs" --env-steps 98304 --eval-every-steps 24576 --batch-size 256 --buffer-size 2048 --num-updates 2 --eval-episodes 10 --seed "$seed"
    python training/sac/scripts/benchmark_ppo.py --method "$method" --backend mjlab --env-id myoElbowPose1D6MRandom-v0 --num-envs 512 --env-steps 983040 --eval-every-steps 245760 --batch-size 2048 --buffer-size 2048 --num-updates 2 --compile --eval-episodes 20 --seed "$seed"
    python training/sac/scripts/benchmark_ppo.py --method "$method" --backend mjlab --env-id myoMimic-v0 --num-envs 256 --env-steps 1966080 --eval-every-steps 491520 --batch-size 2048 --buffer-size 1024 --num-updates 2 --compile --eval-episodes 14 --seed "$seed"
  done
done
myosuite-training-bench table logs/sac_bench
```

> **Merge gates & artifact status (`training-guidelines.md`):**
> 1. `myoChallengeRelocateP1-v0` and `myoFullBodyDirectional-v0` have no `mjlab` twin registered on `dev`, so GPU results cover the canonical tasks with registered `mjlab` twins plus 6 multi-DoF `mjlab` tasks (`39–354` muscles), while CPU training and evaluation cover all four canonical tasks.
> 2. Per [`AGENTS.md`](../../AGENTS.md) (*Model weights*), no `.pt` or `.onnx` weight files are committed to git. Checkpoints and evaluation logs require pinning to a `MyoHub` Hugging Face repository revision before final merge out of Draft.

## Tests

```bash
pytest training/sac/tests -v
```
