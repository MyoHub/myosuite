# Release checklist: MyoSuite with the bodies of myo_sim 0.3

This branch (`myosim_v1_experimental`) runs MyoSuite 3.2 tasks on the bodies of `myo_sim` 0.3. They have other
joints and muscles, and their own muscle model: De Groote-Fregly curves, elastic tendons for part of the muscles. The main
3.2.0 release stays on `myo_sim` 0.2.

## Rules

- **The new muscle model is only for bodies of `myo_sim` 0.3 and later.** `myo_sim.load_spec` adds its parameters (records)
  to the actuators, and the code below only acts on actuators with records. Bodies of `myo_sim` 0.2 have none and keep MuJoCo's
  muscles, bit for bit.
- **MyoChallenge uses the original bodies.** All 21 base tasks and their muscle condition variants require `myo-sim==0.2.5`. This includes OSL running, both Baoding tasks with the `-v1` suffix and both full body ChaseTag tasks. Install this MyoSuite checkout in a separate Python environment with `python -m pip install . "myo-sim==0.2.5"`. The model releases share the `myo_sim` import name.
- **A body of `myo_sim` 0.3 never runs on MuJoCo's muscles by accident.** `make_env` (CPU) and every mjlab simulation
  raise if its records are missing, which happens when a body is loaded from an XML file. The elbow and finger models in this preview retain MuJoCo's muscles.
- **Tasks on the hand of `myo_sim` 0.2 raise too** when `myo_sim` 0.3 is installed.
- **Bodies come from `myo_sim.load_spec`** (a `model_recipe`), not from XML files.
- **Nothing depends on the joint order of one body.** Start poses, targets and motion clips are matched by joint name, or come
  from `myo_sim.add_posture_keyframes`. A list of numbers in the order of the old body is accepted by MuJoCo without an error
  if it is too short, and then puts the new body in an impossible pose.

## Code for the new muscles

Plain `mj_step` does not know the new muscles. Anything that simulates such a body needs this code, and the release has to
include it for the CPU as well as for the GPU.

| Where | What | State |
|---|---|---|
| CPU envs (`MyoGymnasiumEnv`) | `myosuite/physics/compliant_plant.py` steps, resets and forwards through `myo_sim.compliant`. A `reset` override ends with `_refresh_physics_after_reset()`, not `mj_forward` | in this branch |
| mjlab | `compliant_hook.py` installs `myo_sim.warp` in every simulation | in this branch, needs `install_plant` of `myo_sim` |
| Two-player ChaseTag (`multi_agent_modular_env.py`), clip tracking (`mimic/clip_env.py`) | have their own step loops, which use the same code | in this branch |
| Computed muscle control, static optimization, muscle uncertainty (`myosuite/biomechanics`) | call MuJoCo's muscle functions, so they raise for bodies with records | support for the new muscles is **to do** |
| Scripts and notebooks | step with `env.step`, or with `CpuPhysics` of `myosuite.physics.compliant_plant` outside an env. A test lists the files that may call `mj_step` themselves | in this branch |

## Tasks

State of the 78 base envs (CPU, without the `myoFati` / `myoSarc` / `myoReaf` variants) with `myo_sim` 0.3 installed:

| Envs | State |
|---|---|
| MyoChallenge (21) | `make_env` requires `myo-sim==0.2.5`. mjlab registers the Challenge twins with that provider. |
| Arm reach (2), leg walk, stand, terrain and directional (8) | run on the new muscles |
| Motion tracking `myoMimic-v0` (1) | runs with a synthetic clip fitted to the new body in `test_env_smoke_03.py` |
| Hand pose, reach and reorient (18) | raise: the body is not composed by `load_spec` yet |
| Torso pose (2) | joint and site names changed (#986) |
| Motor finger (4), finger (4), elbow (6) | unchanged, on MuJoCo's muscles |
| Key turn, object hold, pen twirl (6) | raise: they run on the hand of `myo_sim` 0.2, which MyoSuite bundles |
| MuscleMimic bodies (6) | unchanged, the body comes from `musclemimic_models` |

- [ ] Move hand and torso tasks to `load_spec` using `ModelBuilder.from_myo_sim` (#986).
- [x] Leg tasks (`Walk`, `Stand`, `Hilly`/`Rough`/`Stair` terrain, `Directional` forward/backward/random): body from `load_spec("myolegs")` (`myolegs_v1` / `myolegs_terrain_v1`) on both CPU and `mjlab` twins, with 1,000-step smoke, `Sarc`/`Fati`/`Reaf` checks, and twin parity in `myosuite/tests/test_env_smoke_03.py`.
- [ ] Register the tasks on the new bodies as `-v1`. `-v0` stays the task on `myo_sim` 0.2.
- [ ] New versions of the six basic hand tasks on `load_spec("myohand_r")`.

## Baselines

The published baselines were trained on the bodies of `myo_sim` 0.2. From the first day of this release they have to be
marked as outdated for the new bodies (`docs/baseline_checkpoints.md`, and a warning when one is downloaded).

- MyoChallenge policies require their original bodies from `myo-sim==0.2.5`.
- The new leg, hand, arm, torso and full body models change observation and action sizes.
- The motor finger, finger and elbow tasks and the MuscleMimic bodies retain their original physics in this preview.
- **They cannot be used by accident** for key turn, object hold and pen twirl. Observations and actions have
  the same sizes, so the old policies would load, but these tasks raise until they move to the new hand.

- [x] Warning when a published baseline is downloaded with `myo_sim` 0.3 installed
- [x] Note in `docs/baseline_checkpoints.md`
- [ ] New baselines for the `-v1` tasks. They do not all have to exist on the day of the release. A task without one has to say so
      in the table, and `find_checkpoint` must not offer the `-v0` policy for it.
- [ ] Note on the model card of the Hugging Face repository
