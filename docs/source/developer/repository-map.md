# Repository Map

> **Source of truth priority:** code and tests → [AGENTS.md](https://github.com/MyoHub/myosuite/blob/dev/AGENTS.md) → this guide.

## Top-Level

```
myosuite/          # core package (see below)
docs/source/       # Sphinx documentation for users (quickstarts, environment reference, API)
docs/source/advanced/          # user guides to advanced features
docs/source/experimental/      # user guides to experimental features
docs/source/developer/         # this guide: how to build and maintain MyoSuite
scripts/           # training, evaluation and rendering CLIs (train_mjlab, train_sb3, eval_mjlab_policy, render_blender), parity baselines
training/          # self-contained training projects with their own pyproject.toml, outside the package (chasetag_teacher/, dynsyn/, sac/, supermimic/; shared off-policy code in common/); see training-guidelines.md
tutorials/         # notebooks (1.x-5.x) and their companion files in files/X.Y/
.github/           # CI and release workflows
```

## `myosuite/` Structure

| Directory | Contents |
|---|---|
| `core/` | Registry and `make_env`, config dataclasses (`EnvConfig`, `TaskConfig`), model builder/recipes, muscle conditions |
| `terms/` | Backend-agnostic pure term functions (obs, reward, action, event, termination) |
| `physics/` | Model-level runtime math — quaternions, fatigue, joint couplings, min-jerk. No backend imports. |
| `biomechanics/` | Musculoskeletal analysis of motions (inverse kinematics and dynamics, static optimization, CMC, OpenSim motions). NumPy / SciPy / MuJoCo only. |
| `envs/` | `gymnasium_env.py` (CPU base), `modular_env.py` and `multi_agent_modular_env.py` (data-driven envs), `wrappers.py` and `muscle_stages.py` (muscle noise / fatigue / reafferentation / sarcopenia as wrappers) |
| `envs/myo/tasks/` | Task definitions organized by collection (`basic/`, `challenge/`, `mimic/`) |
| `envs/myo/backends/` | `mjx/` (JAX) and `mjlab/` (Warp) execution backends |
| `envs/myo/myoedits/` | Model-editing helpers and the registered edit variants |
| `utils/` | Generic helpers — dict, xml, path, tensor, onnx export, plotting. No domain math. Checkpoint playback: `rslrl_policy.py`, `checkpoint_manifest.py`, `action_map.py` (action maps such as DynSyn: policy actions -> per-muscle actions, CPU wrapper, checkpoint reading) |
| `viz/` | Rendering and visualization; `blender_render.py` (USD export and Blender studio scene), `muscle_tubes.py` (volumetric muscle geometry) and `skin.py` (`.skn` body skin; bundled skin in `assets/`) |
| `integrations/` | Third-party adapters only (musclemimic, capture); task-specific scenes, controllers and observations live with their task |
| `logger/` | Rollout logging / grouped datasets |
| `scenes/` | Scene assembly helpers |
| `tests/` | Test suites (tiers 1–3, see pyproject markers); `tests/benchmarks/` holds the throughput benchmarks |

## Task Layout (as it exists)

```
envs/myo/tasks/          # CPU implementations (MyoGymnasiumEnv)
├── basic/
│   ├── __init__.py         # registers basic CPU envs via registry.register_env
│   ├── muscle_mixin.py     # runs the muscle-command stages (noise, fatigue, ...) for the basic envs
│   ├── arm/ hand/ leg/ torso/ full_body/   # MyoGymnasiumEnv subclasses: pose.py, reach.py, ...
│   └── specs/, leg/specs/  # TaskConfig data-driven references (elbow pose, leg directional → cpu + mjx)
├── challenge/              # chasetag, relocate, reorient, soccer, tabletennis, ...
└── mimic/                  # MuscleMimic CPU tasks; tracking/ = myoMimic-v0 (task cfg, models, motion lib, metrics)

envs/myo/backends/       # GPU implementations (same env_id as the CPU task)
├── mjlab/                # MuJoCo-Warp ManagerBasedRlEnvCfg (supported)
│   ├── tasks/            # one folder per task family; new tasks go here
│   │                     #   cpu_reference.py, registration.py, pose/ reach/ leg/ waypoint/
│   │                     #   mimic_tracking/ (myoMimic-v0), mdp/ (terms, MyoAction)
│   ├── register_mjlab_tasks.py, register_mjlab_tabletennis.py, mimic_mjlab_env.py
│   │                     # existing files of ChaseTag, Table Tennis and MuscleMimic
│   └── configs/, mjlab_task_builder.py   # shared config and TaskConfig builders
└── mjx/                  # JAX/brax env classes (experimental; not guaranteed long-term)
```

A task family has **one CPU home** (`envs/myo/tasks/<collection>/<family>/`) and **one mjlab home**
(`envs/myo/backends/mjlab/tasks/<family>/`), sharing one `env_id` and the cross-backend contract — see
[engineering-standards.md](engineering-standards.md). Do not add new task collections, new `register_mjlab_*.py`
files, or a separate mjlab task list alongside `mjlab.tasks.registry` (`list_mjlab_tasks()` reads the registry
directly, and registration failures must raise rather than warn). Tasks hand-write the CPU `MyoGymnasiumEnv`; the
mjlab twin of the basic envs is built from the CPU registration (`backends/mjlab/tasks/cpu_reference.py`), so
parameters live in one place. (An experimental `TaskConfig` route can instead generate a data-driven CPU env
plus an MJX backend from one dataclass — the elbow pose and leg directional references; MJX is not
guaranteed long-term.)

## Navigation

| Goal | Go to |
|---|---|
| Add/change CPU env registration | `myosuite/core/registry.py` + the suite `__init__.py` |
| Add/change model composition | `myosuite/core/model_builder.py`, `model_recipes.py` |
| Add/change a term function | `myosuite/terms/base_*.py` |
| Add/change shared numerical helpers (quaternions, fatigue, joint couplings) | `myosuite/physics/` |
| Analyse a motion (IK, ID, static optimization, CMC), retarget motion data (SMPL+H), muscle effort of rollouts | `myosuite/biomechanics/` |
| Add a CPU env (MyoGymnasiumEnv) | `envs/myo/tasks/basic/<effector>/` or `challenge/` |
| Add the matched mjlab GPU task | `envs/myo/backends/mjlab/tasks/<family>/` |
| Muscle noise, fatigue, reafferentation, sarcopenia | `envs/wrappers.py`, `envs/muscle_stages.py`; on mjlab `backends/mjlab/tasks/mdp/actions.py` |
| Play a checkpoint trained through an action map (DynSyn) | `utils/action_map.py`; on mjlab `backends/mjlab/tasks/mdp/action_map.py`; training in `training/dynsyn/` |
| `make_env` / `EnvConfig` (one entry point for both backends) | `core/registry.py`, `core/config.py`; `utils/feature_cli.py` for the `--feature` flags |
| Data-driven `TaskConfig` route (experimental) | `envs/myo/tasks/basic/specs/` + [adding-a-new-task.md](adding-a-new-task.md) |
| Change the CPU step/reset loop | `myosuite/envs/gymnasium_env.py` |

## Naming Conventions

- No `myo_` prefix inside `myosuite/` — redundant within the package.
- Effector directories: anatomical nouns (`arm/`, `hand/`, `leg/`, `torso/`).
- Env **IDs** keep their public `-v0`/`-v1` suffix (Gymnasium convention, part of
  the public API). Some existing env **classes** also carry a `V0` suffix
  (`ReachEnvV0`) for historical reasons; new CPU env classes need not.
