# Repository Map

> **Source of truth priority:** code and tests → [AGENTS.md](https://github.com/MyoHub/myosuite/blob/dev/AGENTS.md) → this guide.

## Package Boundaries

`myosuite/tests/test_package_boundaries.py` checks the imports between the subpackages of `myosuite/`, and
`myosuite/tests/test_package_discovery.py` checks that the wheel ships exactly these subpackages (never `tests/`).
Runtime modules in `myosuite/` must not import `training`, `tools`, `scripts` or `myosuite.tests`.

| Subpackage | May import (`myosuite.*`, at runtime) |
|---|---|
| `core/` | `core`, `physics` |
| `physics/` | `physics` |
| `scenes/` | `core`, `scenes` (aliases only) |
| `terms/` | `core`, `physics`, `terms` (aliases, the catalog and the ChaseTag terms) |
| `biomechanics/` | `core`, `physics`, `biomechanics` |
| `integrations/` | `core`, `terms`, `physics`, `biomechanics`, `utils`, `integrations` |
| `envs/` | `core`, `terms`, `physics`, `biomechanics`, `integrations`, `utils`, `envs` |
| `viz/` | `core`, `physics`, `biomechanics`, `envs`, `viz` |
| `logger/` | `core`, `physics`, `logger` |
| `utils/` | `core`, `terms`, `physics`, `biomechanics`, `envs`, `viz`, `utils` |

Every subpackage may also import the package root (`myosuite/__init__.py`, `version.py`). Imports inside
`if TYPE_CHECKING:` blocks are not counted. The imports that break these rules today are listed in
`_LEGACY_CROSS_IMPORTS` in the test, one entry per importing file and imported module. Don't add to that list: a
new import has to follow the table, and an entry whose import is gone must be removed, so a fixed import cannot
come back. The table still has cycles (for example `envs` -> `utils` -> `envs`); it records today's layering rather
than a strict hierarchy.

Modules that moved keep an alias at their old path (`myosuite/terms/*`, `myosuite/scenes/*`,
`myosuite/utils/{spec_processing,mujoco_geom_utils,mujoco_joint_utils,asset_path_resolver,colored_noise}.py`, the
policy modules in `myosuite/utils/` and `myosuite/integrations/musclemimic/{actor_tree,fullbody_checkpoint_io}.py`):
the old module name is the same module object as the new one, so old imports and monkeypatching keep working.
Code inside `myosuite/` imports the new paths; the test lists the aliases in `_COMPATIBILITY_MODULE_SHIMS` and
rejects runtime imports of them. Don't add code to an alias module.

`core/policies/` loads policies for `envs/`, `integrations/` and `viz/`, so it sits in `core/`. Two of its
functions need MuscleMimic code from `integrations/` (the model version in `write_manifest`, the Orbax reader in
`export_orbax_to_onnx`); they import it inside the function, and the test lists them in `_LAZY_UPWARD_IMPORTS`. `mjlab_experiment` registers the
mjlab twins through `core.registry.register_mjlab_twins()`, the same call `make_env` uses.

## Top-Level

```
myosuite/          # core package (see below)
docs/source/       # Sphinx documentation (quickstarts, environment reference, API)
docs/source/developer/         # this developer wiki
scripts/           # evaluation and rendering CLIs (eval_mjlab_policy, render_blender), parity baselines; train_mjlab/train_sb3 forward to training/ppo (deprecated)
training/          # self-contained training projects with their own pyproject.toml, outside the package (ppo/ = the myosuite-ppo SB3 and mjlab trainers, chasetag_teacher/, dynsyn/, supermimic/); see training-guidelines.md
tutorials/         # notebooks (1.x-5.x) and their companion files in files/X.Y/
tools/             # standalone data/perception CLIs with isolated dependencies (instanthmr/)
.github/           # CI and release workflows
```

## `myosuite/` Structure

| Directory | Contents |
|---|---|
| `core/` | Registry and `make_env`, config dataclasses (`EnvConfig`, `TaskConfig`), model builder/recipes, muscle conditions |
| `core/builder/` | Scene and MJCF/spec assembly helpers: `scene_library.py` (`SCENES`, `SceneSpec`), `scene_builder.py`, `model_editor.py`, `spec_processing.py`, `mujoco_geom_utils.py`, `mujoco_joint_utils.py`, `asset_path_resolver.py` |
| `core/policies/` | Runtime policy loading: `checkpoint_utils.py` (`load_policy`, `find_checkpoint`), `rslrl_policy.py`, `onnx_checkpoint.py`, `onnxruntime_utils.py` (`OnnxActorSession`), `export_onnx.py` (`myosuite-export-onnx`), `checkpoint_manifest.py`, `deployment_manifest.py`, `checkpoint_ref.py`, `actor_tree.py`, and `action_map.py` (action maps such as DynSyn: policy actions -> per-muscle actions, CPU wrapper, checkpoint reading) |
| `core/terms/` | Backend-agnostic pure term functions (obs, reward, action, event, termination, mimic, waypoint, multiplayer heading) |
| `terms/` | Aliases of the moved term modules, the `myosuite-terms` catalog (`catalog.py`) and the ChaseTag VS terms (`multiplayer/chase_tag_vs_*.py`) |
| `physics/` | Model-level runtime math — quaternions, fatigue, joint couplings, min-jerk, colored noise. No backend imports. |
| `biomechanics/` | Musculoskeletal analysis of motions (inverse kinematics and dynamics, static optimization, CMC, OpenSim motions). NumPy / SciPy / MuJoCo only. |
| `envs/` | `gymnasium_env.py` (CPU base), `modular_env.py` and `multi_agent_modular_env.py` (data-driven envs), `wrappers.py` and `muscle_stages.py` (muscle noise / fatigue / reafferentation / sarcopenia as wrappers) |
| `envs/myo/tasks/` | Task definitions organized by collection (`basic/`, `challenge/`, `mimic/`) |
| `envs/myo/backends/` | `mjx/` (JAX) and `mjlab/` (Warp) execution backends |
| `envs/myo/myoedits/` | The registered edit variants (the model-editing helpers are in `core/builder/model_editor.py`) |
| `utils/` | Generic helpers — dict, xml, path, tensor, plotting, `env_check.py` (the single-env check shared by `TestEnvs` and the wheel smoke test). No domain math. The policy modules are aliases of `core/policies/` |
| `viz/` | Rendering and visualization; `blender_render.py` (USD export and Blender studio scene), `muscle_tubes.py` (volumetric muscle geometry) and `skin.py` (`.skn` body skin; bundled skin in `assets/`) |
| `integrations/` | Third-party adapters only (musclemimic, capture); task-specific scenes, controllers and observations live with their task |
| `logger/` | Rollout logging / grouped datasets |
| `scenes/` | Aliases of `core/builder/scene_library.py` and `scene_builder.py` |
| `tests/` | Test suites (tiers 1–3, see pyproject markers); `tests/benchmarks/` holds the throughput benchmarks. Not shipped in built wheels; `.github/smoke_wheel.py` checks an installed wheel instead |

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
│   ├── tasks/            # twins of the CPU envs, built from the CPU registration:
│   │                     #   cpu_reference.py, registration.py, pose/ reach/ leg/ waypoint/
│   │                     #   mimic_tracking/ (myoMimic-v0), mdp/ (terms, MyoAction)
│   ├── register_mjlab_*.py   # special-purpose tasks (Table Tennis, ChaseTag, Mimic)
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
| Add/change a term function | `myosuite/core/terms/base_*.py` |
| Add/change biomechanics math | `myosuite/physics/` |
| Analyse a motion (IK, ID, static optimization, CMC), retarget motion data (SMPL+H, InstantHMR), muscle effort of rollouts | `myosuite/biomechanics/`, `tools/instanthmr/` |
| Add a CPU env (MyoGymnasiumEnv) | `envs/myo/tasks/basic/<effector>/` or `challenge/` |
| Add the matched mjlab GPU task | `envs/myo/backends/mjlab/tasks/<family>/` (twins of CPU envs), `register_mjlab_*.py` (special tasks) |
| Muscle noise, fatigue, reafferentation, sarcopenia | `envs/wrappers.py`, `envs/muscle_stages.py`; on mjlab `backends/mjlab/tasks/mdp/actions.py` |
| Load or export a trained policy (SB3, RSL-RL, ONNX) | `core/policies/checkpoint_utils.py`, `core/policies/export_onnx.py` |
| Play a checkpoint trained through an action map (DynSyn) | `core/policies/action_map.py`; on mjlab `backends/mjlab/tasks/mdp/action_map.py`; training in `training/dynsyn/` |
| `make_env` / `EnvConfig` (one entry point for both backends) | `core/registry.py`, `core/config.py`; `utils/feature_cli.py` for the `--feature` flags |
| Data-driven `TaskConfig` route (experimental) | `envs/myo/tasks/basic/specs/` + [adding-a-new-task.md](adding-a-new-task.md) |
| Change the CPU step/reset loop | `myosuite/envs/gymnasium_env.py` |

## Naming Conventions

- No `myo_` prefix inside `myosuite/` — redundant within the package.
- Effector directories: anatomical nouns (`arm/`, `hand/`, `leg/`, `torso/`).
- Env **IDs** keep their public `-v0`/`-v1` suffix (Gymnasium convention, part of
  the public API). Some existing env **classes** also carry a `V0` suffix
  (`ReachEnvV0`) for historical reasons; new CPU env classes need not.
