# RFC: Model-Agnostic Musculoskeletal Task Envs & Separating Task Contracts from Learning Recipes

## 1. Motivation & Architectural Findings

Running newer `myo_sim` compositions inside existing MyoSuite environments highlighted three couplings between **task definitions**, **musculoskeletal plant implementations**, and **RL shaping defaults**:

1. **Runtime Plant Coupling (`mj_step` vs. `myo_sim.compliant` / `myo_sim.warp`):**
   - Series-elastic De Groote–Fregly models (`KIND_DGF = 1.0`, `userdata` fiber states) and rigid DGF variants (`KIND_DGF_RIGID = 2.0`) require fiber-state equilibration at reset and per-substep tendon/fiber force evaluation on both CPU and `mjlab` Warp, while keeping `0.2.5` (`v0`) models bit-identical on stock `mj_step` / `mujoco_warp.put_model`.
2. **Kinematic & Actuator Topology Assumptions:**
   - Newer whole-body compositions include spherical `mjJNT_BALL` joints (`nq != nv`, quaternion coordinates), spatial-tendon node constraints, optional `subject_profile` scaling/parameterization, and differing joint subsets relative to legacy clips.
   - Task environments (`MimicEnv`, `WaypointEnv`, `LegWalkEnvV0`) and `mjlab` config builders (`init_state_from_model`, `MyoMuscleActivationAction`, `MotionCommand`) should introspect joint and transmission types dynamically rather than assuming scalar-only hinges.
3. **Method- & Model-Dependent Shaping Baked Into Task Environments:**
   - Locomotion reward weights tuned for welded-trunk lower-body models can trap whole-body exploration in standing local minima when combined with unnormalized per-muscle effort penalties, whereas anatomical synergy + residual action parameterization and calibrated shaping weights train cleanly across task variants.

---

## 2. Design Question: Should Task Envs Define Dense Rewards at All?

| Option | Task Env Responsibility | Reward Ownership | Pros & Trade-offs |
|---|---|---|---|
| **Option A — Pure Task Envs (`reward_mode="task_only"`)** | Scene, goal/command, observations, ground-truth `solved` (success) and `terminated` (failure), plus diagnostic `task_metrics` in `info`. | Owned entirely by the **learning method** (`(task, model, algo)` wrapper/runner). | Clean boundary: methods are compared solely on the identical `solved` / `terminated` task metric. *Trade-off:* generic `make_env(id)` baselines fail on sparse `0/1` musculoskeletal tasks without a shaping wrapper. |
| **Option B — Explicit Task Defaults + `task_only` Opt-In (Prototype on `myosim_v1_experimental`)** | Same model-invariant scene, observations, and ground-truth `solved` / `terminated` contract, **plus** `reward_mode: Literal["default", "task_only"] = "default"`. | Task registrations retain explicit reward weights; method-specific PPO / RSI presets live in `training/ppo/myosuite_ppo/presets.py`. `reward_mode="task_only"` (`TaskOnlyRewardWrapper`) strips shaping cleanly on CPU and `mjlab`. | Preserves `make_env(id)` usability and strict `training/<method>/` boundaries while giving method authors a zero-shaping `task_only` contract. |

---

## 3. Summary of Prototype on `myosim_v1_experimental`

1. **`myosuite/physics/compliant_plant.py` & `myosuite/envs/backends/mjlab/compliant_hook.py`:** Automatic `v0` vs. `v1_compliant` / `v1_rigid` detection, `prepare_spec_for_plant` (`userdata` sizing), `CpuCompliantPlant`, and `mjlab` Warp integration.
2. **Topology- & Subject-Agnostic `MimicEnv`, `WaypointEnv`, and `LegWalkEnvV0`:**
   - Supports `mjJNT_BALL` (`nq != nv`), `myo_sim.build.hand.weld_hand_fingers`, tendon node placement, and `subject_profile` propagation (`myosuite.core.body_scaling.apply_subject_profile_to_spec`) across `ModelBuilder`, recipes, CPU tasks, and `mjlab`.
   - Dynamically registers composed `myo_sim` variants present in `myo_sim._COMPOSED_MODELS`.
   - Allows cross-model clips (`motion.strict_refit_meta=False`) to default added stabilizer DoFs to `qpos0`.
3. **`myosuite/core/muscle_groups.py`, `myosuite/policies/action_map.py`, `myosuite/envs/wrappers.py`, & `training/ppo/`:**
   - `build_anatomical_synergy_map(model)` backed by `myo_sim.physics.muscle_groups`, cross-backend `SynergyResidual` `ActionMap` (`SynergyResidualActionWrapper` + `ActionMapAction`), `TaskOnlyRewardWrapper`, and PPO `TrainingRecipe` presets in `training/ppo/myosuite_ppo/presets.py`.
