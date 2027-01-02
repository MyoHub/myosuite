# Library Usage — Approved Feature Map

Use the library version. Writing a custom re-implementation of a library feature is a defect, not a style choice.

---

## mjlab

| What you need | Use | Do NOT write |
|---|---|---|
| Motor / position actuators from XML | `XmlActuatorCfg` | Custom `*ActionCfg` + `*Action` pair (muscles: see the exceptions below) |
| Observation composition | `ObservationTermCfg` + `ObservationManager` | Manual obs dicts in `__init__` |
| Reward composition | `RewardTermCfg` + `RewardManager` | Inline reward outside term functions |
| Reward for reproducing the distribution of a movement feature (experimental, optional) | `myosuite.terms.distribution_reward` with `DistributionMatchingWrapper` (CPU) or `mdp.DistributionMatchingReward` (mjlab); see [the guide](../experimental/distribution-matching-reward.md) | – |
| Reset / event logic | `EventTermCfg` + `EventManager` | Custom reset methods on env class |
| Body / tendon / actuator ID lookup | `entity.find_bodies()`, `find_tendons()`, `find_actuators()` | `id(env)` caches |
| Scene entity access | `env.scene["name"]` | Manual `mujoco.mj_name2id` per call |
| Movable prop | Separate `EntityCfg` + `write_root_state_to_sim` | Secondary freejoint in shared XML |
| Domain randomization | `EventTermCfg(func=dr.body_mass / dr.geom_friction, ...)` | Direct `data.model.body_mass[...] = x` |
| Contact detection | `ContactSensorCfg` + `sensor.data.net_forces_w` | Python loop over `data.contact.geom` |
| Root state write | `entity.write_root_state_to_sim(state_13)` | `data.qpos[i, :7] = ...` |
| Joint state write | `entity.write_joint_state_to_sim(pos, vel, joint_ids=...)` | `data.qpos[i, adr] = ...` |
| Ctrl write | `entity.write_ctrl_to_sim(ctrl, ctrl_ids=...)` | `data.ctrl[i, :] = ...` |
| Per-env task state | `ManagerTermBase` instance attribute + `reset(env_ids)` | Module-level dict keyed by `id(env)` |
| Resolve env_ids (`None` = all envs) | `from myosuite.envs.myo.backends.mjlab.mjlab_env_base import normalize_mjlab_env_ids` (mjlab's `resolve_env_ids`, with a fallback) | Local `_normalize_env_ids` helper |

See [docs/source/developer/mjlab-design-guide.md](mjlab-design-guide.md) for the full pattern reference.

---

## mujoco

| What you need | Use | Do NOT write |
|---|---|---|
| Quaternion multiply | `mujoco.mju_mulQuat` | Hand-rolled quat multiply |
| Quat → rotation matrix | `mujoco.mju_quat2Mat` | Custom Rodrigues formula |
| Contact force | `mujoco.mj_contactForce` | Manual contact struct field access |
| Body/site/joint ID | `mujoco.mj_name2id` | Hardcoded integer indices |
| Jacobian | `mujoco.mj_jacBody`, `mj_jacSite` | Manual Jacobian computation |
| Site IK / marker fitting | `myosuite.biomechanics.inverse_kinematics.solve_ik`, `myosuite.core.retargeting.retarget` | Per-task IK loops or finite-difference Jacobians |
| Muscle activations for a motion (static optimization), excitations that make a simulation track it (CMC) | `myosuite.biomechanics.static_optimization.StaticOptimizer`, `myosuite.biomechanics.computed_muscle_control.computed_muscle_control` | Optimizer loops copied from tutorials 3.3 / 3.4 |
| OpenSim `.mot` / `.sto` coordinates (free root included) as model `qpos` | `myosuite.biomechanics.opensim_motion.opensim_motion_to_qpos` | Hand-written readers and pelvis mappings in tutorials |
| OpenSim force plates (`ExternalLoads` with its `.mot`) as generalized forces | `myosuite.biomechanics.opensim_grf.opensim_grf_to_qfrc` | A loop over plates with `mujoco.mj_applyFT` |
| Coupled joints (`mjEQ_JOINT`) on their polynomials | `myo_sim.physics.joint_coupling.project_joint_couplings`, re-exported as `myosuite.physics.joint_coupling` (in place, NumPy or Torch; CPU envs: `MyoGymnasiumEnv._project_joint_couplings`); `projected_joint_couplings` (out of place, differentiable with Torch; `JointCouplings.as_torch`) | Hand-rolled `eq_data` polynomial evaluation |
| AMASS SMPL+H motion onto a body model | `myosuite.biomechanics.retarget_smplh` (one SMPL+H -> model table, `smplh_source`; `scripts/mimic/retarget_amass.py`), FK in `myosuite.biomechanics.smplh`, landmark IK on the couplings in `myosuite.biomechanics.retarget` | Another SMPL FK or IK loop, `smplx`/torch at runtime, or projecting coupled joints of clips fitted on another body |
| A model scaled to a person | `myosuite.core.body_scaling.scale_model`, `make_env(..., scales=..., total_mass=...)` (the rules live in `myo_sim.scaling`); check it with `myo_sim.check_scaled_model(model, reference)` | Editing body, geom or tendon sizes by hand |
| Muscle strength of a person or a condition | `myo_sim.physics.muscle_strength` (`scale_muscle_strength`, `scale_muscle_strength_spec`, `calibrate_muscle_strength`, `strength_factor_from_body_mass`, `peak_force`). Modules in `myosuite/biomechanics` may not import `myo_sim` directly, so they take `scale_muscle_strength` and `peak_force` from `myosuite.core.muscle_conditions`. Sarcopenia: `SarcopeniaWrapper` for an env, `ModelBuilder.apply_sarcopenia` for a new model | Edits of `actuator_gainprm` or `actuator_biasprm` by hand |
| Muscle effort of recorded rollouts (squared activations, co-contraction, saturation) | `myosuite.biomechanics.effort` (NumPy or torch, `(..., T, M)`) | Per-script effort or co-contraction formulas |

**Unified dispatcher (preferred for new code):**

```python
from myosuite.physics.quat import get_quat_ops
xp = accessor.array_module()
qm = get_quat_ops(xp)
q  = qm.mul_quat(qa, qb)   # correct backend automatically
```

Direct imports when backend is statically known:
- `from myosuite.physics import quat_math` — NumPy (CPU, init/reset)
- `from myosuite.physics import quat_math_jax` — JAX (MJX step traces)
- `from myosuite.physics import quat_math_torch` — Torch (mjlab step loop)

Never import `quat_math` (numpy) inside a Torch or JAX execution path.

---

## gymnasium

| What you need | Use | Do NOT write |
|---|---|---|
| Obs normalization | `gymnasium.wrappers.NormalizeObservation` | Custom running-mean/std wrapper |
| Episode time limit | `gymnasium.wrappers.TimeLimit` | Manual step counter |
| Action clipping | `gymnasium.wrappers.ClipAction` | Manual `np.clip` in `step()` |
| Episode statistics | `gymnasium.wrappers.RecordEpisodeStatistics` | Manual `info["episode"]` assembly |

---

## numpy / torch / scipy

| What you need | Use | Do NOT write |
|---|---|---|
| Sigmoid (torch) | `torch.sigmoid` | `1 / (1 + exp(-x))` |
| Sigmoid (numpy) | `scipy.special.expit` | `1 / (1 + np.exp(-x))` |
| Layer norm | `torch.nn.functional.layer_norm` | Manual Welford in forward pass |
| Batched distance | `xp.linalg.norm(batch, axis=-1)` | Python loop over rows |

---

## pathlib

Use `pathlib.Path` rather than `os.path`.

| Instead of | Use |
|---|---|
| `os.path.join(a, b)` | `Path(a) / b` |
| `os.path.exists(p)` | `Path(p).exists()` |
| `os.makedirs(p)` | `Path(p).mkdir(parents=True, exist_ok=True)` |
| `os.path.dirname(p)` | `Path(p).parent` |
| `glob.glob(pattern)` | `Path(dir).glob(pattern)` |

`os.environ`, `os.getpid`, `os.cpu_count` are fine — `os.path` is the banned subset.

---

## Justified Exceptions

These custom implementations exist for documented reasons — do not replace without understanding the constraint:

| File | What | Why |
|---|---|---|
| `backends/mjlab/tasks/mdp/actions.py` | `MyoAction` (muscle twins) | `XmlMuscleActuatorCfg` was removed in mjlab 1.4; the term also runs the muscle-command stages (noise, fatigue, reroute, custom) from the CPU registration |
| `backends/mjlab/mjlab_task_builder.py` | `MyoMuscleActivationAction` | The `TaskConfig` route and downstream packages (myoInteract); tendon-name mismatch in `_find_targets` |
| `physics/quat_math.py` | entire module | numpy + JAX dual-backend predating `mujoco.mju_*`; used in MJX reward terms |
| `integrations/musclemimic/running_stats.py` | `RunningMeanStd` | Must match stats embedded in `.pt` checkpoints exactly |
| `utils/colored_noise.py` | `ColoredNoiseProcess` | pink-noise-rl's buffered process on top of `colorednoise.powerlaw_psd_gaussian`: `import pink` loads stable-baselines3 and torch (seconds per env worker). Bit-identical, golden-tested |
