# Changelog

All notable changes to this project are documented in this file.

## [3.3.0] - Unreleased

### Added

* **Offsets for OpenSim motions.** `opensim_motion_to_qpos` has a new option `offsets`, which adds a constant to a
  coordinate. Motions of Rajagopal-family models (OpenCap, AddBiomechanics) need `signs={}` and
  `offsets=RAJAGOPAL2016_OFFSETS` on MyoFullBody. These models count `pro_sup_r` and `pro_sup_l` from full supination,
  MyoFullBody counts them from neutral. Without the offsets both forearms are pronated by 90 degrees too much, and no
  warning appears. The default adds nothing, so convert such motions again with the option ([#1125]).
* **The mjlab twin of `myoMimic-v0` draws its reference motion.** mjlab's viewers and the videos of
  `scripts/train_mjlab.py` show the bones of the reference body and a sphere at the reference position of each tracked
  body. To hide it, clear *Enabled* under *Debug Viz* in the browser viewer, or press R in the native viewer.
  `debug_vis=False` in `MotionCommandCfg` turns it off. Observations, rewards and resets are unchanged ([#1120]).
* **The mjlab tasks log the share of saturated muscle commands.** `Episode_Metrics/muscle_saturation` is averaged over
  muscles and steps. A command counts as saturated if its excitation is within 0.05 of 0 or 1, or if its action is
  clamped. Tasks that use the action directly as excitation count every negative action, for example the waypoint and
  ChaseTag tasks. Do not compare their values with those of the tasks with a sigmoid. Observations, actions and rewards
  are unchanged ([#1187](https://github.com/MyoHub/myosuite/pull/1187)).

### Changed

* **Python 3.11 is the oldest supported version.** Python 3.10 has reached its end of life, and the fixed releases of
  Pillow and filelock do not support it. MyoSuite now requires `Pillow>=13.0.0` and `filelock>=4.3.0`.
* **`make_env` rejects options that the env does not have.** `make_env("myoLegWalk-v0", scale=0.9)` built the nominal body
  without a message, because the option is called `scales`. Such a call now raises `TypeError` on the CPU and mjlab
  backends and lists the options of the env. An env class of your own has to declare its options in `__init__`; an option
  that it only reads from `**kwargs` is rejected. A pickled env that was built with an unknown option no longer loads.
  `make_env(env_id, seed=...)` now seeds every single-agent env. The `ModularTaskEnv` ids, `myoMimicFullbody-v0`,
  `myoMimicBimanual-v0` and `myoFullBodyDirectional-v0` ignored the seed until a reset passed one ([#1133]).
* **A motion clip in `MYOSUITE_MIMIC_CLIP` or `MIMIC_CLIP` that cannot be registered raises an error.** When the
  registration failed, 3.2.0 only logged a warning, and `make_env("myoMimicFullbody-v0", backend="mjlab")` then reported
  that the env has no mjlab twin. Now `make_env(..., backend="mjlab")` and `scripts/train_mjlab.py` stop for every env
  id, and the error names the file and the cause. This includes a valid clip when `musclemimic_models` is not installed.
  Correct the clip, install the extra `myosuite[musclemimic]` or unset the variable. Errors in the registration of
  `myoMimicBimanual-v0` are raised too ([#1136]). A path without a file is still ignored.
* **`apply_mimic_bimanual_spec_edits` compares whole joint and muscle names.** `finger_joint_tokens` and
  `finger_muscle_tokens` also accepted parts of names before. A part of a joint name now removes no joint, and no error
  appears. A part of a muscle name still removes the tendons but keeps the muscles, so the model does not compile. Pass
  whole names, for example `mcp2_flexion_r` and `mcp2_flexion_l`. The models that MyoSuite builds are unchanged ([#1144]).
* **The sarcopenia functions need a positive and finite `force_scale`.** `SarcopeniaWrapper`,
  `ModelBuilder.apply_sarcopenia`, `apply_sarcopenia_to_model`, `apply_sarcopenia_to_spec`, the event term
  `apply_sarcopenia` and the mjlab twins raise a `ValueError` for zero, a negative number, infinity and NaN.
  `ModelBuilder` raises it in `build()`. A factor of 0 removed the muscle force before. A negative factor became a
  negative peak force, which MuJoCo replaces with its automatic value. With -0.5, the muscles of
  `myoElbowPose1D6MRandom-v0` kept 0.5 % to 2 % of their active force
  ([#1171](https://github.com/MyoHub/myosuite/pull/1171)).
* **`load_policy` checks the body if the env is scaled and the checkpoint records no body.** Such a checkpoint counts as
  trained on the nominal body. If the env is scaled to a subject, `load_policy` now gives a warning, and with
  `strict=True` it raises a `ValueError`. `allow_provenance_mismatch=True` turns the error into a warning.
  `myosuite/viz/blender_render.py` loads with `strict=True`, so it refuses such a checkpoint too. Envs with the nominal
  body are not affected ([#1138](https://github.com/MyoHub/myosuite/pull/1138)).
* **Errors in the registration of the SAR tasks are raised.** `register_mimic_mjlab_tasks_with_sar` raises a
  `ValueError` if the SAR model fits neither body (64 or 354 muscles), and `register_directional_walk_sar` raises it if
  the model does not fit the full body (354 muscles). Before, they returned without a warning, and the tasks were
  missing. A second call now replaces the tasks of the first one. `myosuite-musclemimic-fullbody-eval --backend mjlab`
  stops with the error of the clip. It also loads checkpoints with the default network sizes of the mimic tasks, which
  failed before ([#1146](https://github.com/MyoHub/myosuite/pull/1146)).
* **`scripts/mimic/retarget_amass.py` fits only the `*_poses.npz` files of a folder.** It took every `.npz` file before,
  so the `shape.npz` files of AMASS counted as failed clips. List clips with other names in a `.txt` file. The exit
  status is now 1 if a clip failed. Before, it was the number of failed clips, and 256 failed clips looked like a
  success. If the workers cannot start, for example because of an unreadable body model, the script now ends and names
  the cause. Before, it started new workers without end ([#1173](https://github.com/MyoHub/myosuite/pull/1173)).
* **The projects under `training/` require MyoSuite 3.2 or newer.** `training/common` and `training/supermimic` import
  functions that 3.1.0 does not have. Install MyoSuite and the projects from the same release or the same commit
  ([#1167](https://github.com/MyoHub/myosuite/pull/1167)).
* **Unknown reset types and reward keys raise an error.** An unknown `reset_type` raises a `ValueError` that names the
  allowed values. Before, every episode started from a fixed pose. An unknown key of `weighted_reward_keys` now raises a
  `KeyError` at the first step in the CPU leg walk, leg reach and relocate envs too, which ignored it before.
  `PoseEnvV0(reset_type=None)` is refused; `"init"` gives the same fixed start. The mjlab leg walk accepts the key
  `act_mag` ([#1174](https://github.com/MyoHub/myosuite/pull/1174)).
* **`myoFullBodyDirectional-v0` is solved after one second on target.** `info["solved"]` now needs an upright body
  within 0.5 m/s of the commanded velocity on every control step of the last second, as in the leg walks. One step was
  enough before, so a falling body counted as solved. Success rates measured before cannot be compared with new ones.
  Rewards are unchanged ([#1179](https://github.com/MyoHub/myosuite/pull/1179)).
* **Code without a caller is removed.** `myosuite.logger.examine_reference` failed for every env.
  `MultiAgentTaskConfig.build_spec` is no longer called; override `build_model` instead. `walk_env_reward` has no entry
  `solved` any more. It was always `False`, so a weight for it in the mjlab leg walk had no effect, and now it raises a
  `KeyError` ([#1175](https://github.com/MyoHub/myosuite/pull/1175)).
* **The experimental MJX backend uses the fatigue class of `myo_sim`.** `CumulativeFatigue` in
  `myosuite.envs.myo.backends.mjx.fatigue_jax` is now the class of `myo_sim.physics.fatigue_jax`, which keeps its state
  on the object. Code that calls the class directly has to follow the new signatures: `compute_act(act)` returns `(MA,
  MR, MF)`, `get_effort()` takes no arguments, and `reset` takes the random key as `key=`. The config and the
  observations of `FatigueWrapper` are unchanged ([#1143]).
* **The exports of ChaseTag players check the ONNX file.** `export_canon_onnx`, `export_chasetag_onnx` and
  `export_fbvs_onnx` compare the exported file with the PyTorch policy. They need `onnxruntime` for this. If the outputs
  differ, they raise `RuntimeError` and keep the previous file. `export_fbvs_onnx(..., verify=False)` skips the check.
  The other two functions have no such option. All three delete an old `<name>.policy_spec.json` next to the exported
  file, because it describes the replaced policy ([#1169]).

### Fixed

* **A second motion clip replaces the first one on mjlab again.** In 3.2.0, a second call of
  `bootstrap_myosuite_mjlab_registry(clip_path=...)` in the same process raised `Task 'myoMimicFullbody-v0' is already
  registered`, and the envs kept the first clip. This worked in 3.1.0. With 3.2.0, start a new process for each clip
  ([#1136]).
* **`myoMimic-v0` no longer reports a success rate of 0 % for every policy.** The CPU env has no success criterion for a
  step, but it set `solved = False` on every step. `info` has no `solved` entry now, so read it with
  `info.get("solved")`. For such an env, `score_policy` gives `None` for both success rates, `env.evaluate_success`
  returns `None`, and `scripts/train_sb3.py`, `scripts/render_sb3_solutions.py` and `examine_env` print `n/a`. Use the
  tracking metrics instead, for example `tracked_to_end`. Observations, rewards and terminations are unchanged
  ([#1137]).
* **Motions of Rajagopal's model move the elbows of MyoFullBody.** `opensim_motion_to_qpos` now uses
  `FULLBODY_NAME_ALIASES`, so the column `elbow_flex_r` of a motion file drives the joint `elbow_flexion_r`. The elbows
  stayed straight before. Convert motions of OpenCap and AddBiomechanics again. A file that names a joint in both ways
  raises a `ValueError` ([#1176](https://github.com/MyoHub/myosuite/pull/1176)).
* **MuscleMimic clips and `SharedModelStateBridge` work on a body with fingers.** `FULLBODY_NAME_ALIASES` lacked 31
  muscles of the left hand and four joints of the right hand, so both failed with `disable_fingers=False`
  ([#1176](https://github.com/MyoHub/myosuite/pull/1176)).
* **The muscle inputs of SuperMimic agree with MuJoCo.** `training/supermimic` computed the tendon wraps in float32. In
  148 of 1,332 frames of six walks, a tendon length was wrong by more than 1 mm, and by 115 mm at most. The wraps are
  now solved in float64, and the largest error is 0.01 mm. A policy that was trained before gets corrected inputs in
  such frames. This includes the published `supermimic/tracker_myofullbody_kit_30min.pt`, whose success rates were
  measured with the old lengths ([#1182](https://github.com/MyoHub/myosuite/pull/1182)).
* **Parallel builds of the MyoTorso bimanual model no longer fail.** `build_myotorso_bimanual_mimic_spec` wrote two
  files with fixed names into the installed `musclemimic_models`. Processes that built the model at the same time read
  incomplete files and stopped with `XML Error`. The function now builds the model in memory
  ([#1149](https://github.com/MyoHub/myosuite/pull/1149)).
* **The recipes `bimanual_arm` and `walk_standard` build.** `build_from_recipe` always failed for both. `bimanual_arm`
  is now the model `myoarms` of `myo_sim`. `walk_standard` has two legs, and the right one has the prosthesis. The error
  for an unknown fragment names the known fragments and the installed version of `myo_sim`. Errors in the model builders
  of `myo_sim` are raised ([#1184](https://github.com/MyoHub/myosuite/pull/1184)).
* **The mjlab twin of the table tennis env keeps the action of the policy.** `last_action(env, "ctrl")` returned the
  action after the clamp to [-1, 1], so the action of a saturated policy seemed to stay within the range. An observation
  term of your own that reads it can now leave the range. The registered observations, controls and rewards are
  unchanged ([#1177](https://github.com/MyoHub/myosuite/pull/1177)).
* **`make_env(env_id, scales=0.9)` explains the argument.** It raises a `TypeError` that names the accepted types.
  Before, it raised `AttributeError: 'float' object has no attribute 'items'`
  ([#1178](https://github.com/MyoHub/myosuite/pull/1178)).
* **`retarget` reads `.trc` files with more rows than `NumFrames`.** It uses all rows and gives a warning. Before, it
  raised an error. caliscope 0.13.0 writes such files ([#1200](https://github.com/MyoHub/myosuite/pull/1200)).
* **No foot starts inside the terrain in ChaseTag phase 2.** The reset flattened only the terrain patch under the root
  of the agent, and a foot could start up to 7.5 cm deep in the next patch. It now flattens every patch that a foot
  reaches. This changes the terrain at the start of about 15 % of the episodes of `myoChallengeChaseTagP2-v0`,
  `myoChallengeChaseTagP2eval-v0` and their `myoSarc`/`myoFati` variants, so scores can differ
  ([#1180](https://github.com/MyoHub/myosuite/pull/1180)).
* **The leg scene of ChaseTagVs has one colliding ground.** `build_chase_tag_vs_model` kept the floor and the flat
  height field of both host models, so a foot stood on up to five surfaces at the same height. The ground is softer now.
  No registered env uses this scene ([#1181](https://github.com/MyoHub/myosuite/pull/1181)).
* **The experimental MJX leg walk has one ground.** `MjxWalkEnv` left the height field 5 mm below the floor in place,
  and it carried 22 % of the ground force with random muscle controls. Policies trained in this env before can score
  differently ([#1197](https://github.com/MyoHub/myosuite/pull/1197)).
* **SMPL-H fits start on the pelvis of the first frame.** In 3.1.0 and 3.2.0, `SMPLHSource` left out the root rotation
  of the calibration pose, so on MyoFullBody each fit started with the pelvis turned by 90 degrees. The solver corrected
  this on a synthetic walk, where the fitted `qpos` changes by less than 1e-5 ([#1140]).

[#1120]: https://github.com/MyoHub/myosuite/pull/1120
[#1125]: https://github.com/MyoHub/myosuite/pull/1125
[#1133]: https://github.com/MyoHub/myosuite/pull/1133
[#1136]: https://github.com/MyoHub/myosuite/pull/1136
[#1137]: https://github.com/MyoHub/myosuite/pull/1137
[#1140]: https://github.com/MyoHub/myosuite/pull/1140
[#1143]: https://github.com/MyoHub/myosuite/pull/1143
[#1144]: https://github.com/MyoHub/myosuite/pull/1144
[#1169]: https://github.com/MyoHub/myosuite/pull/1169

## [3.2.0]

Release date and downloads: [v3.2.0 on GitHub](https://github.com/MyoHub/myosuite/releases/tag/v3.2.0).

Changes since **v3.1.0** (2026-11-11).

### Highlights

* **New biomechanics tools:** computed muscle control finds the muscle excitations behind a recorded motion, and inverse
  kinematics and marker retargeting turn target positions or motion capture markers into model poses.
* **Trained policies in the browser:** tutorial 1.3 exports a walking policy and runs it on a static web page.
* **Safer policy export:** ONNX exports are checked against the PyTorch policy, and checkpoints record the model they
  were trained on.
* **Mixtures of policy snapshots** can be saved, selected and evaluated.
* **More reliable tasks and scores:** many fixes to resets, observations, rewards and success rates, so results are
  comparable between runs and backends. Some of them change scores; see *Breaking changes*.

### Breaking changes

> [!WARNING]
> Some fixes change what a policy sees or how it is scored. Compare scores only between runs of the same MyoSuite version.
> Details for each environment are in `docs/baseline_checkpoints.md`.
>
> **Installation**
> * MuJoCo 3.11 or newer is required, and GPU training needs mjlab 1.6. Intel Macs are no longer supported ([#928]).
>
> **Policy re-training required**
> * `myoLegWalk-v0` and the rough, hilly and stairs walks: the centre-of-mass velocity in the observation and reward was
>   wrong and is corrected. New default policies are published for the flat, rough and hilly walks.
> * `myoChallengeChaseTagP2-v0`, `myoChallengeChaseTagP2eval-v0` and `myoChallengeChaseTagFBP2-v0`: the opponent's velocity
>   in the observation is corrected.
> * SAR tasks (`myoMimicFullbody-SAR-v0`, `myoMimicBimanual-SAR-v0`, `myoFullBodyWalkSAR-v0`): actions now span the fitted
>   synergies, and `myoFullBodyWalkSAR-v0` rewards walking forwards instead of backwards.
> * Policies of the old tutorial 5.2: `MuscleMimicClipEnvV0` returns raw observations by default.
>
> **Policy re-evaluation or re-training required**
> * All walks, including the directional ones: `solved` now needs one second of continuous walking on target.
> * `myoChallengeDieReorient*` and `myoChallengeRelocate*`: rewards use the true rotation angle, and so does the success of
>   Die Reorient.
> * ChaseTag: a survived EVADE episode counts as a win again, and the two-agent env has a new training reward.
> * `myoChallengeSoccer*` and `myoChallengeBimanual-v0`: a time-out is reported as `truncated`, not `terminated`. Soccer
>   gives sparse points only for goals.
> * All `myoSarc*` tasks: the passive muscle force is reduced too, so the dynamics change.
> * ChaseTag, Soccer, OslRun, Relocate, Bimanual and Table Tennis: episodes start in slightly different poses, with coupled
>   joints on their couplings.
> * `myoMimicFullbody-v0` and `myoMimicBimanual-v0` with random targets: the targets are now reachable.
>
> **Breaking code changes**
> * Removed: the `mimic_target_low` and `mimic_target_high` arguments and `sample_mimic_target_sites`.
> * `reset_random_pose` needs a seeded `rng` ([#803]). `decode_synergies` expects values in `[-1, 1]`.
> * Errors that used to be skipped or ignored are now raised: failed task registration ([#897]), and `normalize_actions=True`
>   or an unsupported `scene` in `ModularTaskEnv`.

### Added

* **Shared off-policy training infrastructure (`training/common`):** the `myosuite-training` package holds the vector-environment adapter (CPU and `mjlab`, pre-reset terminal observations, time-outs, action bounds), n-step replay buffer and observation normalizer, seeded CPU evaluation (through `myosuite.utils.policy_utils.score_policy`, which `scripts/train_sb3.py` now shares; final-step and any-step success, `myoMimic-v0` clip tracking with policy-independent start states), ONNX/manifest export (through `myosuite.utils.export_onnx.export_policy`, now public), run checkpoints for resuming, updates that run while the environments step, and the PPO reference arm and shared command line of the four-task benchmark, so off-policy methods under `training/` share one copy (#953). It lives outside the installable package.
* **Standalone distributional Soft Actor-Critic trainer (`training/sac`):** the `myosuite-sac` package outside `myosuite/`, built on `training/common`, combines twin continuous Gaussian distributional Huber critics and Dimension-wise Entropy Modulation (adapted from FastDSAC, MIT) with hyperspherical bottleneck normalization and truncated-Zeta temporal action-noise persistence (adapted from FlashSAC, MIT). The vector env (CPU and `mjlab>=1.6`), `n`-step replay buffer, evaluation, ONNX checkpoint export and PPO reference arm come from the shared `training/common` package.
* **Computed muscle control** (`myosuite.biomechanics.computed_muscle_control`): `computed_muscle_control(model, qpos, qvel, qacc, dt)` (or `ComputedMuscleControl.reset` and `.step` per control step) finds the excitations that make a forward simulation track a motion (Thelen, Anderson & Delp 2003) with `StaticOptimizer` and its per-frame `min_activation`. Every step bounds each actuator by the activations its dynamics can reach, takes velocity-dependent forces (force-velocity, joint damping) at the velocity that delivers the desired acceleration over MuJoCo's Euler steps, inverts MuJoCo's own activation dynamics exactly (any `dyntype`, `tausmooth` included) and applies the reserves and residuals, as OpenSim does. For standing and walking the simulation has no contacts and the estimated ground reactions (`contact_forces=True`) are applied, as OpenSim applies measured ones. A 37-degree motion that the 2-dof elbow's muscles produced in simulation is tracked within 0.03 deg at 500 Hz control and 0.25 deg at 100 Hz; myoArm reaches at 100 Hz within 2.4 deg (RMS 0.19 deg); MyoLeg stands on its estimated ground reactions within 0.1 mm; retargeted KIT walks on MyoFullBody (354 muscles, 100 Hz, about 25 ms per step) within 1.5 mm at the root and 0.27 deg RMS at the joints (6-8 deg max), with the residuals that static optimization of the same clips already needs ([#644]).
* **Inverse kinematics and marker retargeting:** `myosuite.physics.inverse_kinematics.solve_ik(model, targets)` (implemented in `myosuite.biomechanics.inverse_kinematics`) returns the `qpos` that places one or more sites at target positions and/or `wxyz` orientations on any `MjModel`. It iterates the differential IK of [mink](https://github.com/kevinzakka/mink), now a core dependency: each step is a quadratic program on MuJoCo's analytic Jacobians, applied with `mj_integratePos` (ball and free joints included). Hinge and slide joints stay within `jnt_range` and equality-coupled joints stay tied; a joint that follows another through a joint equality is set by its coupling, not its range, since MyoLeg's knee couplings leave their followers' ranges. `joints=` restricts which joints move, and unreachable targets raise `IKError` (`strict=False` returns the closest pose). It replaces `qpos_from_site_pose`, which still works but emits a `DeprecationWarning`. `myosuite.core.retargeting.retarget(model, markers)` fits a `.trc` or `.c3d` file (`.c3d` needs the new `capture` extra, `ezc3d`) or marker arrays frame by frame and returns a `MotionClip`; its new `metadata` field holds the per-frame marker error and sole height. Markers named like sites need no map, NaN samples are skipped, and a free-root clip is shifted so its sole touches the ground. Tutorial 3.2 uses `solve_ik` and shows mink's realtime IK, using mink's `daqp` QP backend alongside the MyoChallenge 2025 IK demos. New tutorial 3.7 retargets a two-link arm.
* **DAQP as a second solver for static optimization:** `StaticOptimizationConfig(solver="daqp")`. Both solvers solve
  the same problem, and PIQP stays the default. DAQP finds the exact optimum. It is faster on arm, hand and leg models
  and on smooth motions; on the torso and the full body, PIQP is faster for unrelated or heavily loaded frames.
  `max_iter=None`, the new default, is each solver's own limit (PIQP: 250). `daqp` was already installed with `mink`
  and is imported only when it is selected; MyoSuite now requires 0.10 or later, because older versions could return
  wrong solutions after the first solve.
* **Subject body scaling (`make_env(scales=...)` and `scale_model`, with the rules of `myo_sim`):** `myosuite.core.body_scaling.scale_spec` and `scale_model(spec, scales, *, total_mass=None)` delegate OpenSim Scale Tool geometry, muscle-length, and mass scaling to `myo_sim.scaling` (`MyoHub/myo_sim#149`), accepting body factors, OpenSim ScaleSet / `.osim` files, or per-body point correspondences. `make_env("myoLegWalk-v0", scales=..., total_mass=...)` (or `EnvConfig.task_kwargs`) builds the identical subject model on the CPU and on mjlab; other tasks raise an error. One factor for the whole body is the supported use; different factors per segment or axis are experimental. `write_manifest` records `scales`, `total_mass`, deployment model provenance, and a path-free model digest; `check_contract` compares them (`strict=True` rejects checkpoints for another body). Skin influences (`myosuite.viz.skin`, `skin_glb`) support segment-local anisotropic scaling ([#166], [#525]).
* **Measured ground forces as generalized forces ([#1009]).** `myosuite.biomechanics.opensim_grf.opensim_grf_to_qfrc`
  turns the force plates of an OpenSim `ExternalLoads` file into `qfrc` along a motion, and `normalize_opensim_motion`
  reads the state paths that OpenSim 4 writes into `.sto` files. A loaded plate without a complete, finite point of
  application raises a `ValueError`.
* **Tutorial 1.3 runs a trained policy in the browser with [mjswan](https://github.com/ttktjmt/mjswan):** it exports the `myoLegDirectionalForward-v0` baseline to ONNX from a pinned Hugging Face revision, checks ONNX/PyTorch action parity on CPU rollouts, maps the plain muscle-excitation action term to mjswan, builds a static MuJoCo WASM + ONNX Runtime Web site and records a deployment manifest with file hashes ([#736]).
* **ONNX export:** exports are staged and committed atomically after an ONNX/PyTorch parity check (`verify_onnx_parity`, `--no-verify` to skip) and can write a `<stem>.policy_spec.json` I/O sidecar (`--policy-spec`) ([#828]). `export_recurrent_to_onnx` exports stateful GRU and LSTM policies with explicit-state inputs and checks them over multi-step playback ([#847]).
* **Deployment manifests with physical model identity:** `myosuite.utils.deployment_manifest` records a path-independent hash of the compiled model, a separate kinematic fingerprint, ordered I/O, control timing, artifact hashes and runtime versions. Checkpoint manifests (schema 2) carry this provenance and `load_policy` validates it before deserialising a checkpoint (a reviewed difference needs an explicit override that warns). ONNX exports made with `--env` write a provenance sidecar that the CPU verification checks before ONNX Runtime loads the graph, and provenance export refuses unpinned `hf://` sources ([#724], [#725], [#726]).
* **Mixtures of policy snapshots:** `myosuite.utils.policy_mixture` selects snapshots over the last part of a run and runs one per episode. `scripts/eval_mjlab_policy.py --mixture N` evaluates such a mixture; `scripts/train_sb3.py --snapshot-freq N` saves snapshots with SB3's `CheckpointCallback` to a folder that must be new or empty, and `find_vec_normalize` finds a snapshot's own normaliser.
* **`myosuite-terms` CLI:** searches the catalog of MDP terms and feature wrappers (`myosuite.terms.catalog`) so existing terms are found before new ones are written; tests check that every term module is covered ([#823]).
* **`scripts/train_sb3.py --vec-env subproc` runs each CPU env in its own process ([#1012]).** The default stays
  `dummy`.
* Configurable preprocessing workers and an opt-in validated NumPy disk cache for
  `myoMimic-v0` reference motions (`motion.workers`, `motion.cache_dir`), shared by
  CPU and mjlab. Cache keys track source contents, compiled models and preprocessing
  versions; execution settings leave task fingerprints unchanged ([#672]).
* **Site orientation and angular velocity in `EnvAccessor`:** `site_xmat(site_ids)` (rotation matrices, the site's axes as columns) and `site_ang_vel(site_ids)` (the site's body's angular velocity in the world frame, the rotational part of `cvel`, as mjlab's `site_ang_vel_w`) on the CPU, mjlab and MJX accessors, so a term can read a head's direction and turning rate.
* **`load_rslrl_policy` reads RSL-RL 3.x checkpoints and the action noise of 4.x ones ([#1010]).** Recurrent and image
  networks are refused with a clear error.
* **Reserve weights per dof in static optimization ([#1107]).** `StaticOptimizationConfig.reserve_weight` scales the cost of
  each dof's reserve. A weight of 0 leaves the reserve out of the cost, for example for a joint reaction along a
  translational dof. The default does not change results.
* **Experimental distribution-matching reward ([#950], [#951]).** `myosuite.terms.distribution_reward` rewards a policy for
  reproducing the variability of a target, given as a mean and covariance, a Gaussian mixture or samples.
  `DistributionMatchingWrapper` adds it to a CPU env and `mdp.DistributionMatchingReward` to an mjlab task. No registered
  env uses it, and no results with a task reward or human data are recorded yet. See
  `docs/source/experimental/distribution-matching-reward.md`.

### Changed

* **Static optimization solves each frame with PIQP instead of OSQP.** `piqp` (interior point, BSD-2-Clause) is a new
  core dependency. The optimization problem is unchanged. On a recorded walk a frame takes 5.5 ms instead of 57 ms on
  the full body (354 muscles) and 1.2 ms instead of 8.9 ms on myoLeg; `computed_muscle_control` and
  `static_optimization_bands` gain with it. On that walk the activations are within 4e-5 of the exact optimum (OSQP:
  1.5e-4), and a frame no longer depends on the frames solved before it. Frames that OSQP left unsolved or `solved
  inaccurate` now converge, so `static_optimization_bands` no longer stops on them. The defaults of
  `StaticOptimizationConfig` follow the new solver: `tolerance` 1e-12 (was 1e-7) and `max_iter` 250 (was 20000).
  Warnings and errors for unsolved frames name PIQP. `pip install myosuite` no longer
  installs `osqp`; tutorial 3.3 still uses it and needs `pip install osqp`.
* **MuJoCo 3.11 or newer is required ([#928]).** Before 3.11, reading a tendon wrap's `target` or `sidesite` on a copied
  `MjSpec` crashed the interpreter (google-deepmind/mujoco#3406), and every recipe spec is a copy by the time its
  `edit_fn` runs. The `mjlab` extra requires mjlab 1.6, since 1.4 and 1.5 pin MuJoCo 3.8 and 3.10. `uv.lock` moves
  from MuJoCo 3.8.1 and mjlab 1.4.0 to MuJoCo 3.11.0 and mjlab 1.6.1, which CI already installs; re-run `uv sync`.
  mink 1.3 or newer is now required on every Python version, because its MuJoCo 3.10 floor no longer conflicts with
  mjlab; below Python 3.14 the lock moves from mink 1.1.0 to 1.3.0. Intel macOS support ends with this release.
  MuJoCo 3.11 publishes macOS wheels for Apple Silicon.
* **The wheel no longer contains the tests.** `myosuite.tests` can't be imported from an installed MyoSuite; run the tests
  from a source checkout. The wheel is about 0.7 MB smaller.
* **`myoLegWalk-v0` baseline:** the 3.1 checkpoint (`model_3000.pt`) falls from the coupled-knee reset of 3.1.0 (0 % success); the `v3.1` / `v3.1.0` tags of the baselines repo now hold `model_1360.pt`, trained on 3.1.0. For 3.2, the tags `v3.2` / `v3.2.0` hold new policies for the flat, rough and hilly walks and the forward and random directional walks. The hilly-terrain baseline is evaluated with `task_kwargs={"variant": "random"}`, since the registered fixed hill is a single deterministic trajectory. See `docs/baseline_checkpoints.md` ([#744], [#745], [#963]).
* **Python 3.11 default across CI, docs and install guides ([#808]).** Workflows (`python-app.yml`, `docs.yml`,
  `pipy_release.yml`), Read the Docs and `uv` setup examples now pin to Python 3.11 instead of 3.10. Package metadata
  keeps `requires-python = ">=3.10"` (tested on Linux CI) until the MuJoCo 4 transition, and the full CI matrix adds
  Python 3.15 on Linux for the ONNX-free native CPU path.
* **Task registration fails loudly.** The registration of the challenge ChaseTag two-agent env, the mjlab twins and the mjlab table-tennis tasks used to catch any exception, warn and skip the id; an import or registration error now raises, and the mjlab task list is built from one place ([#897]).
* **Standalone MuscleMimic policy runners refresh derived state after physics steps** (local and ONNX playback run a final `mj_forward`, as the CPU envs do). Integrated state and controls are unchanged; observations, tracking scores and rendered frames now describe the current state, so standalone playback scores can differ slightly ([#712]).
* CPU `myoMimic-v0` steps share one tracking-feature computation between reward and observation within an unmodified step; outputs are unchanged ([#670]). Static optimization warm-starts same-size OSQP rebuilds from a previous solution that still satisfies the new problem ([#840]).
* **Developer wiki moved into the Sphinx docs** as the Developer Guide (`docs/source/developer/`) ([#844]).
* **Table Tennis, Bimanual, ChaseTag and Soccer steps take less time on the CPU**, with bit-identical results: 20 %
  less for Table Tennis P1, 25 % for Bimanual, 13 % and 10 % for ChaseTag P1 and P2, and 5 % for Soccer P2 (median,
  random actions, one core). Iterating `data.contact` costs 0.1 ms however few contacts there are, because `mujoco`
  ends the loop with a C++ exception; the contact labels now read `data.contact.geom`.

### Fixed

* `PerturbationWrapper.add_perturbation` raises `KeyError` for a body that the model does not have. Such a perturbation
  was skipped without a message ([#1121]).
* `scripts/eval_mjlab_policy.py` and `find_checkpoint` warn when a local checkpoint was trained on another body than the
  env has, for example a scaled subject. Before, only baselines from Hugging Face were compared ([#1126]).
* `write_manifest` records Stable-Baselines3 policies (`.zip`) and their `VecNormalize` statistics. Development versions
  of 3.2.0 left them out, so `load_policy` refused these policies. Write such a manifest again. `load_policy` also
  refuses a policy if it finds statistics that the `deployment` section of its manifest does not record ([#1152]).
* Landmark maps raise `ValueError` if their calibration or a posture prior gives a ball or free joint a single value.
  A calibrated ball joint silently kept its rest orientation, and a prior of 0 turned it by 180 degrees ([#1034]).
* **`myoMimic-v0`: `reset(seed=...)` fully determines the episode again.** The env adapts its start
  distribution across episodes (return-based start bins, 30 % of the starts before recent failures), so a
  used env's seeded reset started elsewhere than a fresh env's. A seeded reset now forgets those statistics
  and starts like a fresh instance; unseeded resets keep adapting. Training loops that pass a seed only on
  the first reset (Gymnasium and SB3 vector envs) are unchanged; evaluations that reuse one env with
  `reset(seed=...)` now draw their starts as a fresh env would ([#1000]).
* **Landmark IK and clip validation respect the limits of ball joints ([#1022]).** Rotations outside a ball joint's range
  were accepted.
* `LandmarkIK` has the exact gradient for orientation targets with an `axis_weight`. The rescaled axis turns with its
  body, which the Jacobian ignored, so near the optimum the solver rejected step after step. With 1 to 3 cm of landmark
  noise, full-body SMPL-H fits need about half the iterations; poses change by at most 1.3e-3 rad.
* The ChaseTag teacher's clip check and SuperMimic's task-contract check no longer reject a myo_sim patch release with an unchanged body. Clips carrying a kinematic fingerprint load when it matches, and SuperMimic checkpoints store the physical digest of the compiled body and ignore `model_version` only when it matches; checkpoints saved before keep the exact-version check. Clips that carry a fingerprint now also fail when it differs from the installed body under the same version ([#974]). SuperMimic checkpoints from 3.1.0 have no such digest and were trained with myo_sim 0.2.5, so loading them now needs `accept_contract_mismatch`.
* **The walk tasks observe and reward the velocity of the centre of mass.** `myoLegWalk-v0`, the rough, hilly and stairs
  walks and their `myoSarc`/`myoFati` variants computed `com_vel` as the mass-weighted mean of the linear part of
  `data.cvel` (inherited from 2.x). MuJoCo takes that part at the subtree centre of mass of the kinematic root, not at
  each body's own centre of mass, so the rotation of the segments was left out. On random-action rollouts (seed 0) the
  value was 0.20 to 0.27 m/s off the true velocity (`mj_subtreeVel`) on average and up to 1.06 m/s along the walking
  direction, and at the reset keyframe it read 1.30 m/s where the body moves at 1.76 m/s. The CPU env, the mjlab twin
  and `MjxLegWalk-v0` now use one shared term, `terms.base_obs.com_linear_velocity`. This changes the `com_vel`
  observation (2 of 403 values), `vel_reward` (by up to 0.68 of its range of 2; weight 5 in the dense reward) and
  `solved` of these ids. Dynamics, terminations and the other observations are unchanged. The parity baselines of
  `myoLegWalk-v0` and `myoLegRoughTerrainWalk-v0` are regenerated. Checkpoints trained before the fix still load but
  read a different `com_vel`; see `docs/baseline_checkpoints.md`.
* **`solved` of the walk tasks means sustained walking.** `myoLegWalk-v0`, the rough, hilly and stairs walks and their
  `myoSarc`/`myoFati` variants set `solved` on every step on which the body was upright and within 0.5 m/s of the target
  velocity. The reset keyframe already moves at about the target speed, so a zero-action episode that falls after
  about 0.2 s had 7 to 10 solved steps and `evaluate_success` (more than 5 solved steps) reported 100 % on all four
  ids, as did random actions. `solved` is now true only once that condition has held on every control step of the last
  second of the episode (`LOCOMOTION_SOLVED_WINDOW_S`, 100 control steps; shared terms `locomotion_streak` and
  `locomotion_sustained` in `terms.base_reward`), so the earliest solved step is step 100 and a fall or a step off
  target starts the count again. The per-step flag stays available as `on_target` in
  `info` and the reward dict. The mjlab twins follow: `Episode_Metrics/success` is the new flag on the last step of an
  episode and the new `Episode_Metrics/on_target` is the share of an episode's steps on target. `solved` has no reward
  weight in any registered walk config, so rewards, observations and dynamics are unchanged; what changes is every
  success rate of these ids (`evaluate_success`, `scripts/eval_mjlab_policy.py`, `scripts/train_sb3.py`,
  `--stop-on-success`, the success curves of tutorial 2.3). See `docs/baseline_checkpoints.md`.
* **`solved` of the directional walks means sustained walking too.** `myoLegDirectionalForward-v0`,
  `myoLegDirectionalBackward-v0` and `myoLegDirectionalRandom-v0` counted every step on which the body was upright
  and within 0.5 m/s of the commanded velocity, so random actions that fall after about 1 s had 15 to 69 solved steps
  and `evaluate_success` reported 100 % for the forward and backward ids. They now use the same one-second rule as
  the walks (200 control steps of 0.005 s), through the new `RewardSpec.solved_window_s` of the `TaskConfig` route
  (default 0: the per-step flag of the reward terms, unchanged for every other task). The per-step flag is `on_target`
  in `info`; the mjlab twins log `Episode_Metrics/on_target` next to the new `Episode_Metrics/success`. Rewards,
  observations and dynamics are unchanged. See `docs/baseline_checkpoints.md`.
* **ChaseTag EVADE episodes can be won again.** Since 3.1.0 `ChaseTagEnv` compared the summed `data.time` with
  `maxTime + 1e-9`. After the last step the time limit allows, that sum is 20.00000000000146 s (20 s envs) or
  10.000000000000009 s (10 s envs), so the win never fired: an evader that survived the whole episode ended with
  `solved = 0` and score 0, while one tagged at 19.9 s scored 0.995. The time limit is now counted in control steps
  (`round(maxTime / dt)`), and the last step of a survived EVADE episode terminates with `solved = 1` (reward weight
  +1000) and score 1.0, as in 3.0. This changes the returns of the ids that sample EVADE:
  `myoChallengeChaseTagP2-v0`, `myoChallengeChaseTagP2eval-v0` and their `myoSarc` / `myoFati` variants. A CHASE
  time-out is unchanged: the episode is truncated without the `lose` penalty and scores 0 with the full `maxTime`,
  on the CPU and on the mjlab twin of `myoChallengeChaseTagFBP2-v0`.
* **A diverged step is no longer scored from MuJoCo's reset state.** When `mj_step` meets a bad `qpos` / `qvel` /
  `qacc` it resets the data to `qpos0`, and the reward dict of that step was computed from the reset state. In the
  ChaseTag envs the agent and the opponent are then both at the origin, so the step paid the tag (reward +1002.8,
  `solved = 1`, score 0.9995) and `get_metrics` reported a win after 0.01 s; `myoTorsoPoseFixed-v0` reported `solved`
  with reward +8.0. From the first diverged step until the next reset, `MyoGymnasiumEnv._finalize_step` now caps the
  reward and the `sparse` score at 0 (a failure penalty of the env stays, e.g. -10 in `myoFullBodyWaypoint-v0`),
  clears `solved` and sets `lose` where the env has one (ChaseTag and RunTrack `get_metrics` then report the full
  `maxTime`). Every step's `info` has a boolean `mj_unstable`. This also covers rollouts of the unwrapped env
  (`examine_policy`). `MjInstabilityTerminationWrapper` still ends the episode, and applies the same cap and flag to
  envs whose `step` does not end in `_finalize_step`. `env.unwrapped.mj_instability_termination = False` switches
  both off. Regular steps are unchanged.
* **The two-agent env ends a diverged episode.** `ModularMultiAgentTaskEnv` (`myoChallengeChaseTagFBVs-v0`) had no
  divergence check, and `MjInstabilityTerminationWrapper` found none to call, so after MuJoCo reset a diverged
  simulation to `qpos0` the match went on from that state and could be scored as a tag. Its `step` now uses the same
  check as `MyoGymnasiumEnv` (`mj_diverged`): the diverged step deals no damage, sees no falls, pays no positive
  reward or `info["score"]` (even on the final time-limit step of an `EVADE` bout) to either agent and terminates
  both; `info["mj_unstable"]` is on every step so evaluators can record diverged bouts as void/draw, and
  `env.unwrapped.mj_instability_termination = False` switches it off.
* **ChaseTag observes the velocity the opponent moves with.** `opponent_vel` held the opponent policy's raw
  `[speed, turn rate]` command, while the opponent moves with that command capped at 2 m/s and 2 rad/s. In EVADE
  episodes the chasing opponent turns towards the agent at a rate proportional to the distance and, in
  `myoChallengeChaseTagP2eval-v0`, draws its speed from 1-5 m/s, so the observation showed e.g. `[2.83, 2.88]` while
  the opponent moved at `[2.0, 2.0]`. The observation is now the applied velocity. The cap itself stays: it was in
  place before the P2eval speed range was added and is what the MyoChallenge 2023 evaluation ran, so 75 % of the
  P2eval EVADE episodes chase at 2 m/s; the registration now says so. Observations change in the EVADE episodes of
  `myoChallengeChaseTagP2-v0`, `myoChallengeChaseTagP2eval-v0` and their `myoSarc` / `myoFati` variants; dynamics
  and rewards are unchanged.
* **`myoChallengeChaseTagFBP2-v0`: the `rel_vel` slots of `opponent_relative` hold a velocity.** On both backends
  the block subtracted the agent's world-frame root velocity (m/s) from the opponent's `[speed, turn rate, 0]`
  command, so the slots mixed m/s with rad/s and could not tell the opponent's direction of motion (e.g. `rel_vel`
  plus the agent velocity gave the command `[0.92, -1.82, 0]` for an opponent moving at `[0.44, -0.81, 0]` m/s). The
  opponent's velocity is now its world-frame displacement over the last step divided by the control step (zero after
  a reset), on the CPU env and on its mjlab twin. Observation contract change of the 537-dim FBP2 observation (3 of 537 values); no FBP2
  checkpoint is published. `rel_pos` and `dist` are unchanged (the opponent stays at its mocap height, z = 0).
* **`myoChallengeChaseTagFBVs-v0` training reward.** The chaser earned `0.5 exp(-d) + 0.01` on every step and a
  one-shot +1 for the tag, which also ends the episode: staying 0.6 m from the runner paid 0.28 per step, a
  discounted return of 28 (gamma 0.99) against 1.33 for tagging now, so the dense reward's optimum was never to tag.
  The proximity terms now pay the change of `exp(-d)` since the previous step (potential-based shaping, bounded
  by the weight over an episode), and the per-step survival reward goes to the runner only. Observations, actions,
  terminations and `info["score"]` are unchanged; policies trained on the old reward should be retrained.
* **Die Reorient and Relocate measure the rotation error as the angle between the object and the goal.** They used
  the norm of the difference of Euler angles, which jumps by up to 2 pi at the +-pi wrap and near gimbal lock and
  does not equal the rotation angle elsewhere. In `myoChallengeDieReorientP2-v0` a die 0.05 rad (3 deg) from its goal
  missed the 0.262 rad (15 deg) tolerance for 9 % of the goals, and one 0.25 rad away for 68 %; the `rot_dist` reward
  reached 8.3 for a 0.25 rad error. The `rot_dist` reward, the `sparse` score and `solved` now use the geodesic angle
  (`myosuite.terms.mimic_track.rotation_angle`, also in `obs_dict["rot_angle"]`). This changes success and rewards of
  `myoChallengeDieReorientDemo/P1/P2-v0` and the rewards of `myoChallengeRelocateP1/P2/P2eval-v0` (their `rot_th`
  is infinite), with the `myoSarc` / `myoFati` variants. The observations, including the Euler `obj_rot`,
  `goal_rot` and `rot_err`, are unchanged. The `myoChallengeRelocateP1-v0` parity baseline is regenerated (its
  observations are identical, its rewards differ by up to 0.64).
* **Soccer and Bimanual report their time limit as `truncated`.** Both ended a time-out as a task end: Soccer with
  `terminated=True` at step 1001 (its 10 s rule compared the summed `data.time`, 9.99999999999989 s after 1000 steps;
  the registered limit of 2000 steps never applied), Bimanual with `terminated=True` and `truncated=True` together at
  step 1000 (summed time 10.000000000000009 s > 10 s). Learners that bootstrap on truncation treated the time-out as
  a real end. Soccer now truncates after `max_time_sec / dt` control steps (1000), and its registered
  `max_episode_steps` is 1000; Bimanual leaves the limit to `TimeLimit`. On the time-out step `rwd_dict["done"]` is
  now false, so Soccer pays `alive` and no longer counts the time-out in `sparse` (the `points` metric) and reports
  10.0 s instead of 10.01 s. Affects `myoChallengeSoccerP1/P2-v0`, `myoChallengeBimanual-v0` and their `myoSarc` /
  `myoFati` variants; goal, fall and drop endings are unchanged.
* `myoChallengeSoccerP1/P2-v0` (and variants) sets `rwd_dict["sparse"] = float(goal_scored)` instead of `float(done)` so falls no longer award sparse points, enforces `min_agent_spawn_distance` between the root and the ball at reset, and defaults `goalkeeper_policy` to `"stationary"` when goalkeeper probabilities sum below 1.
* **`myoChallengeBimanual-v0`: the first `reset()` draws the box size, and `get_metrics` can report a success** (also
  the `myoSarc` / `myoFati` variants).
  - The first reset of every env instance skipped the box-size draw and kept the nominal box
    (`[0.036, 0.044, 0.014]`). `reset(seed=0)` therefore gave another box on a fresh instance than on a reused one
    (`[0.0383, 0.0418, 0.0150]`), with other observations once the box moves, and an evaluation that builds one env
    per episode never saw the size randomisation. The first reset now draws like every later one. This changes the
    first episode of each instance; later episodes are unchanged.
  - `get_metrics` counted a path as solved when it had more than 5 solved steps, but the env ends the episode on the
    step after the first solved one, so the score was 0 for every rollout. A path now succeeds with at least one
    solved step and a clean contact history, as in TableTennis. `rwd_dict["solved"]` is a `bool` on every step (it
    was a 1x1 array until the box came near the goal), so the per-step reward dicts of a rollout stack into a path.
* **`myoChallengeDieReorientP2-v0`: `reset(seed)` no longer depends on the previous episode** (also the `myoSarc` /
  `myoFati` variants). The die's geom positions took their sign from the current `model.geom_pos`, which holds the
  previous episode's resized die, as a ratio that is not exactly +-1. The same seed then gave geom positions that
  differed by up to 4.5e-17 between a fresh and a reused env, and the contacts grew this into different rewards from
  the second step. The sign now comes from the compiled positions, so a seeded episode is bit-identical on any
  instance. Rollouts of the Die Reorient ids change at the 1e-13 level (in Demo and P1 the die geoms now sit exactly
  at their compiled positions, up to 1e-16 away before).
* **MyoChallenge resets start with the coupled joints on their joint couplings.** The `reset` overrides of the
  ChaseTag, Soccer, OslRun, Relocate and Bimanual envs wrote keyframes and reset noise into `qpos` without the
  projection of `MyoGymnasiumEnv.reset` ([#630] had left the MyoChallenge envs as expected failures, pending
  maintainer sign-off), so MuJoCo pulled the dependent joints of the `mjEQ_JOINT` couplings back during the first
  steps. Offsets right after `reset`, and what the projection changes:
  * `myoChallengeChaseTagP1/P2/P2eval-v0`: patella rotation 0.74 rad and 3.6 rad/s off (walk keyframes 2 and 3, as in
    `myoLegWalk-v0`); largest `|qacc|` at t=0 1355 -> 391 rad/s^2 (P1). The patella moves 3.6 cm and the feet up to
    1.6 cm (tibial rotation; under 3 mm in height). P2 also drew its N(0, 0.02) reset noise on the coupled joints.
  * `myoChallengeRelocateP1/P2/P2eval-v0`: shoulder rhythm up to 0.16 rad off; largest coupling force 602 -> 5.5 and
    `|qacc|` 410 -> 115 rad/s^2 (P1). The palm starts 4.3 cm (P1) and 3.0 cm (P2, mean) from its former place, and
    the reset noise of P2 no longer moves the coupled shoulder joints (largest palm std 6 -> 2 mm).
  * `myoChallengeOslRunFixed/Random-v0`: 0.16 rad (keyframes 0-2; the patella of keyframe 0 is 5.2 cm off); the
    biological foot moves up to 1.4 cm.
  * `myoChallengeBimanual-v0` 0.034 rad (ring abduction of the prosthesis, 2.5 mm), `myoChallengeSoccerP2-v0`
    0.025 rad (reset noise on the coupled lumbar and knee joints), `myoChallengeSoccerP1-v0` 3.5e-5,
    `myoChallengeChaseTagFBP2-v0` 4.2e-4 (0.054 in velocity, 0.4 mm).

  These resets now call `MyoGymnasiumEnv._project_joint_couplings` before `mj_forward` (a no-op for the die-reorient
  and Baoding models, which have no couplings), the mjlab twin of `myoChallengeChaseTagFBP2-v0` projects in
  `reset_to_cpu_state`, and the couplings are read once per model instead of at every reset. This changes the start
  state of these ids and of their `myoFati` / `myoSarc` variants; the observation, action and reward definitions are
  unchanged, and the parity baseline of `myoChallengeRelocateP1-v0` is regenerated. Table tennis follows in the next
  entry; `myoChallengeChaseTagFBVs-v0` (the two-agent env, patella 5.2 cm off) is **not** changed and stays an
  expected failure of `test_joint_coupling.py`. See `docs/baseline_checkpoints.md`.
* **Table-tennis resets start on the joint couplings, with the paddle still in the hand.** The `default` keyframe of
  `myoChallengeTableTennisP{0,1,2}-v0` set the right shoulder rhythm (sternoclavicular, acromioclavicular, scapula and
  humerus rotations, `shoulder1_r2_r`) up to 0.59 rad and the lumbar `L3_L4_FE` 0.097 rad off their couplings, and
  projecting it as it was would have moved the grasp site 7.9 cm, off the paddle handle. The seven right-arm joints
  (`elv_angle_r` to `deviation_r`) are re-solved, by up to 0.42 rad (`shoulder_rot_r`), so that every coupled joint is
  on its polynomial while `S_grasp` keeps its pose (5e-6 m, 2e-4 rad) and the wrist stays 2 degrees inside its flexion
  limit. The paddle spawn, the 1.7 cm handle-to-grasp distance and the seven hand-paddle and arm-torso contacts are
  unchanged; the largest coupling force at t=0 falls from 928 to 190. The CPU reset and the mjlab twins
  (`TableTennisReset`, also after joint noise) now project like the other MyoChallenge envs. This changes the start
  state of these ids and of their `myoFati` / `myoSarc` variants; the observation, action and reward definitions are
  unchanged, and no parity baseline covers them.
* **Sarcopenia scales the passive muscle force too.** `apply_sarcopenia_to_model` and `apply_sarcopenia_to_spec`
  halved the active peak force `gainprm[2]` but left the passive peak force `biasprm[2]` at full strength (inherited
  from 2.x), so every `myoSarc*` id kept the passive stiffness of a healthy muscle: at a stretched pose the passive
  force ratio Sarc / base was 1.000 on every id, against 0.5 for the active part. MuJoCo's passive muscle force is
  `biasprm[2]` times the passive force-length curve, and a smaller cross-section lowers both. Both helpers now scale
  `biasprm[2]` of every muscle bias by the same factor, resolving automatic peak forces (`force="-1"`, the finger
  model) first; position servos and other non-muscle biases are unchanged. This changes the dynamics of every
  `myoSarc*` id on the CPU and of their mjlab twins (and of the `elbow_sarcopenia` recipe and MJX tasks with
  sarcopenia). No parity baseline covers these ids. See `docs/baseline_checkpoints.md`.
* **SAR synergy actions span the fitted synergies.** `extract_synergies` scaled the synergy activations to `[0, 1]`,
  while the mjlab SAR action term (`SARTorchTransform`) takes policy actions in `[-1, 1]`, as the SAR paper's
  pipeline and tutorial 2.3 do (`MinMaxScaler((-1, 1))`). Action 0, the mean of an untrained policy, decoded to the
  lower edge of every synergy, and every negative action lay below the data: with actions uniform in `[-1, 1]`, 50 %
  of the synergy coordinates were outside the fitted range and 62 % of the muscle activations were clamped at 0 or 1
  on a synthetic six-synergy set (now 0 % and 18 %). There is one range now, `SYNERGY_RANGE = (-1, 1)`:
  `extract_synergies` fits onto it, `encode_activations` returns it, and `decode_synergies` and `SARTorchTransform`
  take it; `SARTorchTransform` rejects a scaler fitted onto another range. `load_synergy_model` rescales a folder
  saved on `[0, 1]` (same data span, with a warning), so saved synergy models keep working. This changes the action
  semantics of the SAR tasks (`myoMimicFullbody-SAR-v0`, `myoMimicBimanual-SAR-v0`, their `myoMuscleMimic*` aliases
  and `myoFullBodyWalkSAR-v0`): policies trained on them before decode to other activations and must be retrained.
  Callers that passed `[0, 1]` values to `decode_synergies` (tutorial 5.5's random-synergy rollouts) pass `[-1, 1]`.
* **`myoFullBodyWalkSAR-v0` rewards walking forwards.** The forward-velocity term tracked the root's world `+y`
  velocity, but the MuscleMimic full body faces `-y` (heel to toe is `(0, -1, 0)` at the keyframe), so the reward
  peaked for walking backwards: at the 1.2 m/s target it paid 5 x 0.003 forwards and 5 x 1.0 backwards. It now tracks
  the root velocity along the body's heading (the pelvis' anterior axis, read from the model, turned by the root
  yaw) instead of a fixed world axis. Observations and actions are unchanged; policies trained on the old reward walk
  backwards and score low on the new one. Tutorial 5.5's random-action comparison reports displacement along the
  same direction.
* **Random-target MuscleMimic tasks can be solved: the targets are the sites of one posture.**
  `myoMimicFullbody-v0`, `myoMimicBimanual-v0` and their aliases `myoMuscleMimic{Fullbody,Bimanual}-v0` drew every
  tracked site's target independently in one box, so a target set broke the skeleton's segment lengths (pelvis to hip
  0.72 m off on average) and, on the fixed-base bimanual model, moved the immovable torso site; the best attainable
  mean site error (0.18 m full body, 0.42 m bimanual) was above the 0.04 m `solved` threshold, so the success rate was
  0 for any policy. Each episode now tracks the sites of one random posture from a fixed table
  (`myosuite.utils.reach_workspace.reachable_postures`, 10,000 postures): joint angles uniform within their limits,
  coupled joints on their couplings (postures that push a coupled joint past its range are drawn again), and the
  full body's root lowered or raised so that its lowest tracked site is as high as when standing. The posture puts
  every site on its target, so `solved` is reachable; the threshold is unchanged. The CPU envs draw the posture with
  `np_random`, the mjlab twins (random mode) from the same table on the device. The `mimic_target_low` /
  `mimic_target_high` constructor kwargs are removed (`TypeError`), and so is
  `myosuite.terms.mimic_obs.sample_mimic_target_sites`. This changes the target distribution of these ids; see
  `docs/baseline_checkpoints.md`.
* **The MuscleMimic clip lookahead holds the last frame at the clip end.** The 5-slot, 20-frame lookahead of the
  clip-mode mjlab tasks (`myoMimicFullbody-v0`, `myoMimicBimanual-v0`, the `myoMuscleMimic*` aliases and the SAR
  tasks) and of the CPU `MuscleMimicClipEnvV0` indexed future frames modulo the clip length, while the episode holds
  the last frame and truncates there. In the last 100 frames of every clip the policy was shown targets from the clip
  start: on a 300-frame walk at 1.2 m/s the root delta of a slot jumped from +0.48 m to -2.88 m. Both now hold the last
  frame (`terms.mimic_obs.mimic_lookahead_obs` and the mjlab lookahead term), as MuscleMimic's own lookahead
  (`FullbodyObsAdapter`), `MimicEnv` and the episode itself do. Observation sizes, rewards and dynamics are
  unchanged; only lookahead values within 100 frames of a clip end change. See `docs/baseline_checkpoints.md`.
* **Hugging Face downloads are pinned to tested commits.** The reference clips of `myoFullBodyDirectional-v0` and
  `myoChallengeChaseTagFBVs-v0`, the MuscleMimic teacher `amathislab/mm-10m-2` (`hf://` checkpoint paths, the steered
  teacher), the demo motions, the Blender muscle meshes, the tracking dataset of `myoMimic-v0` and the clips of
  tutorials 5.2 and 5.3 were downloaded from each repo's moving `main` branch, so the tracking targets, rewards and
  teacher policy of a fixed MyoSuite version could change with an upload. They now come from the commit in
  `myosuite.core.hf_io.HF_REVISIONS` (one table, TERRA-4B's pin included). `resolve_hf_snapshot` and
  `download_hf_dataset_file` take a `revision`, `hf://owner/repo@<revision>/...` selects another commit, and
  `$MYOSUITE_MIMIC_DATASET` accepts `owner/name@<revision>`; repos outside the table keep their default branch. The
  baselines keep following the release tags, but a revision passed to `download_baseline_file` is no longer replaced
  by `main` when it is missing (pass `fallback_to_main=True` for that), and the release-tag fallback to `main` now
  warns, naming the missing tag.
* **Model statistics after a reset on MuJoCo 3.17.** `mj_setConst` no longer updates `model.stat` there; MyoSuite
  recomputes the values a model leaves unset, on every MuJoCo version. Resets that change geometry are also faster, e.g.
  4.5 to 3.6 ms for HandReorient8 ([#1039]).
* `write_synthetic_clip` clears the cached file stamp, so a clip rewritten within the clock resolution is read again ([#1042]).
* `scripts/train_sb3.py` without `--normalize` removes the `<out>_vecnormalize.pkl` of the run it overwrites. The
  loader applied those statistics to the new policy.
* **`info["obs_dict"]` keeps the values of its own step.** Die Reorient, Bimanual and TableTennis (21 ids with the
  `myoSarc` / `myoFati` variants) put views of `MjData` into their observation dict (object, fingertip, ball and
  paddle positions, `sensordata` slices). The arrays in a step's `info` changed at the next step, so a logged
  rollout (`examine_policy`, code that keeps `info`) showed the final state at every step for these keys.
  `MyoGymnasiumEnv._finalize_step` now stores copies of such views, for every env. Observations and rewards are
  unchanged.
* `Trace.close()` and `Trace.save()` keep the recorded dtypes. They cast signed integers to int8 and floats to
  float16 by default, so a step counter above 127 wrapped, values above 65504 became `inf` and actions kept three
  significant digits (`examine_logs --save_paths`, `Trace.save(path)`). Pass `i_res` / `f_res` to down-cast.
* `myoChallengeTableTennis*` keep the legacy 1280x1080 offscreen buffer on the CPU backend. `MjSpec.attach` dropped
  the body spec's `visual` settings, so rendering above 640x480 raised `Image width 1280 > framebuffer width 640`.
  Physics is unchanged; the recipe's docstring now says which bodies the legacy compiler bounds reach (six scaffold
  bodies, not the hand bones or the ball, whose 7.2e-7 kg m^2 hollow-sphere inertia differs from the legacy model's
  1e-4 floor).
* **`myosuite-musclemimic-fullbody-eval --path` no longer replays the clip in place of a failed policy.** When the
  checkpoint's policy could not be loaded (for example without `orbax-checkpoint`, which installs on Linux only) or the
  checkpoint had no policy, native playback logged a warning, played the reference motion, printed its tracking error
  and exited with 0. It now exits with an error that names the cause; `--replay` (or
  `MYOSUITE_MUSCLEMIMIC_DISABLE_LOCAL_POLICY=1`) plays the reference motion on request. The ONNX policy video of
  `--backend mjlab --onnx --record` is written at the control rate (100 fps for 5 physics steps of 2 ms per frame);
  it played 5x too fast.
* `ActuatorGroupSpec.normalize_actions` defaulted to `True` and its docstring promised a sigmoid on the action, but
  neither the CPU `ModularTaskEnv` nor the mjlab twin applies one: `myoElbowPoseTask*` and `myoLegDirectional*`
  write actions in [0, 1] to `ctrl` as they are. The field now defaults to `False`, the two specs no longer set it,
  and `ModularTaskEnv` raises for `True` instead of ignoring it. No env changes behaviour.
* `ModularTaskEnv` raises `NotImplementedError` for a `TaskConfig.scene` it does not apply (a scene list or a named
  scene other than `"flat_floor"`). Every entry of a scene list compiled to the same model, and the scene picked at
  reset started its first episode from un-reset data; an unknown name was accepted and ignored. No registered id
  sets either; callables that edit the spec work as before.
* Uncertainty bands now reject failed/nonfinite nominal and sampled solves instead of
  including them in quantiles. Solver statuses, iterations and residuals are retained;
  accepting `solved inaccurate` requires `UncertaintyConfig(allow_inaccurate=True)`.
* Uncertainty analysis no longer copies each private sampled model twice. Public
  static-optimization calls continue to leave the caller's model unchanged.
* **`myoArmReachFixed-v0` and `myoArmReachRandom-v0` are registered once.** Since 3.0 the basic suite also
  registered them (and their `myoSarc` / `myoFati` variants) on a 63-muscle, 38-dof arm with a `forearm_tip`
  target, before `myosuite.envs.myo.myoedits` replaced them with the documented 50-muscle, 18-dof index-fingertip
  task. Only the myoedits registration remains. Normal imports already got it, so observations, actions and the
  published checkpoints are unchanged. A process that reloaded the basic suite (as one registry test did) no longer
  switches these ids to the 63-muscle arm, and `myosuite_myoedits_suite` now lists the six ids instead of being
  empty. `register_env` now raises `ValueError` when a module re-registers an id that another module registered
  with a different spec; the registering module itself may still replace it, as on `importlib.reload`.
* **Volumetric muscles with pulleys follow their tendon path in Blender renders.** MuJoCo starts each branch of a
  tendon path after a `<pulley>` with a `(0, 0, 0)` marker point (`wrap_obj = -2`), and `--muscles volumetric` drew
  the whole path as one tube, so a muscle with pulleys ran to the world origin and back once per pulley. The finger
  extensor (`extn`, two pulleys) of `myoFingerPose*` and `myoFingerReach*` and their `myoSarc` / `myoFati` variants
  became a 1.63 m tube for its 0.19 m tendon, with its belly on the detour. Each branch is now a tube of its own
  (`muscle_tubes.split_branches`), joined into one mesh per muscle: the belly lies on the first branch, from the
  origin, and takes its shape from that branch's length; the branches after the pulleys are tendon. Muscles without
  pulleys export exactly as before, and `--muscles paths` was already correct ([#810]).
* Partial named motion clips preserve the model's reference pose for omitted joints when no keyframe exists, including nonzero joint references and free-root positions and quaternions. Models with keyframes still use keyframe zero.
* Re-registering a model's spec recipe takes effect on the next build even after its previous spec has been cached; other recipes retain their caches.
* Incomplete packaged KIT motion sets raise `MissingMotionData` with missing-file counts and setup guidance even when the cache's first clip exists. Explicit user clip lists retain their normal missing-file errors.
* **Mimic resets always leave a reference transition.** CPU and mjlab `myoMimic-v0` sample only bins with a frame before the clip end. A one-second clip at a 10 ms control step previously created a bin containing only its final frame; resetting there made the first step index past the clip or enter the next clip. Terminal frames remain available for final-step scoring and failure statistics. Clips shorter than one control transition now fail with a clear error.
* **CPU clip-following rewards and termination use the post-step pose.** `MuscleMimicClipEnvV0` refreshes derived MuJoCo state after its control-step integration, so tracked sites and muscle geometry agree with the returned qpos/qvel. Site-based rewards and early termination can differ from earlier evaluations; action/observation layouts and integration trajectories are preserved.
* Motion NPZ loading rejects empty clips, inconsistent frame counts and malformed site-position arrays before playback.
* **`myoMimic-v0` mjlab twin: the last step of an episode counts in the reset statistics.** With `reset.auto_reset`
  (the default) mjlab resets an ended env inside `step()`, before the motion command's update of that step, so the
  episode was folded into its start bin without its last reward and one frame early. A one-step time-out got return
  0 where the CPU env records 100 x the step reward (bin estimate 0 instead of 3.74 on a test clip), a three-step one
  68 % of it, and a failure was booked in the bin of the frame before it. Bins with short episodes, such as starts
  near a clip end, looked like failures and were over-sampled by the return-based resets (`reset.mode="return"`, the
  `supermimic` preset). The reset now folds that step first: bin returns and failure bins match the CPU
  `ResetSampler`, and the logged `task_reward` metric includes the last step. Runs that reset the env themselves
  (`reset.auto_reset=False`, as `training/supermimic` does) are unchanged. This changes the twin's reset distribution
  during training, not its observations, actions or rewards.
* `MuscleMimicClipEnvV0` returns raw observations by default (`use_obs_normalizer=False`). Its in-env running
  normaliser made the first observation of every new env all zeros, gave each env of a vector env its own drifting
  statistics, was never saved and clipped to +-10, so `reset(seed)` did not determine the observation and tutorial
  5.2 rendered a policy on inputs it was not trained on. Tutorial 5.2's policy now holds the normaliser as buffers:
  shared by all envs, updated after each PPO update and saved in the checkpoint. Checkpoints trained with the old
  tutorial do not load into the new `ActorCritic`.
* The site-tracking error of the MuscleMimic full-body playback (`myosuite-musclemimic-fullbody-eval`,
  `PlaybackResult.mean_tracking_error`) and the SAR activation collector's episode filter match clip columns to
  the model's mimic sites by name. They paired them by position, so a body posed exactly on the reference
  reported 0.25 to 0.45 m. Activation sets collected with the old filter were selected by that number.
* The SAR activation collector (`collect_activations`, tutorial 5.5) ranks fixed-length episodes. Every episode
  starts on the reference, so its tracking error grows from zero; with random starts running to the clip end the
  shortest episodes, near the clip end, had the best mean and were the ones kept. Each step is now scored on
  forwarded data against the clip frame it reached, fallen episodes (free root below `min_root_height`) are
  rejected, and the first `warmup_steps` activations after the `act = 0` reset are left out.
  `max_steps_per_episode` is now the length of every episode (default: half the clip). Activation caches built
  before this change hold the biased selection: delete them.
* Tutorial 3.3 (inverse dynamics) fixes the swapped `cmc_abduction` / `cmc_flexion` header labels in
  `tutorials/files/3.3/trajectory.csv` (left over from the older MyoHand joint naming) and selects trajectory
  columns by joint name.
* Tutorial 5.6 prints what ended a ChaseTag bout: a tag, a pursuer fall, the time limit, or `void` if the simulation
  diverged. Before, it printed a fall for a bout that reached the time limit while the runner lay on the ground
  ([#1139]).
* DynSyn grouping (`training/dynsyn`, `python -m myosuite_dynsyn.groups`) puts the dependents of joint equalities on
  their couplings after every random velocity draw. They had their own random velocities, so on `myoLegWalk-v0`
  the knee translations left their range by up to 121 ranges and every knee-crossing muscle changed length
  together: `bfsh_r` was grouped with `bflh_r`, `semimem_r` and `grac_r`, `sart_r` with `tfl_r`. Groups of models
  with joint couplings change; DynSyn checkpoints keep the groups they recorded.
* **Static optimization flags unsolved frames.** `StaticOptimizer.solve` and `static_optimization`
  stored OSQP's status but returned frames that stopped at `max_iter` (or with any other status than `"solved"`) as
  ordinary results, without a warning: with `max_iter=1` every frame of a myoArm clip came back unconverged, with
  activations up to 0.7 off the solved ones. `StaticOptimizationConfig.on_failure` now decides: `"warn"` (default)
  keeps the solution and warns (`StaticOptimizationWarning`), once per clip with the number of failed frames and
  their statuses; `"raise"` raises `StaticOptimizationError` naming the frame; `"nan"` returns NaN activations and
  forces for those frames.
* **`ChaseTagSteeredPair` teacher sees its previous action.** The 354 muscle-excitation entries of the `mm-10m-2`
  teacher's observation read the shadow body's `ctrl`, which was never written, so they were always 0. In training
  they hold the previous action. `SteeredTeacher.action` now keeps the raw action (`[-1, 1]`) in the shadow's `ctrl`
  and clears it on `reset`; the excitations sent to the FBVs agent are unchanged (`clip(action, 0, 1)`).
* **`training/chasetag_teacher`: the steering library follows its clips and is no longer unpickled.** `load_library`
  cached a pickled `ClipLibrary` keyed by the clip folder's path, the myo_sim version, `limit` and `ctrl_dt`, and
  loaded it with `torch.load(..., weights_only=False)` before looking at the clips. Clips re-retargeted into the same
  folder, another training split or filter, or a changed library class kept the old library (and every DAgger label
  and evaluation made with it), and loading the cache file ran whatever it contained. The motion data now goes
  through the task's motion cache (`build_motion_lib(..., cache_dir=...)`: NumPy arrays read with
  `allow_pickle=False`, keyed by the bytes of every clip, the compiled body, the tracked bodies, the control step and
  the preprocessing code), and the library's features are recomputed on each load. Old `lib_*.pt` files are no longer
  read.
* **`training/chasetag_teacher`: DAgger `val_mse` is measured on held-out bouts.** `distill.train` held out 2 % of
  the steps at random. Consecutive steps of a bout are near-duplicates and the half-turn copy of a validation step was
  in the training set, so the `val_mse` that `scripts/dagger.py`, `dagger_directional.py` and `retrain.py` log equalled
  the training error: on synthetic bouts it reported 0.00011 against 0.087 on unseen bouts. `load_data` now also
  returns a mask of the validation bouts (about 5 % of the bout files, chosen by a seeded hash of the file name, so a
  bout keeps its side in every round and run), `train(..., held_out=mask)` validates on them only and normalises the
  inputs on the training samples, and `augment_half_turn` adds the half-turn copies after the split, of training
  samples only. The same synthetic bouts now report 0.092 against 0.087. The fit uses 5 % fewer bouts; `train`
  without `held_out` keeps the step split.
* **`myoMimic-v0` envs reuse the in-memory motion library without re-reading the clips.** Every env checked the
  metadata of and hashed every clip file (and five source modules) before it could find the library already in
  memory: 167 ms for 48 clips of 369 kB here, several seconds for a 972-clip list, paid again by each env of a vector
  env. The content key is now memoised on each file's size, modification time and inode, so a repeated load reads no
  clip (14 ms for the same 48 clips); an edited clip gets a new stamp and is checked and hashed again. The library
  and the disk cache are unchanged.
* `myosuite.biomechanics.uncertainty.perturbed_model` scales the passive peak force only where the bias is a
  muscle bias. For `gaintype="muscle"` with an affine bias it had replaced the velocity coefficient
  (`biasprm="0 0 -10"` became 0), also with `strength_cv=0`, so every sample dropped that damping term.
* `opensim_motion_to_qpos` warns when a mapped coordinate leaves its joint range by more than 5 % of the range,
  naming the joints and the share of frames. Its default `signs` are gait2392's (knee flexion negative), so a
  Rajagopal-family file (OpenCap, AddBiomechanics) mapped with the defaults had its knees mirrored into
  hyperextension without a message; such files need `signs={}`.
* `static_optimization_bands`: `joint_noise_deg` is the standard deviation of the joint-angle error that remains
  after the analysis' low-pass filter. It was white per-frame noise, of which the filter keeps about
  `sqrt(2 fc / fs)`, so the same motion gave narrower bands at a higher frame rate (torque band 0.52 N m at 100 Hz,
  0.28 N m at 400 Hz for 0.5 deg at 6 Hz on the elbow). Bands for a given `joint_noise_deg` are now wider and do not
  depend on the frame rate. New `joint_offset_deg` adds a constant error per sample and joint.
* Motion caches checksum all JSON metadata, including curation flags, so accidental metadata corruption triggers a rebuild. The cache schema is updated; previous entries are rebuilt without changing source clips or the task contract.
* **Pure joint-limit terms, batched term shapes and ChaseTag-vs EVADE scoring ([#803]).** `joint_penalty` and `joint_limit_violation` now read `EnvAccessor.joint_limits()` (`jnt_range` on limited hinge/slide coordinates) instead of `actuator_ctrlrange`, which mismatched `qpos` whenever `nq != nu` or muscles had `[0, 1]` control ranges. `MuscleActionTerm` scopes fatigue muscle counts to the entity's indexed muscle actuators and writes through `write_ctrl_to_sim`; pure observation, reward and termination terms preserve leading batch dimensions and target devices; `reset_random_pose` requires an explicit seeded `rng`; and `ChaseTagVs` `compute_damage` / `get_score` route tag damage according to the active `CHASE`/`EVADE` role and clamp scores to `[0, 1]` (`docs/baseline_checkpoints.md`).
* `DictObservationWrapper` and `PerturbationWrapper` forward public unwrapped environment attributes (`model`, `data`, `mj_render`), `DictObservationWrapper` accepts `obs_keys` / `filter_obs_keys=True` to expose only `env.unwrapped.obs_keys`, and `ModularMultiAgentSingleAgentWrapper` draws default random opponent actions from `env.unwrapped.np_random` instead of an unseeded `action_space.sample()` ([#805]).
* `HeightField.size` reads `hfield.data.size`, `ChaseTagField.flatten_agent_patch` passes `(y, x)` to `cart2map` matching `_compute_heightmap_obs`, and `ChaseTagEnv` seeds `self.np_random` before building terrain and opponents, clamps keyframe indices on single-keyframe models (`myoChallengeChaseTagFBP2-v0`), and handles exact-equilibrium repeller offsets and sub-unit probability sums.
* `myoChallengeBimanual-v0` (and its `myoSarc` / `myoFati` variants) updates `touch_history`, `max_force` and `goal_touch` in `reset()` and `step()` rather than inside `_get_obs_dict` / `get_reward_dict`, and keeps `obs_dict["time"]` as a 1-element array on drop termination.
* `myoChallengeTableTennisP{0,1,2}-v0` (and variants) updates `contact_trajectory` and multi-rally `relaunch_ball()` inside `reset()` / `step()` instead of `_get_obs_dict` / `get_reward_dict`, calls `mj_forward` and refreshes `obs_dict` after a ball relaunch, and samples `cal_ball_qvel` when `ball_qvel=True` even without `ball_xyz_range`.
* `RunTrackEnv` (`myoChallengeOslRunFixed/Random-v0`) stores `ACTUATOR_PARAM` and `OSL_PARAM_LIST` per environment instance rather than mutating shared class-level containers, and seeds `self.np_random` before constructing `TrackField`.
* `myoLegStandRandom-v0` (`LegReachEnvV0._generate_qpos`) perturbs and clips only `jnt_limited` coordinates instead of clamping the pelvis freejoint `qpos[0]` to `0.0` at reset.
* `myoMimic-v0` clips from `$MYOSUITE_MIMIC_DATASET` fall back like the local cache: without a
  `<model>/<myo_sim version>` folder, the dataset's first `<model>/*` folder whose clips carry the installed body's
  kinematic fingerprint is downloaded (`download_retargeted_clips(..., fingerprint, probe)`), so a myo_sim release
  that leaves the body's kinematics alone keeps the dataset's clips ([#923]).
* `load_rslrl_policy` decides the action head from the checkpoint: with a learned std the actor must output one value
  per action, without one one or two. A policy with twice the env's action count was taken for a mean-and-std head
  and silently cut to its first half; other mismatches failed at the first step. It now raises at load.
* `scripts/eval_mjlab_policy.py --stochastic` on the CPU backend draws the action noise from a generator seeded with
  `--seed` (`RslRlPolicy.seed`), so the run is reproducible; torch's global RNG is left alone.
* **Reach targets respect joint couplings.** The reach-workspace sampler drew coupled joints independently and could return targets outside an active joint-equality mechanism; its cache key also ignored joint axes, anchors and equality state, so one model's workspace could be reused for another. Samples are projected through the joint couplings, scalar joints outside their limits are redrawn and the cache keys on the compiled model. The stock finger tables are bit-identical ([#703]).
* **Mjlab episode horizons and multi-env origins.** The mjlab twins computed the episode length as `max_episode_steps * ctrl_dt`, which rounding could stretch by one control step relative to the CPU `TimeLimit`; they now use `cpu_reference.episode_length_s`. The mimic and table-tennis twins subtract `env_origins` when forming env-local observations, rewards and terminations (parallel envs with `env_spacing > 0` match env 0), mimic state lives per env instead of in a module-level cache, and CPU-layout task resets write through the Entity API with the free-joint angular velocity rotated to the world frame ([#728], [#804]). Which twins change by a step has not been enumerated per id.
* **mjlab and registry fixes:** `condition_variants` handles non-`myo` base task ids ([#836]), `cpu_task_spec` accepts registrations with `time_limit=False` ([#837]), and the mjlab/MJX backend root resolvers handle `MultiplexedPath` and a PEP 420 `myosuite/` directory in the working directory ([#981]).
* **Model building:** `ModelBuilder` keeps fragment `nuserdata` across `MjSpec.attach` ([#944]), silences MuJoCo's expected empty-prefix attach warning ([#901]) and no longer compiles specs before element deletions ([#747]); `refresh_geom_derived_fields` refreshes `model.stat` on MuJoCo 3.15 and later ([#832]); the `hand_sar` recipe (the HandReorient ids) keeps the goal visual-only on MuJoCo 4 ([#742]); `scene_builder` emits compilable MJCF, expands `ObjectSpec.count`, and returns copies of the scene presets ([#857]).
* **Packaging, pickling and core fixes ([#802]):** `myosuite.biomechanics` is part of the built wheels and the transient `.myosuite_resolved_*.xml` files are not; `MimicEnv` and `WaypointEnv` pickle (SB3 `SubprocVecEnv`, muscle-condition wrappers) and an unpickled `SarcopeniaWrapper` no longer scales the actuators twice; `tendon_transfer` raises for non-muscle actuators; `register_env` copies its kwargs; `.npz` clips with pickled metadata need `allow_pickle=True` and check `qpos`/`qvel` row counts. Also fixed in utilities, loggers, viz, scripts, training helpers and docs: hard-coded `/tmp` paths, envs closed on error, a Windows file lock, `RoboSetTrace.load`, frame ordering in Blender renders, and ONNX export of a CUDA actor mutating the live model ([#806], [#807]).
* **Trace and rollout utilities:** `Trace.get(group, dataset)` returns the dataset instead of the whole group and enum trace types are preserved ([#706]); `truncate_paths` keeps the first terminal transition once and handles empty paths and nested MJRL `info` ([#705]); `quat2mat` no longer divides by zero for degenerate quaternions, so gradients of zero rows are finite in NumPy, Torch and JAX ([#704]).
* **Motion and retargeting inputs:** `read_opensim_motion` follows the OpenSim storage defaults when `inDegrees` is absent (legacy `.sto` is in radians, `.mot` in degrees) ([#721]); `clip_kinematics` rejects degenerate free/ball quaternions with the frame and `qpos` address ([#708]); yaw augmentation handles `(T, sites, 3, 3)` site matrices and rotates site velocities ([#714]); `validate_refit` reports unavailable metrics as `null` instead of crashing on position-only landmark maps ([#707]); `qpos_from_site_pose` runs on native MuJoCo and retargeting handles antiparallel rotations and other edge cases ([#856]); `ReferenceMotion` accepts omitted robot, velocity and object channels in every mode, NumPy and JAX ([#700]); `ensure_compass_clips` keys its cache on source content ([#722]); dataset downloads are published atomically ([#696]).
* **Static optimization reserves include the actuator bias.** `StaticOptimizer.peak_actuator_qfrc` scaled reserves from the gain alone, so a position servo with endpoint torques of -900/-800 N m counted as 200 N m; it uses the largest absolute native force at either endpoint. Muscles and unbiased motors are unchanged ([#719]).
* **MuscleMimic integration:** `collect_activations` reuses a disk cache only with a caller-owned `policy_cache_key` and validates its shape, dtype and range (stale or corrupt caches are rebuilt and written atomically) ([#709]); `FullbodyObsAdapter.with_clip` keeps `exclude_non_actor_joints`, so switching clips no longer grows a policy's observation with a scene prop ([#713]); the checkpoint manifest of a native `myoMimic-v0` records `myo_sim` as provider instead of requiring `musclemimic_models` ([#702]).
* **Scripts and training projects:** the SB3 render gallery scores a rollout by its last step, as `train_sb3.py` does, instead of any solved step ([#790]); `compare_onnx_across_backends` and its CLI fail when a backend cannot run or the rewards differ ([#791]); supermimic and ChaseTag-teacher code loads checkpoints with `weights_only=True` ([#792]); tutorial 4.3 uses a callable spec edit instead of the removed scene list ([#820]).
* `training/chasetag_teacher` refuses walker observations of the wrong size; a joint could be dropped without an error
  ([#1024]).
* SuperMimic measures training time with a monotonic clock, so a change of the system clock no longer affects the time
  budget or the reported speed ([#1079]).
* The velocity arrow in `scripts/eval_mjlab_policy.py` points in the walking direction ([#1089]).
* `scripts/train_mjlab.py` warns when a PPO batch is smaller than the documented 1024 envs x 24 steps ([#1099]).
* The Newton compatibility probe works with Newton 1.9 and Newton main. The workflow and the documented setup remove
  MyoSuite's MuJoCo first, because Newton 1.9 needs MuJoCo 4 ([#1108]).
* **`myoFullBodyWaypoint-v0` varies the start pose again on MuJoCo 3.12 and newer.** The reset recognised no hinge or
  slide joint there, so it added no joint noise and ignored the joint limits. MuJoCo 3.11 was not affected ([#1150]).
* **`load_policy` accepts the published 3.2 walking policies on Windows and with MuJoCo 3.17.** The manifests of the
  flat, rough, hilly, forward and random-direction walks record an exact hash of the compiled model from Linux with
  MuJoCo 3.11.0. On Windows or with another MuJoCo version, the same model has another hash, so development versions of
  3.2.0 refused these policies there. `load_policy` now compares the env with a new env of the recorded id. It warns if
  the two models agree, and it raises an error if they differ. The MyoSuite release (`major.minor`) and the `myo_sim`
  version must be those of the recording. Load a policy into a new env, before its first reset, because a reset can
  change the model. Tutorial 1.2 and the Blender renderer do so now. For the same reason, write a manifest from a new
  env ([#1151]).

### Dependencies

* **Experimental: the CPU backend runs on MuJoCo 4.0 to 4.2 ([#972]).** MuJoCo 3 stays the default; MuJoCo 4 needs an
  override (Python 3.11 or newer, see the install guide). mjlab on MuJoCo 4.2 works with a pinned development commit.
  Several envs do not replay their MuJoCo 3 trajectories on MuJoCo 4, because some muscle paths and contacts differ; see
  *Compatibility notes for MuJoCo 4* in `docs/baseline_checkpoints.md`.
* **`myo-sim` 0.3.0 (was 0.2.5).** Body masses and muscle parameters are unchanged, and the CPU envs give the same
  observations up to rounding, so published checkpoints and parity baselines stay valid. Default classes of left arms and
  hands now end in `_l`; code that selects left-side elements by class needs the new names. See
  *Compatibility notes for 3.2.0* in `docs/baseline_checkpoints.md`.
* Support `gymnasium>=1.0,<2` (CI resolves gymnasium 1.4) and NumPy 2.5 with Python 3.13 CI coverage ([#904]).
* Cap `torch<2.16` in the `mjlab` extra: 2.16 removes `torch.jit.script`, which mjlab 1.6.1 uses ([#1096]).
* Cap `mjviser<0.0.17` while the core pins `mujoco<4`, since `mjviser` 0.0.17 depends on `mujoco-core>=4` ([#746]).

[#166]: https://github.com/MyoHub/myosuite/issues/166
[#525]: https://github.com/MyoHub/myosuite/pull/525
[#630]: https://github.com/MyoHub/myosuite/pull/630
[#644]: https://github.com/MyoHub/myosuite/pull/644
[#670]: https://github.com/MyoHub/myosuite/pull/670
[#672]: https://github.com/MyoHub/myosuite/pull/672
[#696]: https://github.com/MyoHub/myosuite/pull/696
[#700]: https://github.com/MyoHub/myosuite/pull/700
[#702]: https://github.com/MyoHub/myosuite/pull/702
[#703]: https://github.com/MyoHub/myosuite/pull/703
[#704]: https://github.com/MyoHub/myosuite/pull/704
[#705]: https://github.com/MyoHub/myosuite/pull/705
[#706]: https://github.com/MyoHub/myosuite/pull/706
[#707]: https://github.com/MyoHub/myosuite/pull/707
[#708]: https://github.com/MyoHub/myosuite/pull/708
[#709]: https://github.com/MyoHub/myosuite/pull/709
[#712]: https://github.com/MyoHub/myosuite/pull/712
[#713]: https://github.com/MyoHub/myosuite/pull/713
[#714]: https://github.com/MyoHub/myosuite/pull/714
[#719]: https://github.com/MyoHub/myosuite/pull/719
[#721]: https://github.com/MyoHub/myosuite/pull/721
[#722]: https://github.com/MyoHub/myosuite/pull/722
[#724]: https://github.com/MyoHub/myosuite/pull/724
[#725]: https://github.com/MyoHub/myosuite/pull/725
[#726]: https://github.com/MyoHub/myosuite/pull/726
[#728]: https://github.com/MyoHub/myosuite/pull/728
[#736]: https://github.com/MyoHub/myosuite/pull/736
[#742]: https://github.com/MyoHub/myosuite/pull/742
[#744]: https://github.com/MyoHub/myosuite/pull/744
[#745]: https://github.com/MyoHub/myosuite/pull/745
[#746]: https://github.com/MyoHub/myosuite/pull/746
[#747]: https://github.com/MyoHub/myosuite/pull/747
[#790]: https://github.com/MyoHub/myosuite/pull/790
[#791]: https://github.com/MyoHub/myosuite/pull/791
[#792]: https://github.com/MyoHub/myosuite/pull/792
[#802]: https://github.com/MyoHub/myosuite/pull/802
[#803]: https://github.com/MyoHub/myosuite/pull/803
[#804]: https://github.com/MyoHub/myosuite/pull/804
[#805]: https://github.com/MyoHub/myosuite/pull/805
[#806]: https://github.com/MyoHub/myosuite/pull/806
[#807]: https://github.com/MyoHub/myosuite/pull/807
[#808]: https://github.com/MyoHub/myosuite/pull/808
[#810]: https://github.com/MyoHub/myosuite/pull/810
[#820]: https://github.com/MyoHub/myosuite/pull/820
[#823]: https://github.com/MyoHub/myosuite/pull/823
[#828]: https://github.com/MyoHub/myosuite/pull/828
[#832]: https://github.com/MyoHub/myosuite/pull/832
[#836]: https://github.com/MyoHub/myosuite/pull/836
[#837]: https://github.com/MyoHub/myosuite/pull/837
[#840]: https://github.com/MyoHub/myosuite/pull/840
[#844]: https://github.com/MyoHub/myosuite/pull/844
[#847]: https://github.com/MyoHub/myosuite/pull/847
[#856]: https://github.com/MyoHub/myosuite/pull/856
[#857]: https://github.com/MyoHub/myosuite/pull/857
[#897]: https://github.com/MyoHub/myosuite/pull/897
[#901]: https://github.com/MyoHub/myosuite/pull/901
[#904]: https://github.com/MyoHub/myosuite/pull/904
[#923]: https://github.com/MyoHub/myosuite/pull/923
[#928]: https://github.com/MyoHub/myosuite/pull/928
[#944]: https://github.com/MyoHub/myosuite/pull/944
[#950]: https://github.com/MyoHub/myosuite/pull/950
[#951]: https://github.com/MyoHub/myosuite/pull/951
[#963]: https://github.com/MyoHub/myosuite/pull/963
[#972]: https://github.com/MyoHub/myosuite/pull/972
[#974]: https://github.com/MyoHub/myosuite/pull/974
[#981]: https://github.com/MyoHub/myosuite/pull/981
[#1000]: https://github.com/MyoHub/myosuite/pull/1000
[#1009]: https://github.com/MyoHub/myosuite/pull/1009
[#1010]: https://github.com/MyoHub/myosuite/pull/1010
[#1012]: https://github.com/MyoHub/myosuite/pull/1012
[#1022]: https://github.com/MyoHub/myosuite/pull/1022
[#1024]: https://github.com/MyoHub/myosuite/pull/1024
[#1034]: https://github.com/MyoHub/myosuite/pull/1034
[#1039]: https://github.com/MyoHub/myosuite/pull/1039
[#1042]: https://github.com/MyoHub/myosuite/pull/1042
[#1079]: https://github.com/MyoHub/myosuite/pull/1079
[#1089]: https://github.com/MyoHub/myosuite/pull/1089
[#1096]: https://github.com/MyoHub/myosuite/pull/1096
[#1099]: https://github.com/MyoHub/myosuite/pull/1099
[#1107]: https://github.com/MyoHub/myosuite/pull/1107
[#1108]: https://github.com/MyoHub/myosuite/pull/1108
[#1121]: https://github.com/MyoHub/myosuite/pull/1121
[#1126]: https://github.com/MyoHub/myosuite/pull/1126
[#1139]: https://github.com/MyoHub/myosuite/pull/1139
[#1150]: https://github.com/MyoHub/myosuite/pull/1150
[#1151]: https://github.com/MyoHub/myosuite/pull/1151
[#1152]: https://github.com/MyoHub/myosuite/pull/1152

## [3.1.0] - 2026-11-11

Changes since **v3.0.0** (2026-10-07). `git log v3.0.0..v3.1.0` has the full commit list.

### Highlights

* **`myoMimic-v0`: multi-clip full-body motion tracking on myo_sim's `myofullbody`**, on the CPU and on mjlab, with
  task, body model and learning method kept apart. Its clips are AMASS SMPL+H motions retargeted onto the body by
  `scripts/mimic/retarget_amass.py` from your own AMASS download, and are matched to the body by a kinematic
  fingerprint.
* **myoSuperMimic (`training/supermimic`)**, a training project that trains, evaluates and fine-tunes SuperMimic
  trackers on `myoMimic-v0` through `make_env`.
* **DynSyn muscle synergies (`training/dynsyn`, [#572])** train mjlab tasks with one action per muscle group;
  MyoSuite plays the resulting checkpoints on both backends (`myosuite.utils.action_map`).
* **Muscle-level biomechanics in `myosuite.biomechanics`:** inverse dynamics of motion clips, static optimization
  (also live, with ground reactions without force plates), uncertainty bands for the estimates, OpenSim motions and
  effort metrics, next to inverse kinematics.
* **Full-body ChaseTag on `myofullbody`.** `myoChallengeChaseTagFBVs-v0` and `myoChallengeChaseTagFBP2-v0` run on
  myo_sim's released body with 10 s episodes; the scored 1v1 game has a first baseline
  (`onnx/chasetag_fbvs_baseline.onnx`) and a teacher built from a myoSuperMimic tracker (`training/chasetag_teacher`).
* **Joint couplings and the 3CC-r fatigue model move to `myo_sim` 0.2.5 ([#652]).** MyoSuite re-exports them, with
  bit-identical NumPy, torch and JAX results.

* **MyoChallenge 2026 tutorials on myoSuperMimic (5.4, 5.6, 5.7, [#663]).** Tutorial 5.4 distils a directional
  walker on `myofullbody` from the steered myoSuperMimic teacher; 5.6 is a Colab for invited teams to register at
  [mc26.myosuite.org](https://mc26.myosuite.org), export that walker (or start from a self-play refinement of the
  teacher's DAgger student) as one ONNX player for both chase and evade (546 observations, 354 muscle activations),
  submit it and watch the result on the website; 5.7 plays the teacher in the scored game. None of them needs a
  MuscleMimic body, checkpoint or clip.

* **Photorealistic Blender rendering of any MyoSuite rollout ([#540]).** One command turns a CPU rollout of a
  trained policy (`--checkpoint`) or of random actions (`--random`) into a Cycles render: animated USD export,
  a studio scene, ivory bones and volumetric muscles that thicken as they shorten and redden with activation.

  ```bash
  python scripts/render_blender.py --env myoLegWalk-v0 --checkpoint <run> --output leg-render
  ```

  ![Blender rendering of myoLegWalk-v0](docs/source/images/blender/leg_gait.webp)

  - Muscle volumes measured for the large leg and shoulder muscles (`myosuite.viz.muscle_tubes`), or MuJoCo's
    thin muscle paths; colour by activation or uniform (`--muscle-color`).
  - Optional body skin from a MuJoCo `.skn` file (`--skin`, translucent or opaque; `myosuite.viz.skin`), with a
    bundled full-body skin adapted from MakeHuman/MPFB (CC0 1.0) and fitted over the muscle atlas; `ViserSkin` draws it in mjviser.
    The bundled skin is smooth in motion: a slimmer forearm and wrist that rotate with the muscles under them, and
    shoulder weights that keep the skin from folding as the arm is raised or rotated.
    `--skin-texture` puts a colour image on the skin (the bundled skin takes textures in MakeHuman's UV layout).
    `python -m myosuite.viz.skin_glb` round-trips a skin through a rigged `.glb` to paint its blend weights in Blender;
    `--skin` also takes the `.glb`. Its bones are chained along the body tree, so the
    rig poses like a skeleton in Blender.
  - Anatomical muscle meshes in place of the tubes (`--muscle-mesh atlas|atlas-hd|PATH.glb`): 416 BodyParts3D
    muscles (CC BY 4.0), each weighted to the bones it attaches to, downloaded from the Hugging Face dataset
    `myohub/myosuite-assets` on first use. They bind to every body that draws the full body's bone meshes: arm and
    hand models get the muscles whose bones they have, several bodies in one model one set each (`--muscle-mesh-env`).
  - Preview, video and export-only modes; the `studio` or the task's own `mujoco` scene; tutorial 3.6.
  - Needs the optional MuJoCo USD dependencies and a separate Blender installation.
  - `checkpoint_utils.load_policy(..., strict=True)` raises instead of falling back to a random policy.

### Added

* **`myoMimic-v0`: multi-clip full-body motion tracking, on the CPU and on mjlab.** The task tracks the AMASS KIT
  motions retargeted onto the task model (by default MuscleMimic's 972 KIT training motions, `motion.clips="kit_train"`,
  the clips its released checkpoints were trained on; any clip, directory or `.txt` list works too; read from the local retarget cache that `scripts/mimic/retarget_amass.py` fills from an AMASS download,
  or from `$MYOSUITE_KIT_ROOT`) with myo_sim's
  `myofullbody`. It is defined apart from the body model and the learning method:
  - task: observations from a shared vocabulary (`myosuite.terms.mimic_track`, pure NumPy/torch functions a method can
    also differentiate), MimicReward as the proposed dense reward, a failure rule (mean relative site deviation 1 m,
    root position 1 m, root orientation 1 rad) and success metrics that do not depend on the control step
    (`myosuite.envs.myo.tasks.mimic.tracking.metrics`: tracked-to-end, normalized return per second, MPJPE, joint
    error, plus MuscleMimic's 0.5 m rule as an extra column; `unflagged` repeats them without the clips whose
    metadata carries `quality_flags`);
  - model: `EnvConfig.model` / `make_env(..., model=...)` picks the body of an id registered with
    `register_env(models=...)` (`"myofullbody"` so far);
  - method: typed presets (`MimicTaskCfg`, default `"supermimic"`) with dotted overrides through
    `EnvConfig.task_kwargs={"preset": ..., "overrides": {...}}`; the control step is `EnvConfig.ctrl_dt` (default 0.02 s).

  The mjlab twin reads the CPU registration (`register_cpu_twins`) and takes the muscle-command features.
  Clips are matched to the body by a kinematic fingerprint (`myosuite.biomechanics.retarget.kinematic_fingerprint`: joints, body tree,
  coupling polynomials, landmark bodies and foot collision geoms), so they keep loading under myo_sim releases that
  leave the body's kinematics alone; on a mismatch the error names the myo_sim version the clips were fitted for.
  `retarget_amass.py --stamp-fingerprint DIR` adds the fingerprint to clips fitted without it (qpos untouched).
  `make_env` also accepts `model=` and `ctrl_dt=` as keywords. `myoMimicFullbody-v0` is unchanged.
  Methods may replace the reward (`overrides={"reward_fn": fn}` with a pure `fn(state, ref, ctrl_dt)`, or a whole
  `RewardCfg`); the proposed reward is then still reported (`info["task_reward"]`, the twin's `task_reward`).
* **AMASS SMPL+H motions straight onto a body model** (`myosuite.biomechanics.smplh`, `.retarget_smplh`,
  `.retarget`; `scripts/mimic/retarget_amass.py`). SMPL+H forward kinematics in NumPy (subject shape, gender-specific
  model) and one explicit SMPL+H -> model table, calibrated on the model in SMPL's T-pose (GMR's approach, as MuscleMimic
  used it): per-segment proportion scaling, limb orientation targets and a per-frame ground height from the subject's foot
  contacts. A landmark IK solves each frame for the root and the independent joints only, so the joint couplings hold
  exactly; joint limits are hard, and smoothing keeps frames continuous. Thighs, shanks, feet and forearms follow the
  subject's segment directions between joint centres, so knee, ankle and elbow angles do not inherit SMPL+H's rest pose
  (its knees are 4-6 deg flexed, the left more than the right); where the model couples a twist to a hinge (the knee),
  the shank's axial twist is weighted down (anisotropic orientation targets); the elbows follow the source's
  upper-arm/forearm angle in the model's own convention (per-frame posture priors). On the 1080 KIT clips on
  myofullbody (myo_sim 0.2.4): no foot penetration, contact sliding 0.084 m/s (MuscleMimic's GMR clips: 0.093), the
  knees at their 0 limit on 5.4% (left) and 1.7% (right) of frames, elbow flexion within 0.2 deg of the source's
  (median). The source's knee range goes into each clip's metadata, and `--quality-flags` adds curation flags
  (`quality_flags`). `myoMimic-v0` uses these clips and refuses clips whose kinematic fingerprint does not match its body.
* **myoSuperMimic, a training project in `training/supermimic/`** (experimental; import name `supermimic`, not part of
  the `myosuite` package): SuperMimic (Liao et al.) on `myoMimic-v0`, a port of muscle-supermimic (Apache-2.0) with
  supermimic_vibed and BlinkMimic / InstantTrack (MIT) parts and systems options after XMimic (MIT); licences and
  notices in the project. It trains, evaluates, refines and fine-tunes through `make_env`, scoring imagined states
  with the task's pure terms through its own differentiable kinematics, muscle geometry and activation dynamics.
  Install: `pip install "git+https://github.com/MyoHub/myosuite.git@v3.1.0#subdirectory=training/supermimic"` (pulls in
  `myosuite[mjlab]`); usage and results in `training/supermimic/README.md`.
* **`projected_joint_couplings`** (`myo_sim.physics.joint_coupling`, re-exported as `myosuite.physics.joint_coupling`):
  the joint-coupling projection out of place, differentiable with Torch, in `JointCouplings`' topological order;
  `JointCouplings.as_torch`.
* **`build_native_mimic_fullbody_spec` takes `model_name`** (default `"myofullbody"`), the myo_sim full body to build.
* **`make_env(..., backend="mjlab", seed=...)`** sets the env config's seed. The `myoMimic-v0` `ModelInfo` exposes
  the joint-coupling map, the root body name, `qpos0` and the muscle and muscle-tendon names.
* **Muscle effort metrics for recorded rollouts:** `myosuite.biomechanics.effort` adds `squared_activation` (mean over time of `sum a^2`), `wasted_torque` and `cocontraction_index` (torque antagonists cancel, as in the co-contraction cost of [#607]) and `muscle_saturation` with `muscle_saturation_bounds` (the saturation metric of [#588] by Mark Colley, [#566]). Pure functions on NumPy arrays or torch tensors of shape `(..., T, M)`; no env coupling.

* **`load_fbvs_player` / `export_fbvs_onnx`** in `myosuite.integrations.musclemimic.fbvs_player` wrap a tutorial 5.4 walker as a ChaseTag FBVs player (546 -> 354) and write the ONNX the MyoChallenge server runs; tutorial 5.6 uses them instead of an inline wrapper ([#617]).
* **`decode_synergies(model, syn)`** in `myosuite.integrations.musclemimic.sar_extraction` maps SAR synergy activations back to muscle activations (the NumPy inverse of `encode_activations`); tutorial 5.5 uses it instead of its own decoder ([#616]).
* **Rollout videos without hand-written render loops:** `myosuite.viz.rollout_video` adds `record_rollout(model, data, step, n_steps)` (renders after each step, stops early when `step` returns `False`), `tracking_camera` (follows the free root body) and `offscreen_size`; `MotionClip.to_mjdata(model, frame)` returns a posed, forwarded `MjData`. Tutorials 5.1 and 5.5 use them instead of their own render loops ([#613]).
* **Inverse dynamics of motion clips** (`myosuite.biomechanics.inverse_dynamics`): `clip_kinematics` smooths a clip (optional zero-phase Butterworth, Winter's convention), projects the joint couplings and differentiates it twice on the configuration manifold (second order, quaternions included); `inverse_dynamics` returns the generalized forces `M qacc + qfrc_bias - qfrc_passive - external` per frame, as `mj_inverse` with constraints off. The first step of muscle-level analysis after scaling and IK.
* **Static optimization** (`myosuite.biomechanics.static_optimization`): muscle activations that reproduce a motion's inverse dynamics, minimising the sum of squared activations with MuJoCo's own force-length-velocity muscle model at each frame, reserve actuators on every dof (residuals on free joints) and the joint couplings' forces as free multipliers, as in OpenSim's static optimization. `StaticOptimizer` solves one frame at a time with a warm-started OSQP problem, so the same code runs on recorded clips and on a live stream (myoArm about 1 kHz, MyoFullBody 40-160 Hz on one CPU core). Each dof's reserve defaults to 0.005 of its peak actuator torque (`reserve_fraction`): 1-4 N m at MyoLeg's hip, knee and ankle, about 5 mN m at MyoHand's fingertips. On tutorial 3.3's former MyoHand trajectory, OpenSim's fixed 1 N m reserves carry 67 % of the joint torques and the scaled ones 26 %; smaller fractions leave that share at 25 % (a muscle is at full activation in a quarter of the frames), so it marks torques the hand's muscles cannot produce. `StaticOptimizer.config` holds the weights as solved.
* **Ground reactions without force plates:** `StaticOptimizationConfig(contact_forces=True)` adds contact forces at MuJoCo contacts with world-fixed bodies (floor, chair, table) within `contact_distance` to the static optimization, on MuJoCo's friction pyramid (pushing only, friction-limited), with a capacity that fades with the gap; residuals are then penalised. `StaticOptimizationResult.contact_force` gives the world-frame contact force on each body and `contact_qfrc` its generalized force. Standing MyoLeg: 99.9 % of body weight, evenly between the feet; a retargeted KIT walk on MyoFullBody shows the double-hump vertical force (1.32 / 0.77 / 1.25 body weights). `contact_distance` stays 1 cm: OpenSim's subject01 walk floats 8-10 cm above the floor on the unscaled MyoLeg, and lowering its root until the lowest foot touches the floor cuts the root residual from 1.02 to 0.11 body weights RMS (0.04 with 1 cm of penetration), while a 5 cm reach puts up to 0.15 body weights on feet 1.5 cm or more off the floor.
* **Per-frame activation bounds in static optimization:** `StaticOptimizer.solve(max_activation=..., min_activation=...)` bounds each actuator's activation for one frame within its own range, e.g. caps at `1 - MF` of a fatigued muscle (the load moves to synergists and then to the reserves) or the activations that activation dynamics can reach. The live shadow model that uses them lives in [M-Colley/myosuite-shadow](https://github.com/M-Colley/myosuite-shadow).
* **OpenSim motions on MyoSuite models** (`myosuite.biomechanics.opensim_motion`): `read_opensim_motion` reads `.mot` / `.sto` files (OpenSim and SIMM headers), and `opensim_motion_to_qpos` maps their coordinates onto a model's joints by name (gait2392's knee sign flipped, couplings projected) and the six pelvis coordinates onto the free root (body-fixed z-x-y rotations, Y-up ground into the Z-up world). On OpenSim's subject01 walk mapped onto MyoLeg, the pelvis axes stay within 2.8 deg (mean) of the ASIS and sacral markers.
* **Uncertainty bands for muscle estimates** (`myosuite.biomechanics.uncertainty`): `static_optimization_bands` repeats kinematics, inverse dynamics and static optimization on Monte Carlo samples of tracking noise, per-muscle strength and per-segment mass (log-normal, mean 1) and returns quantile bands of activations, forces, reserves, joint torques and contact forces next to the nominal solution; reserve, residual and contact weights stay the nominal model's in every sample. On the elbow, 90 % bands hold subjects drawn from the strength prior at the rate finite sampling predicts.
* **DynSyn muscle synergies for PPO** (He et al., ICML 2024, [arXiv:2407.11472](https://arxiv.org/abs/2407.11472)) as the method project [`training/dynsyn`](training/dynsyn) ([#572]): `python -m myosuite_dynsyn.groups` groups a task's muscles by how their lengths change together under random joint motion, and `python -m myosuite_dynsyn.train` trains the registered mjlab task with one action per group, optionally plus bounded per-muscle corrections that grow during training (`--max-amplitude`, `--start-steps`, `--ramp-steps`). Install it next to MyoSuite with `pip install "git+https://github.com/MyoHub/myosuite.git@v3.1.0#subdirectory=training/dynsyn"`. MyoSuite itself gets only the playback side: `myosuite.utils.action_map` (the `ActionMap` protocol, the `DynSyn` map, the CPU `ActionMapWrapper`, and `trained_action_map` / `load_policy` for checkpoints; no torch or mjlab at import) and the mjlab action term `ActionMapActionCfg` in `backends/mjlab/tasks/mdp/action_map.py`. Checkpoints record their map (`action_map` in their `infos`; `write_manifest(..., action_map=)` for `manifest.json`), so `scripts/eval_mjlab_policy.py` plays them on both backends without `training/dynsyn`. `load_rslrl_policy` refuses checkpoints that record a map unless `action_map_applied=True`; mjlab's own `play` and `train`, and `scripts/train_mjlab.py`, don't check and read them as per-muscle actions. No registered env changes.
* **Role-aware ChaseTag 1v1 teacher player.** `ChaseTagSteeredPair` walks `amathislab/mm-10m-2` on the existing 8-bin walk clips. Both agents look at each other; the chaser walks toward the opponent and the runner walks away. Headings turn off the ±6 m fence (and root XY is clamped) so walkers stay inside the arena ([#587]; `myosuite.integrations.musclemimic.steered_teacher`). Scored FBVs observation (546-d) is unchanged. `mm-10m-2` needs musclemimic_models 1.0.5.
* **ChaseTag teacher from a myoSuperMimic tracker** (`training/chasetag_teacher`, a self-contained training project): a tracker trained with `training/supermimic` on `myofullbody`, steered toward or away from the opponent by motion matching over KIT locomotion clips, and distilled by DAgger into a yaw-canonicalised 546→354 student whose ONNX takes the raw scored observation. `chasetag_teacher.directional` distils the same teacher into a directional walker on `myofullbody` (a 528-d observation with the commanded heading in the walker's yaw frame; `scripts/dagger_directional.py`) and exports a walker as a ChaseTag player (`export_chasetag_onnx`). No clips are shipped; the tutorials download the tracker, the walker and the student from the baselines repo.
* **`MYOSUITE_BASELINES_DIR`:** `download_baseline_file` returns `<folder>/<filename>` when that variable names a local folder laid out like the baselines repo and the file is there, instead of downloading it, e.g. to test baseline files before they are uploaded. Unset, nothing changes.
* **Baseline for the scored 1v1 game:** `onnx/chasetag_fbvs_baseline.onnx` in the `myohub/myosuite-3-baselines` Hugging Face repo (`myosuite.core.hf_io.download_baseline_file`) (546 -> 354; `docs/baseline_checkpoints.md`).
* **Configurable fatigue rest threshold:** `CumulativeFatigue`, `TorchFatigueState` and `TorchFatigueState.from_mj_model` take `rest_threshold=` (and `set_RestThreshold`), the command at or below which 3CC-r applies the rest-recovery multiplier `r`. With noisy excitations estimated from body tracking, a threshold above the noise floor lets a relaxed muscle rest. It must lie in `[0, 1)`; the default stays `FATIGUE_REST_THRESHOLD = 0.01`, so every registered env is unchanged. The experimental JAX step keeps 0.01.
* **Fatigue on a subset of muscles:** `CumulativeFatigue`, `TorchFatigueState.from_mj_model` and `FatigueWrapper` take `muscles=` (actuator names or ids). Only those muscles fatigue, with their usual per-group F/R/r; the other excitations pass unchanged. A non-muscle actuator raises `ValueError`. The default (`None`, every muscle in model order) behaves as before. mjlab twins follow the CPU wrapper through the new `MyoActionCfg.fatigue_muscles`.
* **`myoFullBodyWaypoint-v0`: ordered waypoints for the MyoFullBody, on the CPU and on mjlab.** A random 4-waypoint
  route is drawn at every reset; the reward pays progress toward the active waypoint, +1 per arrival and -10 on a fall
  (so ending early never pays); the observation has no world `x, y` and gives the next waypoints in the heading frame.
  `myosuite.envs.waypoint.WaypointEnv` takes any scene (`model_recipe`/`model_path` plus an `MjSpec` `edit_fn`, or a
  compiled model) and a typed `WaypointTaskCfg`; the goal terms (`myosuite.terms.waypoint`) are shared with the twin.
  Instances are customized through `EnvConfig.task_kwargs` on the CPU and on mjlab without registering course ids
  (XML scenes replace the default recipe; seeded construction is supported). Resets, also the twin's, start with the
  knee mechanism on its joint couplings, and the waypoint reference planner projects its frames the same way.
  The `musclemimic_fullbody` recipe now builds through `build_from_recipe` (its spec carries the CPU timestep).
* **Terrain tracking in MuscleMimic**, credited to TERRA-4B (`myosuite.integrations.musclemimic`): the TERRA actor, its observation (heightmap, reference
  goal) and NumPy inference, plus a planner that walks a clip along waypoints. Tutorial 4.4 drives TERRA through a
  programmatic obstacle course.

* **Checkpoint manifests record the `musclemimic_models` release** for envs whose body comes from that package (MuscleMimic, full-body directional locomotion, full-body waypoints). Releases differ in physics but not in the env contract, so the contract hash cannot tell them apart; `checkpoint_models_version()` now reads the release from a local checkpoint's `manifest.json`, and `download_baseline_file` fetches the folder's manifest with the file. Manifests without the field, and code that ignores it, behave as before.
* **Newton compatibility probes ([#531]):** an informational CI workflow (`.github/workflows/newton-probe.yml`, on release pull requests and by hand) converts the reference models with Newton (`.github/newton_probe/newton_compat_probe.py`) and compares matched CPU/CUDA trajectories with MuJoCo (`newton_dynamics_probe.py`), with source identity maps, mutation checks and versioned reports; results in `docs/source/newton_validation.rst`. The trajectory probe gives `SolverMuJoCo` each reference model's integrator and maps the DoFs of joints Newton merges (Newton main, 1.8.0rc1) back to their source joints by name and DoF order. With [Newton PR 5029](https://github.com/newton-physics/newton/pull/5029) and [Newton PR 5030](https://github.com/newton-physics/newton/pull/5030), on Newton main, all twelve authored/normalized cases convert with every muscle and length range; the default changes for masses, options, contacts and margins remain in [Newton PR 4903](https://github.com/newton-physics/newton/pull/4903), and strict name/force comparisons and several trajectory cases still fail ([Newton issue 4904](https://github.com/newton-physics/newton/issues/4904), [MuJoCo-Warp issue 1835](https://github.com/google-deepmind/mujoco_warp/issues/1835), [#563]). Newton remains outside the supported CPU and mjlab backends.

### Changed

* **The 3CC-r fatigue model moves to `myo_sim` (`myo-sim==0.2.5`, [#652]).** Fatigue extends the muscle dynamics, so it now lives with the models, next to the joint couplings: `myo_sim.physics` holds `fatigue` (`CumulativeFatigue`, `TorchFatigueState`, `three_cc_r_step`, `MUSCLE_FATIGUE_PARAMS`), `fatigue_jax`, `muscle_groups` and `joint_coupling`. `myosuite.physics.fatigue`, `myosuite.physics.fatigue_jax`, `myosuite.core.muscle_conditions` and `myosuite.core.muscle_groups` re-export them, so imports keep working, and NumPy, eager torch and JAX results are bit-identical. New with it: on CUDA, `TorchFatigueState` fuses its step into one kernel with `torch.compile` (`torch_three_cc_r_step`; switch `MYOSUITE_FATIGUE_COMPILE` or `MYO_SIM_FATIGUE_COMPILE`, eager fallback where compiling fails); compiled and eager steps agree to float32 round-off. Sarcopenia stays in `muscle_conditions`.
* **`myoChallengeChaseTagFBVs-v0` loads its gait clip only when a shaping weight is nonzero.** The steered config's gait/steering term (`w_gait_jpos`, `w_gait_jvel`, `w_steering`) downloaded its reference clip from a gated Hugging Face dataset on the first step, even with all three weights at 0, where the term adds nothing. It now skips the term and the download then, so the game runs without that dataset when built with `task_config=ChaseTagVsFullbodySteeredTaskConfig(w_gait_jpos=0.0, w_gait_jvel=0.0, w_steering=0.0)`. The registered defaults, observations and score are unchanged.
* **Tutorial 5.4 on `myofullbody` with a myoSuperMimic walker ([#663]).** It no longer behaviour-clones MuscleMimic's `mm-10m-2` on the `musclemimic_models` body (`myoFullBodyDirectional-v0`): it distils the steered myoSuperMimic teacher of `training/chasetag_teacher` (trained on MuscleMimic's 972 KIT training clips retargeted onto `myofullbody`) into a directional walker by DAgger, evaluates it with the tutorial's protocol (8 headings × 10 seeds × 200 steps) and renders it. The walker's 528-d observation keeps the old slots but gives the heading in the walker's yaw frame, so the earlier walkers (`policy_bc_best.pt`, `policy_heading_table.pt`) do not load. Training the walker needs the retargeted KIT clips (from your own AMASS download with `scripts/mimic/retarget_amass.py`); without them the tutorial evaluates the published walker.
* **Inverse kinematics moved to `myosuite.biomechanics.inverse_kinematics`**, next to the other biomechanics tools in `myosuite/biomechanics/` (NumPy, SciPy and MuJoCo only). `myosuite.physics.inverse_kinematics` re-exports it.
* **Baseline downloads try the patch-release tag, then the minor-release tag, then `main`** (`v3.1.0`, `v3.1`, `main` for this release), so a patch release can ship changed baselines without changing those of earlier releases. `download_baseline_file` and `download_baseline_checkpoint` treat a file that is missing from a tag like a missing tag, so baselines added after a release's tag (such as the ChaseTag ONNX) download without pinning a revision.
* **`mujoco<4`, `mujoco-warp<4` and `mujoco-mjx<4`.** MuJoCo 4 changes how spatial tendons use side sites, which moves some muscle paths in the models, so this release stays on MuJoCo 3. The `[mjx]` extra caps `mujoco-mjx` as well: `mujoco-mjx` 4.0 depends on `mujoco-core` 4.0, which installs its `mujoco` module over MuJoCo 3's, and `mujoco.mjx` then fails to import.
* **The `[mjx]` extra no longer installs `playground`.** `playground` 1.0 (2026-11-06) is a rewrite on PyTorch, `reaf-sim` and MuJoCo Warp with no JAX/MJX API, and its JAX line stays at 0.2.0. The MJX backend now carries the few pieces of 0.x it used: `State`, the substep loop and the brax auto-reset wrapper. So it works with `playground` 0.x, 1.0 or none installed.
  - Import `wrap_for_brax_training` and `State` from `myosuite.envs.myo.backends.mjx.brax_env` instead of `mujoco_playground`. The module carries playground's Apache-2.0 notice. Rollouts through it are bit-identical to 0.2.0's.
  - `[mjx]` lists `warp-lang>=1.11` (for `mjx_impl="warp"`) itself, which `playground` 0.2.0 used to bring.
* **`motorFinger*` motor gears come from `myo_sim` 0.2.4.** `myo-sim` moves to 0.2.4, whose `motorfinger_v0.xml` has gears of 160/80/80/160/160 (`extn`, `adabR`, `adabL`, `mflx`, `dflx`). The `motor_finger` recipe loads that XML as it is and no longer scales it, so the four `motorFinger*` envs go from 80/20/20/40/40 to these gears. Their dynamics change while observations, actions and control step stay the same; checkpoints trained on the earlier gears no longer apply (`docs/baseline_checkpoints.md`).
* **ChaseTag 1v1 (`myoChallengeChaseTagFBVs-v0`) win conditions.** Tag (planar pelvis distance ≤ 0.5 m) or a pursuer fall ends the episode; timeout with no tag is a runner win. A runner fall does not stop play — the pursuer can still tag the body on the ground. Boxing/fencing still end on any fall. P1 ChaseTag is unchanged.
* **Dependency floors.** `filelock` is at least 4.2.5 on Python 3.11 and newer, and stays on 3.25.2 for Python 3.10 (4.x requires 3.11, and later 3.x releases add advisories). `certifi`, `gitpython`, `msgpack`, `setuptools`, and `black` move to releases that clear current advisories. Pillow stays `>=10.1.0,<13`: 13.0.0 is the first release that clears the image advisories, and current gradio still requires `pillow<13`.
* **mjlab PPO defaults of the muscle tasks bound the action std ([#566]).**
  - The runner configs build their Gaussian policy from the new `muscle_gaussian_distribution_cfg()` (`tasks/rl.py`),
    which keeps the std in `std_range=(0.05, 1.0)` with `ProjectedGaussianDistribution` (`tasks/distribution.py`).
    It projects the std parameter onto the range before every forward pass. Unlike rsl_rl's own `std_range` clamp,
    which has no gradient at or beyond a bound, this keeps the std trainable at the bounds. The checkpoint key
    (`distribution.std_param`) is unchanged, and `init_std` must lie strictly inside the range.
  - These configs are `myo_ppo_runner_cfg` (pose, reach, leg, torso, and the motor-driven `motorFinger*` tasks, whose
    actions are clipped to [-1, 1] before the linear map to `ctrlrange`), `default_mimic_clip_on_policy_runner_cfg`
    (MuscleMimic, and the SAR tasks of tutorial 5.5 that register with it), ChaseTag FBP2, table tennis and the elbow
    benchmark config.
  - MuscleMimic (with those SAR tasks), ChaseTag, table tennis and the elbow config also start at std 0.5 (was 1.0)
    and use an entropy bonus of 0.001 (was 0.01), the values pose and reach already used (`MUSCLE_ENTROPY_COEF`).
  - Pose, reach, leg, torso and `motorFinger*` training changes too, since their std was unbounded before. In a
    `myoElbowPose1D6MRandom-v0` run without the bound, the smallest std fell below 0.05 after 220 iterations, with the
    return already flat, so longer runs now train partly at the floor.
  - Why: once a control saturates, its return no longer depends on its std, and the entropy bonus is the only
    systematic gradient left on it. Adam normalizes the gradient's scale, so the std rises by up to the learning rate
    per update. The noise of PPO's surrogate gradient makes the rise smaller: in a simulation of saturated muscles at
    the MuscleMimic minibatch size (6144 samples), 0.49 of the learning rate with entropy 0.01 and 0.06 with 0.001. A
    2B-step `myoMimicFullbody-v0` run (entropy 0.01) ended at std 14, with 99 % of controls saturated. The bound
    limits this drift; it does not by itself prevent saturated (bang-bang) controls.
  - Training defaults only. Observations, actions and dynamics are unchanged, and published checkpoints load and
    evaluate as before. `load_rslrl_policy` (`eval_mjlab_policy.py --stochastic`) clamps the std to the run's
    `std_range` when its `params/agent.yaml` gives one, as in training. Retraining with the new defaults can give
    different policies (`docs/baseline_checkpoints.md`).
  - The MuscleMimic config's docstring now describes its actual settings.

* **Fatigue groups and parameters for every muscle of the bundled models.**
  - `_muscle_group` now also strips MuscleMimic's `_left` side suffix, the `a0_`/`a1_` agent prefix of two-agent
    scenes and an `R:`/`L:` side prefix. Before, the MuscleMimic left arm (32 muscles, 63 with fingers) and all 708
    muscles of `myoChallengeChaseTagFBVs-v0` fell back to `Default`, so the two arms fatigued differently.
  - New rows, each cited in `MUSCLE_FATIGUE_PARAMS` and `docs/source/fatigue_validation.rst`: `Trunk` for the 108
    lumbar and abdominal muscles of MyoTorso and the MuscleMimic torso (Frey-Law et al. 2012 trunk fit),
    `Thigh-Hamstring` (Frey-Law et al. 2012 knee fit with r = 15 of Looft et al. 2018; no knee-flexor fit is
    published) and `Hip` (the general fit, now explicit: no hip fit is published, Yang et al. 2025).
  - Regrouped: the forearm rotators `SUP`, `PT`, `PQ` (were elbow extensor, elbow flexor, wrist flexor) use the
    joint-level `Elbow` row; `APL` is a wrist extensor (was flexor); the rotator cuff is labelled as rotators (no
    numeric change).
  - Changes the fatigue dynamics of `myoFati*` envs with torso, hamstring, forearm-rotator or `APL` muscles: torso,
    table tennis, soccer, full-body ChaseTag, leg walk/stand, arm reach, bimanual, relocate and the hand envs
    (`docs/baseline_checkpoints.md`).
* **Full-body ChaseTag uses only myo_sim's `myofullbody`.** `myoChallengeChaseTagFBVs-v0` and `myoChallengeChaseTagFBP2-v0` (and its variants) build the released body and no longer use `musclemimic_models`, whichever version is installed. Joints, muscles, observations and actions keep their order and size, but the dynamics change (passive joint parameters and equalities differ), so policies trained on the MuscleMimic body should be re-evaluated. FBVs starts from the model's `qpos0`. Its reward still reads one reference clip from the `amathislab/musclemimic-retargeted` dataset. Checkpoint manifests of these envs no longer record a `musclemimic_models` release.
* **Full-body ChaseTag lasts 10 s instead of 20 s** (`myoChallengeChaseTagFBVs-v0`, `myoChallengeChaseTagFBP2-v0` and its variants; 1000 control steps). Scores rescale with the limit: a tag after 3 s scores 0.70 instead of 0.85. The myoLeg ChaseTag envs stay at 20 s.
* `myoLegDirectionalForward-v0` and `myoLegDirectionalBackward-v0` swapped names. The leg model faces `-y`, so the
  old "forward" task (`heading_dir=(0, 1)`, 1.2 m/s) trained walking backwards and the old "backward" task
  (`heading_dir=(0, -1)`, 1.0 m/s) walking forwards. Forward is now `(0, -1)` at 1.0 m/s and Backward `(0, 1)` at
  1.2 m/s; the baseline checkpoints moved with their task definitions (`docs/baseline_checkpoints.md`).
  `myoLegDirectionalRandom-v0` is unchanged.

### Fixed

* Require patched Pillow >=13.0.0 and filelock >=4.2.5 on Python >=3.11,
  including pip installs, and refresh the dependency lock and waypoint tutorial
  Pillow pin. Python 3.10 retains known advisories because the fixed upstream
  releases require Python >=3.11; see the installation guide.

* **mjlab waypoint resets preserve the initial route distance.** Clearing the previous step's state no longer zeros the new route's distance through an aliased tensor, preventing a spurious negative progress reward after reset.

* **`myoFingerReachRandom-v0` and `motorFingerReachRandom-v0` targets on MuJoCo 3.12 and newer.** The table of reachable targets checked joint types with a comparison that is always false from MuJoCo 3.12, so no joint was sampled and every target sat at the fingertip's start. Both envs, on the CPU and in mjlab, now sample the full table on every version.
* **MuscleMimic checkpoints load on JAX ≥ 0.10.** `load_local_policy_artifacts` restored the Orbax `train_state` without a target, so Orbax rebuilt each array's sharding from the device name saved in the checkpoint (`TFRT_CPU_0` for `amathislab/mm-10m-2`), which JAX 0.10 renamed to `cpu:0`. Every MuscleMimic policy load (tutorials 5.1, 5.4 and 5.5, `myosuite-musclemimic-fullbody-eval`, `export_onnx --framework orbax`) failed with `Device TFRT_CPU_0 was not found in jax.local_devices()`. It now restores against the checkpoint's own metadata placed on the CPU device ([#614]).
* **Motion clips load without pickle:** `load_motion_clip`, the CPU Mimic clip env and the full-body observation adapter open `.npz` files with `allow_pickle=False` (unpickling a downloaded file can run code). Names stored as bytes now read as text instead of `"b'name'"`, and a pickled name array is refused with instructions for re-saving it. SAR synergy metadata is written as strings, and older folders still load ([#522]).
* **Pen twirl shows success on the target pen:** `myoHandPenTwirlFixed-v0` / `myoHandPenTwirlRandom-v0` add a `target_ball` site on the target pen that turns green while the task is solved and red otherwise, as in die reorientation. The yellow `eps_ball` (the pen's position goal and drop radius) moves to the hidden site group 4, so it no longer covers the pen being twirled ([#136]). Observations, rewards and dynamics are unchanged; the model gains one site.
* **Resampled terrain is drawn in every renderer:** the rough/hilly/stairs leg walks, ChaseTag and RunTrack upload the terrain heightfield to the live renderers after each reset (`MyoGymnasiumEnv._upload_hfield_to_renderers`). Render contexts copy heightfields when they are created, so the `mj_render()` window, `render()` frames and cached offscreen videos showed the first episode's terrain while the physics used the new one ([#307]). Observations and dynamics are unchanged.
* Fixed initial fatigue arrays retain their requested values across CPU episodes. `CumulativeFatigue.reset` copies `fatigue_reset_vec` into owned state. Stepping previously mutated writable NumPy arrays supplied by callers and failed on read-only arrays.
* **`make_env(..., backend="mjx")` builds MyoSuite's MJX envs.** It loaded them from `mujoco_playground.registry`, which only knows playground's own envs, and `register_task(..., backends={"mjx"})` called `registry.register_environment`, which no playground release has. With the real package, both failed (`Env ... not found`, `AttributeError`). MyoSuite's registry now keeps the MJX twins of `register_task`, and `make_env` builds them or the `Mjx*-v0` envs.
* **`scripts/train_mjlab.py --help` works when piped or redirected on Windows:** such a stdout uses the ANSI code page (e.g. cp1252), which cannot encode the `→` that the help prints from mjlab's docstrings, so the script exited with `UnicodeEncodeError`. Characters the stream cannot encode are now escaped (`\u2192`), as Python already does on stderr. Output that encoded before is unchanged.
* **Parallel env builds on Windows share the generated model XMLs safely:** processes that build envs at once with an empty temp dir (SB3 `SubprocVecEnv` workers on first use, `pytest -n`) could fail with `PermissionError: [WinError 5]` while writing a patched model XML, or MuJoCo could read it as an empty file. A patched XML another process already wrote is now kept instead of replaced, and Windows' brief refusals are retried (`asset_path_resolver.write_atomic`). `materialize_recipe_xml`, which writes the mjlab and MJX hand model, writes atomically too, and its default file is named by its content (`<tempdir>/myosuite_recipes/<name>_<digest>.xml`). Models, observations and dynamics are unchanged.
* **Long fatigue steps recover instead of fatiguing: the 3CC-r step is exact for any `dt`.** `CumulativeFatigue.compute_act`, `TorchFatigueState.step` and the JAX `cumulative_fatigue_step` share one closed-form step (`muscle_conditions.three_cc_r_step`). A single explicit step held the start-of-step `MA` for the whole interval, so a long rest passed in one call kept fatiguing the muscle: one 300 s rest step after a 60 s hold at 40 % raised the elbow `MF` from 0.24 to 0.74 instead of lowering it to 0.01. Steps above `1 / F` (about 90 s) also inverted the compartment bounds. The new step integrates `MA` over the step (fatigue accrues with its time integral, recovery decays exponentially) and splits the step where the controller switches regime, at the cost of a few explicit steps whatever the `dt`. `MR` is now `1 - MA - MF`. The registered `myoFati*` envs change slightly at every control step (`MA` and `MF` by up to about 4e-4 per step), so their fatigue trajectories are not bit-identical to earlier builds.
* **MuscleMimic resets start with the knee mechanism on its joint couplings.** Each knee drives the tibia translations and rotations and the patella through `mjEQ_JOINT` polynomials, and the patella polynomials have constant terms, so `qpos0` and the model keyframe leave the patella up to 5.2 cm off its coupling. `myoMimicFullbody-v0` reset there, and MuJoCo pulled the patella back over the first 0.3 s; until then `actuator_moment` described a pose the knee cannot reach (rectus femoris -3.2 mm about the knee instead of +50.3 mm). `MyoGymnasiumEnv.reset` now puts every coupled joint on its polynomial, with its velocity along the coupling, before `mj_forward` (`myosuite.physics.joint_coupling`, for NumPy and Torch). This changes the reset state of `myoMimicFullbody-v0` and `myoFullBodyDirectional-v0`; `myoMimicBimanual-v0` was already on its couplings. The mjlab tasks reset the same way: the MuscleMimic keyframe and RSI clip frames (also of the SAR and directional SAR tasks). `MuscleMimicClipEnvV0` projects its clip frames too. Clip starts were further off: the retargeted clips of `amathislab/musclemimic-retargeted` (the directional env's and the `walking_medium06` baseline's) keep the `musclemimic_models` 1.0.5 sign of two left-knee couplings, so on the default 1.0.6 their `knee_angle_rotation3_l` started up to 0.5 rad off; the clip references in observations and rewards are unchanged. The leg envs follow in the next entry; the MyoChallenge envs are unchanged. The observation, action and reward definitions are unchanged; see `docs/baseline_checkpoints.md`.
* **Leg resets start with the knee mechanism on its joint couplings.** The leg model also drives each knee's tibia translations and rotations and its patella from the knee angle, but walk keyframes 2 and 3 set the coupled joints of both knees to the values of a 0.46 rad knee angle while the knees are at 1.23 and 0.09 rad. `myoLegWalk-v0` and the rough, hilly and stairs walks therefore started with the bent knee's patella rotation 0.74 rad off its coupling, and moving 3.6 rad/s off it. The reset noise of `myoLegStandRandom-v0` moved the coupled joints too (up to 0.18 rad), and keyframe 0 of the directional walks is 3.5e-5 off. `LegWalkEnvV0`, `LegTerrainEnvV0`, `LegReachEnvV0` (before it places its targets) and `ModularTaskEnv` now project with `MyoGymnasiumEnv._project_joint_couplings` before `mj_forward`. Their mjlab twins project in `reset_to_cpu_state`, which now takes the CPU model's couplings (`couplings=CompiledModelInfo.couplings`). This changes the start state of these ids and of their `myoFati`/`myoSarc` variants, and the parity baselines of `myoLegWalk-v0` and `myoLegRoughTerrainWalk-v0` are regenerated. `test_joint_coupling.py` now checks MuJoCo's equality residuals after `reset` for every registered env, with the MyoChallenge envs as expected failures, and `test_mjlab_cpu_twins.py` checks the twins. The observation, action and reward definitions are unchanged, but the published `myoLegWalk-v0` checkpoint, trained from the old start, falls from the new one; see `docs/baseline_checkpoints.md`.

[#136]: https://github.com/MyoHub/myosuite/issues/136
[#307]: https://github.com/MyoHub/myosuite/issues/307
[#522]: https://github.com/MyoHub/myosuite/pull/522
[#531]: https://github.com/MyoHub/myosuite/pull/531
[#540]: https://github.com/MyoHub/myosuite/pull/540
[#563]: https://github.com/MyoHub/myosuite/issues/563
[#566]: https://github.com/MyoHub/myosuite/issues/566
[#572]: https://github.com/MyoHub/myosuite/pull/572
[#587]: https://github.com/MyoHub/myosuite/pull/587
[#588]: https://github.com/MyoHub/myosuite/pull/588
[#607]: https://github.com/MyoHub/myosuite/pull/607
[#613]: https://github.com/MyoHub/myosuite/pull/613
[#614]: https://github.com/MyoHub/myosuite/pull/614
[#616]: https://github.com/MyoHub/myosuite/pull/616
[#617]: https://github.com/MyoHub/myosuite/pull/617
[#652]: https://github.com/MyoHub/myosuite/pull/652
[#663]: https://github.com/MyoHub/myosuite/pull/663

## [3.0.0] - 2026-10-07

Changes since the last official release, **v2.12.2** (2026-05-06). `git log v2.12.2..v3.0.0` has the
full commit list.

### Highlights

* **One task, three execution paths, enabling massive GPU parallelization and training speed-ups.** The same `env_id` runs on the **CPU** (Gymnasium: playback, debugging, Stable-Baselines3), on **mjlab** (MuJoCo Warp + RSL-RL: thousands of parallel environments on one GPU) and on an **experimental MJX** (JAX) path. Training on the GPU is the big speed-up of this release: one RTX 5090 steps 20,000-38,000 muscle-driven environments per second (full-body MuscleMimic with 354 muscles, 1024 envs: 19.8k steps/s; the 2-billion-step MuscleMimic run finished in about 30 hours), where one CPU thread steps the much smaller hand, leg and arm tasks at about 1,000 steps/s (measured: 1.4k hand reorient, 1.3k leg walk, 0.8k arm reach). CPU and mjlab share the observation, action and timing contract, so a policy trained on the GPU can be replayed on the CPU.
* **Trained baseline policies.** Ready-to-use policies for 36 environments (pose, reach, leg walking, torso and the MuscleMimic full body) with evaluation videos on Hugging Face (`myohub/myosuite-3-baselines`), downloaded automatically by the tutorials and `eval_mjlab_policy.py` and loadable on both the CPU and mjlab backends. Success rates are listed in `docs/baseline_checkpoints.md`. Each checkpoint folder carries a `manifest.json` with a hash of the env contract (observation and action shapes, control step): MyoSuite warns when a downloaded policy no longer matches its env, and downloads the checkpoints of the repo tag that matches your release (`v3.0`, ...), falling back to `main`.
* **MuscleMimic support.** Full-body and bimanual MuscleMimic environments
  (`myoMimicFullbody-v0`, `myoMuscleMimicFullbody-v0`, `myoMimicBimanual-v0`,
  `myoMuscleMimicBimanual-v0`, `myoFullBodyDirectional-v0`), loaders for the MuscleMimic
  checkpoints and retargeted motion datasets from Hugging Face, the `myosuite-musclemimic-fullbody-eval`
  tool, and tutorials 5.1–5.5 (load a policy, train on CPU/JAX and with mjlab, directional
  locomotion, SAR).
* **Modular task framework.** A new task needs a `TaskSpec`/`EnvSpec`, term functions and a
  `ModelBuilder` recipe, without subclassing an environment class. Term functions (observation, reward,
  action) are backend-agnostic; `ModelBuilder` composes models from fragments, recipes and pre-built
  `MjSpec` fragments; a data-driven `TaskConfig` environment covers simple tasks.
* **mjlab twins of the basic suite (118 env ids).** Pose, reach (hand, finger, arm, elbow, motor finger),
  hand numeral poses, torso (incl. exosuit) and leg tasks (walk, directional, stand, terrain), each
  with sarcopenia, fatigue and reafferentation variants where the CPU env has them. Twins are built from
  the CPU registration and covered by step-parity tests.
* **Training and evaluation tooling.** Shared PPO defaults for muscle tasks, an `Episode_Metrics/success`
  metric on every twin, `train_mjlab.py` that stops early once the deterministic policy succeeds,
  `eval_mjlab_policy.py` (success rate, return, grid videos on both backends), and ready-made
  policies with evaluation videos on Hugging Face (`myohub/myosuite-3-baselines`).
* **`myo_sim` as a pip package** (replacing the git submodule); models are composed from it and the
  hand, arm and leg orientations were re-calibrated.
* **Muscle conditions.** Muscle-group- and sex-specific fatigue parameters from the literature, a torch
  fatigue model with CPU parity, episode-persistent and resumable fatigue states, spec-level sarcopenia
  and reafferentation.
* **Muscle conditions as wrappers, one entry point.** Motor noise, fatigue, reafferentation and sarcopenia are
  wrappers instead of env kwargs, and `make_env(EnvConfig(env_id, features=...))` builds the CPU env or the mjlab
  twin with the same features, episode length and control step. `from myosuite import make_env` is the documented
  way to build an env (`gym.make` still works).
* **The full MyoChallenge suite as Gymnasium environments** (21 ids): Baoding, Bimanual, ChaseTag
  (P1, P2, P2eval, full-body P2, 1v1 full-body), Die Reorient, OSL run, Relocate, Soccer and Table
  Tennis, with mjlab versions of the ChaseTag full-body and Table Tennis tasks.
* **Tutorials and documentation.** 20 notebooks in five numbered tracks (basics, training,
  analysis, musculoskeletal modelling, MuscleMimic) with companion files in `tutorials/files/X.Y/`;
  documentation by audience, an environment reference, backend-parity and baselines pages, and a
  developer wiki.
* **Installation.** `uv` installation and CI, Python 3.10–3.14, MuJoCo 3.7 or newer (no official floor, but older versions are not maintained).

### Added

* **Modular framework:** `TaskSpec`/`EnvSpec` registry, `ModelBuilder` (`attach_fragment`, `attach_spec`, recipes, `myo_sim` compose pipeline), shared term functions and data-driven `TaskConfig` environments ([#406]).
* **MJX backend** (experimental) with env classes for pose, reach, walk and mimic tasks ([#354]).
* **mjlab backend and tasks:** pose, reach, torso exosuit, leg (stand, terrain, walk, directional) and Table Tennis twins; `Episode_Metrics/success` on every twin; shared PPO defaults; vectorized Table Tennis contact detection ([#406]).
* **MyoChallenge suite** as Gymnasium envs: P1 envs, leg-directional and 1v1 ChaseTag, full-body ChaseTag baselines ([#406], [#101]).
* **MuscleMimic:** full-body and bimanual envs, checkpoint and motion loaders, tutorials 5.1-5.5; multi-clip training (`register_mimic_mjlab_tasks_with_clip` takes several clips); reusable full-body viewer camera `mimic_viewer_cfg` ([#406], [#436], [#475]).
* **Training and evaluation tools:** `eval_mjlab_policy.py` (CPU/mjlab rollouts, grid videos, `--stochastic`), `train_mjlab.py` early stop on success, default-policy checkpoints and videos on Hugging Face (`myohub/myosuite-3-baselines`) ([#406], [#478]).
* **SAR synergies re-extracted on the current envs** and installed in `tutorials/files/2.3/SAR_pretrained/`; SAR-RL and RL-E2E reach the same success on locomotion, and SAR is not consistently ahead on manipulation (2 of 6 seeds).
* **MuscleMimic baseline:** a single-clip walking policy (2B steps; 86% of episodes reach the clip end) on Hugging Face, see `docs/baseline_checkpoints.md`.
* **Fatigue:** muscle-group- and sex-specific fatigue parameters from the literature (Rakshit et al. 2021; Frey-Law et al. 2012), episode-persistent and resumable states, torch 3CC-r parity with the CPU model ([#406], [#421], [#491]).
* **Targets:** `GoalSpec(target_type="site_positions")` samples per-episode targets from per-site ranges on CPU and MJX (mjlab helper `site_position_command_cfg`); `MotionClip` carries optional per-frame `weights` (#410).
* **Muscle-command wrappers:** `MotorNoiseWrapper` (signal-dependent + constant Gaussian noise on muscle excitations, `MotorNoiseCfg.van_beers_2004()`), `FatigueWrapper`, `ReafferentationWrapper` and `SarcopeniaWrapper`; each installs a stage of the env's action pipeline, run by priority (`map -> noise -> fatigue -> reroute`), also on the mjlab twins; `ExcitationStageWrapper` adds portable custom stages (CPU env and mjlab twin) and `CtrlStageWrapper` env-aware CPU ones; they run after the built-in stages in installation order, or at an explicit `order` to insert one earlier (two equal explicit orders raise a `StageOrderWarning`) ([#488], [#502], [#505]).
* **`make_env(EnvConfig(...))`:** one call builds an env on the CPU or on the mjlab twin with the same `features` (muscle-command wrappers, built with `wrapper_spec`), `max_episode_steps` and `num_envs`; the old `EnvConfig` fields (`model`, `scene`, `backend` timing) and `TaskConfig.to_env_config` are removed, as was the unused `config=` argument of `register_env`. `EnvConfig.features` takes wrapper classes, `(class, kwargs)` pairs or specs. `ctrl_dt` is the single timing knob (substeps and decimation follow from it; the `ModularTaskEnv` ids refuse it). The leg-directional twins take features and `ctrl_dt` like the CPU env ([#508]). `TaskConfig` no longer carries features: `muscle_fatigue`, `ActuatorGroupSpec.condition` / `.noise` and `TaskConfig.fatigue_enabled` are removed (use the wrappers; `VariantSpec(features=...)` registers them; `ModularTaskEnv` runs the stages, so the Sarc/Fati TaskConfig ids behave as before, but its additive action noise is replaced by `MotorNoiseWrapper`). A plain `make_env(env_id, backend=..., **kwargs)` works as before. The docs, tutorials, scripts and tests use `make_env` instead of `gym.make` ([#506]).
* **References and citations:** a References page, `CITATION.cff` and citations for the MuscleMimic motion data (AMASS, KIT, GMR, KINESIS) ([#504]).
* **Tutorials and docs:** numbered tracks with companion files in `tutorials/files/X.Y/`, SAR tutorials and pretrained pickles, a fatigue tutorial, quickstarts, environment reference, backend-parity and baselines pages ([#406], [#454], [#455]).

### Changed

* `myo_sim` is a pip package (was a git submodule); hand, arm and torso tasks use the composed models; pinned to 0.2.3 ([#406], [#408]).
* **Thumb CMC joints in `myo_sim` >= 0.2.0:** the two thumb joints exchange name and range (the first CMC joint is `cmc_flexion` with range -0.78 to 0.7, it was `cmc_abduction` with -0.5 to 0.78). This affects the composed hand of the hand pose, reach and reorient tasks and Relocate; `myoHandKeyTurn*`, `myoHandObjHold*` and `myoHandPenTwirl*` keep the legacy order. The published hand baselines were trained and re-evaluated on the new order.
* Basic-suite reward terms run on numpy, JAX and torch ([#406]); Python 3.10-3.14, MuJoCo 3.7 or newer ([#406]).
* **Observations are no longer clipped:** every env declares a float32 `Box(-inf, inf)` (43 envs saturated at ±10). One step contract for every CPU env: float32 observations, validated reward dict, `info` carries the reward components ([#444]).
* **Observations and rewards read the current state:** `step()` runs `mj_forward`, and the mjlab twins refresh with a full forward before rewards and terminations; 53 envs had observed one-substep-old values. Trajectories are bit-identical except OslRun ([#444]).
* **Joint velocities are observed as `qvel * ctrl_dt` on every backend**; the directional-leg twin declares the real 5 ms step ([#437], [#449]). `ElbowPoseTask` also observes the pose error (8 to 9 values) ([#433]).
* **Leg walk actions are `[0, 1]` activations.** `myoLegWalk-v0` and its variants (CPU and mjlab) clip the action to `[0, 1]` and use it as the muscle control; in 2.x the action was in `[-1, 1]` and went through a sigmoid (0 gave 7.6%, +1 gave 92.4%). 2.x walking policies therefore have their negative outputs clipped to 0 and need retraining or a mapping.
* **`motorFinger*` envs use motors with four times the stock gear**, so the pose and fixed-reach tasks are learnable ([#451]).
* **Random finger-reach tasks sample targets the fingertip can reach** (`ReachEnvV0(target_sampling="workspace")`), instead of a box of which only about 55% lies in the workspace ([#452]).
* **`myoArmReachRandom-v0` and `myoHandReachRandom-v0` no longer start episodes beyond `far_th`:** 16.5% (arm) and 97% (hand) of the resets used to end at step 2. `far_th` is now 1.3 (arm) and 0.075 (hand), also for the variants, the mjlab twins and MJX. The published arm policy rises from 67.0% to 76.5% deterministic success; the hand policy is unaffected ([#494], [#496], [#497]).
* **Unknown `obs_keys` raise** a `KeyError` listing the available keys (CPU envs and mjlab pose/reach/stand/walk twins; they were silently dropped), and SAR reorient honours `obs_keys`. The Relocate ids observe every hand joint (`hand_qpos` missed `md5_flexion_r`; P1 156 to 157 values), and `hand_qpos_corrected` is available again ([#477]).
* **`myoChallengeChaseTagFBP2-v0` is one task on both backends** (537-d `chasetag_obs`, 0.01 s control step, CPU rewards on mjlab) ([#456]).
* **CPU `myoMimicBimanual-v0` and `myoMimicFullbody-v0` are the CPU half of their mjlab twins:** observation `[qpos, qvel * ctrl_dt, act, site position, target, target - position]` (199 / 684 values), `exp(-2 * mean site error)` reward on both backends. CPU policies trained on these ids need retraining ([#475]).
* **mjlab physics options follow the CPU models** for TableTennis and MuscleMimic ([#457]); **mjlab TableTennis** simulates the CPU scene with once-per-step scoring and per-env randomization ([#458]).
* **MuscleMimic bridge builds its observation on the sim device** (`TorchFullbodyObsAdapter`): 20-80x faster, float32, not bit-identical to the CPU builder (agrees to about 1e-6); `obs_backend="cpu"` keeps the old path ([#486]).
* **Performance and memory:** cached model specs ([#481]), vectorized full-body mimic observation builder ([#482]), faster OslRun step ([#483]), explicit MjData arenas for full-body Mimic and ChaseTag ([#487], [#493]) and the two-agent `myoChallengeChaseTagFBVs-v0` scene ([#498]), `colorednoise` replaces `pink-noise-rl` and `import myosuite` is 2x faster ([#480]).
* **Fatigue dynamics follow the literature:** the rest multiplier `r` acts only at rest (Rakshit et al. 2021; commands up to `FATIGUE_REST_THRESHOLD = 0.01` count as rest, so sigmoid-mapped muscles can rest) and the `Shoulder` row uses the Frey-Law et al. (2012) fit. Retrain policies on the `myoFati*` envs ([#491], thanks @M-Colley).
* **The `muscle_condition`, `fatigue_reset_vec`, `fatigue_reset_random` and `motor_noise` env kwargs are replaced by wrappers.** The `myoFati*`, `myoSarc*` and `myoReaf*` ids are unchanged, and rollouts are identical to the kwarg versions. Build a custom stack with `FatigueWrapper(env, fatigue_reset_random=True)` and the other wrappers, and use `env.set_fatigue_reset_random(...)` instead of `env.unwrapped.set_fatigue_reset_random(...)`; the old kwargs raise a `TypeError` that names the replacement ([#502], [#505]).
* **Randomized die, Baoding P2 and weighted elbow resets refresh collision bounds and inertia** after editing geom sizes and masses (MuJoCo 3.8 and newer cull contacts against stale bounds); the dynamics of these envs differ from earlier builds, so re-evaluate policies and recollect datasets ([#499] review).
* **mjlab walk, Mimic and Table Tennis steps make no host syncs** (GPU stream stalls) in MyoSuite terms, with bit-identical results: walk / terrain twins 34 / 41 per step to 0; Mimic clip mode 33, a 2-clip bank 537 (full body) and random targets 17 to 0 (one reset check on a step that resets an env); Table Tennis P1 / P2 2 / 4 per reset step to 0. `mimic_composite_reward` reports `mean_site_dist` and `solved` per env ([#500]).
* Documentation and developer wiki cut down; tutorials simplified for newcomers ([#406]).

### Fixed

* **Reach and arm models:** arm-reach `IFtip` site back at the fingertip (it sat 1.8 cm short at the DIP joint since `7532d62`; the published arm policy reaches with the fingertip in 64% of episodes without retraining) ([#406]); thumb frozen and digits kept under their metacarpals ([#406]).
* **Muscle conditions:** CPU fatigue activation rate and 3CC-r overshoot ([#421], thanks @M-Colley); per-muscle fatigue parameters for prefixed and side-suffixed names ([#430]); automatic peak force under sarcopenia ([#426]); fatigue/sarcopenia parity between CPU and mjlab ([#406]).
* **Fatigue:** the mjlab twins honour `fatigue_reset_vec` / `fatigue_reset_random`, and `myoFatiElbowPoseTask{Fixed,Random}-v0` now fatigue ([#491]).
* **Challenge envs:** `reset(seed=...)` reproduces the episode ([#438]); Bimanual pillars at the sampled positions ([#441]); TableTennis and SAR reorient fatigue draws from the env RNG ([#442]); TableTennis termination, relaunch and conditions ([#432]), policy action in mjlab ([#428], thanks @M-Colley) and mesh paths on any drive ([#485]); OSL controller `is_running` and `set_motor_param` ([#484]); RunTrack keyframe clamping ([#399]); ChaseTag fall threshold and opponent fall-through ([#406]). The default `render()` of the Soccer, TableTennis and Bimanual envs shows a model camera that frames the agent (`render_camera`, [#323]). The keyframes of `myoarm_bionic_bimanual.xml`, `myoarm_tabletennis.xml`, `myolegs_soccer.xml` and the ChaseTag FBP2 reset keyframe stay inside the declared joint ranges and ctrlranges (no change to the env resets; [#403], with a regression test over the shipped models).
* **mjlab twins register themselves:** `make_env(..., backend="mjlab")` and the mjlab CLIs work in a fresh interpreter, without depending on the order in which tests import things ([#501]).
* **Terminate on MuJoCo instability** in every CPU env ([#423]).
* **SAR:** reorient actions, muscle conditions and stale geometry ([#434]); mjlab SAR action reaches the muscles ([#424], thanks @M-Colley); PCA whitening undone in `SARTorchTransform` ([#425], thanks @M-Colley); the bridge and activation collector ([#459]); tutorial scripts seed SAC and resume ([#455]).
* **MuscleMimic mjlab:** resets, terminations, frame index and SAR task configs ([#436]); follow-ups: per-env target resampling, clip-rate check ([#437]); bimanual lookahead without root terms ([#439]); per-env bridge history and normalizer ([#440]); clip end scored against the last frame, `random_start` honoured ([#475]); bridge excitation mapping and name coverage ([#459]); relative angular velocity in `TorchFullbodyObsAdapter` ([#459]); multi-clip resets of partial envs ([#406]); initial-state joint-name keys and root angular velocity ([#406]).
* **ONNX and SB3 exports** are self-contained and fold `VecNormalize` in ([#427], [#461]); two ONNX-export defects of the mimic MDP ([#407]); `find_checkpoint` skips runs of other envs ([#420]); `eval_mjlab_policy.py` reads the `actor` group ([#445]); `train_mjlab` resume and stop-on-success ([#478]).
* **TaskConfig control step:** a control step is `n_substeps` steps of `sim_dt` on every backend, `BackendConfig` rejects a different `ctrl_dt`, and the CPU `ModularTaskEnv` sets the timestep to `sim_dt` (it scaled `joint_vel` by a `ctrl_dt` it did not simulate); the reach workspace table uses the scene's site ids ([#476]).
* **Challenge scoring and targets:** RunTrack and ChaseTag `get_metrics` score a lost episode with the full `maxTime` again, and Baoding, Relocate, Reorient, Bimanual and TableTennis have a legacy-style `get_metrics`; `PoseEnvV0.update_target()` moves the rewarded target with the observed one; Bimanual refreshes the box inertia and rescales the visual box ([#477]).
* **Wrapped envs forward public attributes** again (`env.mj_render()` after `gym.make`) (#378); the multi-agent env is registered without `TimeLimit` ([#463]); resolved model XML written once ([#462]; files leaked by older versions can be removed with `find myosuite -name '.myosuite_resolved_*.xml' -delete`); `register_all_envs()` is idempotent ([#406]).
* **ReferenceMotion:** interpolation, ghost-body rendering, `examine_policy` records ([#471]); no error when time moves backwards after the last frame ([#471]).
* **ModelBuilder options and rebuilds, full-width clips mapped by joint name, fatigue API** ([#473]); quaternion velocity wrap and wrappers ([#474]).
* **Experimental MJX:** silent corruption and limits ([#465], thanks @M-Colley); stale tests and leg-walk host model ([#443]); reach far check from control step 2 and finger reach reading `far_th` and workspace sampling from CPU ([#497]).
* mjlab command API compatibility and RSI event with `env_ids=None` ([#407]); leg twins' stale root velocity and heading terms ([#406]); walk rotation termination and leg model orientation ([#406]); `.gitignore` no longer hides `myosuite/**/tasks` ([#406]).
* CI, packaging, release workflow and notebook fixes ([#447], [#467], [#478], [#479]).

### Removed

* `ObservationNormalizeWrapper` (unused; SB3 `VecNormalize` and mjlab's normalizer cover it) ([#502]).
* The 2.4 DEP-RL tutorial (the 2023 baseline no longer walks on the current envs); MyoReflex Walk is now 2.4 ([#460], [#468]).
* The myouser-specific mjlab task and helpers (now in the standalone myoInteract repository).
* The MyoDM suite, Boxing and Saber tasks with their shared code, the `composer` package, the legacy `simhive` copies, `myosuite_init`, placeholder `*Modular-v0` registrations, the Walk Backends demo notebook, the stale examine-rollout script, Colab helpers and the unused console scripts `myosuite-musclemimic-fullbody-parity` and `myosuite-musclemimic-mjx-train` ([#406]).
* The local `myosuite/simhive/` asset override. A leftover pre-3.0 copy shadowed the pip `myo_sim` and broke models whose meshes it lacked; assets now come only from the bundled subsets and pip. To work on a local `myo_sim` checkout, install it in editable mode (`uv pip install -e path/to/myo_sim`).

### Dependencies

* MuJoCo 3.7 or newer (no official floor, but older versions are not maintained); `myo_sim` 0.2.3 from PyPI; `huggingface_hub` is a base dependency; `wandb`, `orbax-checkpoint`, `jax`/`brax` pins for the mjlab and MJX extras; security bumps of `gitpython`, `urllib3` and `uv.lock`; SPDX license metadata.
* The `furniture-sim`, `mpl-sim`, `object-sim` and `ycb-sim` git dependencies are gone: the 40 files MyoSuite uses (2.9 MB) are bundled under `myosuite/envs/myo/assets/`, so every dependency installs from PyPI.
* The `musclemimic` extra pins `musclemimic_models==1.0.6`, which fixes the left knee (two coupling polynomials were negated relative to the right knee, so the left tibia rotated -0.25 rad about its axis at 1 rad of flexion where the right one rotated +0.25 rad) and six muscle wraps. MyoSuite's own full-body baseline (`myoMimicFullbody-v0`, walking_medium06) was trained on 1.0.6. `amathislab/mm-10m-2` was trained on 1.0.5: `model_version="1.0.5"` (or `MYOSUITE_MUSCLEMIMIC_MODELS_VERSION=1.0.5`) rebuilds the 1.0.5 model bit-exactly from the installed package, and the tutorials and the playback / eval CLIs do so for that checkpoint (`model_versions.checkpoint_models_version`, [#520]).
* `pink-noise-rl` is replaced by `colorednoise` (`myosuite.utils.colored_noise.ColoredNoiseProcess`; seeded episodes are bit-identical) ([#480]).

### Contributors

Vittorio Caggiano, Florian Fischer, Balint Hodossy, Vikash Kumar, Tatsuki Tsujimoto, Hyoungseo Son,
Cheryl Wang, Mark Colley and Calder Robbins.
A big thanks to all MyoSuite 1.0 and 2.0 contributors, whose work this release essentially builds on!

[#101]: https://github.com/MyoHub/myosuite/pull/101
[#323]: https://github.com/MyoHub/myosuite/issues/323
[#354]: https://github.com/MyoHub/myosuite/pull/354
[#399]: https://github.com/MyoHub/myosuite/pull/399
[#403]: https://github.com/MyoHub/myosuite/issues/403
[#406]: https://github.com/MyoHub/myosuite/pull/406
[#407]: https://github.com/MyoHub/myosuite/pull/407
[#408]: https://github.com/MyoHub/myosuite/pull/408
[#420]: https://github.com/MyoHub/myosuite/pull/420
[#421]: https://github.com/MyoHub/myosuite/pull/421
[#423]: https://github.com/MyoHub/myosuite/pull/423
[#424]: https://github.com/MyoHub/myosuite/pull/424
[#425]: https://github.com/MyoHub/myosuite/pull/425
[#426]: https://github.com/MyoHub/myosuite/pull/426
[#427]: https://github.com/MyoHub/myosuite/pull/427
[#428]: https://github.com/MyoHub/myosuite/pull/428
[#430]: https://github.com/MyoHub/myosuite/pull/430
[#432]: https://github.com/MyoHub/myosuite/pull/432
[#433]: https://github.com/MyoHub/myosuite/pull/433
[#434]: https://github.com/MyoHub/myosuite/pull/434
[#436]: https://github.com/MyoHub/myosuite/pull/436
[#437]: https://github.com/MyoHub/myosuite/pull/437
[#438]: https://github.com/MyoHub/myosuite/pull/438
[#439]: https://github.com/MyoHub/myosuite/pull/439
[#440]: https://github.com/MyoHub/myosuite/pull/440
[#441]: https://github.com/MyoHub/myosuite/pull/441
[#442]: https://github.com/MyoHub/myosuite/pull/442
[#443]: https://github.com/MyoHub/myosuite/pull/443
[#444]: https://github.com/MyoHub/myosuite/pull/444
[#445]: https://github.com/MyoHub/myosuite/pull/445
[#447]: https://github.com/MyoHub/myosuite/pull/447
[#449]: https://github.com/MyoHub/myosuite/pull/449
[#451]: https://github.com/MyoHub/myosuite/pull/451
[#452]: https://github.com/MyoHub/myosuite/pull/452
[#454]: https://github.com/MyoHub/myosuite/pull/454
[#455]: https://github.com/MyoHub/myosuite/pull/455
[#456]: https://github.com/MyoHub/myosuite/pull/456
[#457]: https://github.com/MyoHub/myosuite/pull/457
[#458]: https://github.com/MyoHub/myosuite/pull/458
[#459]: https://github.com/MyoHub/myosuite/pull/459
[#460]: https://github.com/MyoHub/myosuite/pull/460
[#461]: https://github.com/MyoHub/myosuite/pull/461
[#462]: https://github.com/MyoHub/myosuite/pull/462
[#463]: https://github.com/MyoHub/myosuite/pull/463
[#465]: https://github.com/MyoHub/myosuite/pull/465
[#467]: https://github.com/MyoHub/myosuite/pull/467
[#468]: https://github.com/MyoHub/myosuite/pull/468
[#471]: https://github.com/MyoHub/myosuite/pull/471
[#473]: https://github.com/MyoHub/myosuite/pull/473
[#474]: https://github.com/MyoHub/myosuite/pull/474
[#475]: https://github.com/MyoHub/myosuite/pull/475
[#476]: https://github.com/MyoHub/myosuite/pull/476
[#477]: https://github.com/MyoHub/myosuite/pull/477
[#478]: https://github.com/MyoHub/myosuite/pull/478
[#479]: https://github.com/MyoHub/myosuite/pull/479
[#480]: https://github.com/MyoHub/myosuite/pull/480
[#481]: https://github.com/MyoHub/myosuite/pull/481
[#482]: https://github.com/MyoHub/myosuite/pull/482
[#483]: https://github.com/MyoHub/myosuite/pull/483
[#484]: https://github.com/MyoHub/myosuite/pull/484
[#485]: https://github.com/MyoHub/myosuite/pull/485
[#486]: https://github.com/MyoHub/myosuite/pull/486
[#487]: https://github.com/MyoHub/myosuite/pull/487
[#488]: https://github.com/MyoHub/myosuite/pull/488
[#491]: https://github.com/MyoHub/myosuite/pull/491
[#493]: https://github.com/MyoHub/myosuite/pull/493
[#494]: https://github.com/MyoHub/myosuite/pull/494
[#496]: https://github.com/MyoHub/myosuite/pull/496
[#497]: https://github.com/MyoHub/myosuite/pull/497
[#498]: https://github.com/MyoHub/myosuite/pull/498
[#499]: https://github.com/MyoHub/myosuite/pull/499
[#500]: https://github.com/MyoHub/myosuite/pull/500
[#501]: https://github.com/MyoHub/myosuite/pull/501
[#502]: https://github.com/MyoHub/myosuite/issues/502
[#504]: https://github.com/MyoHub/myosuite/pull/504
[#505]: https://github.com/MyoHub/myosuite/pull/505
[#506]: https://github.com/MyoHub/myosuite/pull/506
[#508]: https://github.com/MyoHub/myosuite/pull/508
[#520]: https://github.com/MyoHub/myosuite/pull/520

## [2.12.2] - 2026-05-06
* Asset credits updated ([#392]).

[#392]: https://github.com/MyoHub/myosuite/pull/392

## [2.12.1] - 2026-04-23
* `make_data(naccdmax=...)` enabled; MuJoCo 3.6.0 ([#390]).

[#390]: https://github.com/MyoHub/myosuite/pull/390

## [2.12.0] - 2026-04-23
* `uv` installation, CI and MJX environment updates ([#387]); PyPI release CI Python version fixed ([#389]).

[#387]: https://github.com/MyoHub/myosuite/pull/387
[#389]: https://github.com/MyoHub/myosuite/pull/389

## [2.11.6] - 2025-11-04
* Soccer P2: goalkeeper position added to the observations ([#360]).

[#360]: https://github.com/MyoHub/myosuite/pull/360

## [2.11.5] - 2025-10-01
* Inverse-dynamics tutorial fixed ([#349]).

[#349]: https://github.com/MyoHub/myosuite/pull/349

## [2.11.4] - 2025-09-26
* Table Tennis P2 hotfix ([#345]).

[#345]: https://github.com/MyoHub/myosuite/pull/345

## [2.11.3] - 2025-09-23
* MyoChallenge 2025: Table Tennis P2 ([#338]), Soccer P2 ([#339]) and the Phase 2 tasks ([#340]); CI fixes ([#341], [#342], [#343]).

[#338]: https://github.com/MyoHub/myosuite/pull/338
[#339]: https://github.com/MyoHub/myosuite/pull/339
[#340]: https://github.com/MyoHub/myosuite/pull/340
[#341]: https://github.com/MyoHub/myosuite/pull/341
[#342]: https://github.com/MyoHub/myosuite/pull/342
[#343]: https://github.com/MyoHub/myosuite/pull/343

## [2.10.0 - 2.10.3] - 2025-08
* 2.10.0 (08-11): license update ([#322]), HTML utils ([#321]), `myoArmReachRandom-v0` ([#232]), MyoChallenge 2025 updates ([#325], [#330]: Soccer randomizations and metrics), `version.py` synced with PyPI ([#331]).
* 2.10.1 - 2.10.3 (08-19): automated CI version bumps only ([#333], [#335], [#336]).

[#232]: https://github.com/MyoHub/myosuite/pull/232
[#321]: https://github.com/MyoHub/myosuite/pull/321
[#322]: https://github.com/MyoHub/myosuite/pull/322
[#325]: https://github.com/MyoHub/myosuite/pull/325
[#331]: https://github.com/MyoHub/myosuite/pull/331
[#333]: https://github.com/MyoHub/myosuite/pull/333
[#335]: https://github.com/MyoHub/myosuite/pull/335
[#336]: https://github.com/MyoHub/myosuite/pull/336

## [2.9.0] - 2025-07-11
* Tutorials: inverse kinematics ([#298]), OpenSim `.mot` playback on the MyoSkeleton ([#302]), computed-muscle-control elbow ([#301]); minimum Python 3.9 ([#303]).
* MyoChallenge 2025: Soccer ([#309]), Table Tennis base env ([#308]), MC25 tasks ([#314], [#316]); loco head-site fixes ([#310], [#312]); `import myosuite` before SB3 so envs are registered ([#270]); PyPI release CI ([#315]).
* v2.8.6 is the same commit as 2.9.0.

[#270]: https://github.com/MyoHub/myosuite/pull/270
[#298]: https://github.com/MyoHub/myosuite/pull/298
[#301]: https://github.com/MyoHub/myosuite/pull/301
[#302]: https://github.com/MyoHub/myosuite/pull/302
[#303]: https://github.com/MyoHub/myosuite/pull/303
[#308]: https://github.com/MyoHub/myosuite/pull/308
[#309]: https://github.com/MyoHub/myosuite/pull/309
[#310]: https://github.com/MyoHub/myosuite/pull/310
[#312]: https://github.com/MyoHub/myosuite/pull/312
[#314]: https://github.com/MyoHub/myosuite/pull/314
[#315]: https://github.com/MyoHub/myosuite/pull/315
[#316]: https://github.com/MyoHub/myosuite/pull/316

## [2.8.0 - 2.8.4] - 2024-09 to 2024-10
* 2.8.0 (09-23): MyoChallenge 2024 Phase 2 ([#229]) and eval phase ([#223]), locomotion metrics ([#214]) and action-space fix ([#230]), Run Track P2 ([#226]), bimanual variations ([#216]), randomization and OSL changes ([#227]), reflex tutorial fix ([#233]).
* 2.8.1 (09-27): locomotion observation fixes ([#247], [#248]). 2.8.2 (10-02): hfield observation fixes ([#251], [#252]). 2.8.3 (10-28): object-target proximity threshold ([#258], [#259]), TensorBoard directory for W&B ([#256]). 2.8.4 (10-31): manipulation env fixes ([#262], [#265]).

[#214]: https://github.com/MyoHub/myosuite/pull/214
[#216]: https://github.com/MyoHub/myosuite/pull/216
[#223]: https://github.com/MyoHub/myosuite/pull/223
[#226]: https://github.com/MyoHub/myosuite/pull/226
[#227]: https://github.com/MyoHub/myosuite/pull/227
[#229]: https://github.com/MyoHub/myosuite/pull/229
[#230]: https://github.com/MyoHub/myosuite/pull/230
[#233]: https://github.com/MyoHub/myosuite/pull/233
[#247]: https://github.com/MyoHub/myosuite/pull/247
[#248]: https://github.com/MyoHub/myosuite/pull/248
[#251]: https://github.com/MyoHub/myosuite/pull/251
[#252]: https://github.com/MyoHub/myosuite/pull/252
[#256]: https://github.com/MyoHub/myosuite/pull/256
[#258]: https://github.com/MyoHub/myosuite/pull/258
[#259]: https://github.com/MyoHub/myosuite/pull/259
[#262]: https://github.com/MyoHub/myosuite/pull/262
[#265]: https://github.com/MyoHub/myosuite/pull/265

## [2.7.0] - 2024-09-01
* MyoSkeleton model ([#217]); MyoChallenge manipulation-track metric ([#213]); `obsvec` matches the observation space ([#205]).

[#205]: https://github.com/MyoHub/myosuite/pull/205
[#213]: https://github.com/MyoHub/myosuite/pull/213
[#217]: https://github.com/MyoHub/myosuite/pull/217

## [2.5.0] - 2024-07-28
* MyoChallenge 2024 tasks ([#192]); documentation update ([#190]).

[#190]: https://github.com/MyoHub/myosuite/pull/190
[#192]: https://github.com/MyoHub/myosuite/pull/192

## [2.4.0] - 2024-05-13
[FEATURE] Added 3CC-r Fatigue Model (#167). Thanks to @fl0fischer
[FEATURE] Update to MuJoCo 3.1.2 and dm-control 1.0.16 (2bddf8c)
[BUGFIX] Fixed Tutorial `2_Load_Policy.ipynb` (038457a)

## [2.3.0] - 2024-05-01
[FEATURE] Support for both Gym/Gymnasium (#142)
[FEATURE] Add support for TorchRL by @vmoens (5efdf93)
[FEATURE] Improve Inverse Dynamics tutorial (98daff2). Thanks to @andreh1111

## [2.2.0] - 2024-01-20
[FEATURE] Inverse dynamics tutorial. Thanks to @andreh1111 #121
[RELEASE] MyoArm and MyoLeg models (4c01023, cd9a25e)
[RELEASE] MyoChallenge'23 environments release (#128)
[BUGFIX] Fixed heightfield collisions for myoleg scenes #132
[BUGFIX] Fixed names of data keys from _int to _init in myodm by @andreh1111 in (#119)

## [1.3.0] - 2023-01-11
- Rebase and building on RoboHive v0.3

## [1.2.4] - 2022-11-12
- fix Baoding Ball environment for MyoChallenge Phase 1

## [1.2.3] - 2022-10-21
- update horizon for MyoChallenge Die Reorient task - Phase 2

## [1.2.2] - 2022-10-21
- update MyoChallenge Die Reorient task and Baoding Ball to Phase 2

## [1.2.1] - 2022-10-09
- update horizon for MyoChallenge Die Reorient task
- update tutorials

## [1.2.0] - 2022-08-13
- Rebase and building on RoboHive v0.2
- Adding the myochallenge envs
- Fundamental bugfixes on the RoboHive engine
- Bugfixes on myo environments as well
- Closes baselines are on RoboHive-v0.2
- Next planned baseline release will align when Robohive-v0.3dev moves to prerelease.
- Renaming the metrics for clarity and changed sign from `act_mag` to `effort` and `solved` to `score`

## [1.1.0] - 2022-08-12
- Upgrade to mj_env v0.2 experimental
- add Die Rotation and Baoding Ball task for MyoChallenge (https://sites.google.com/view/myochallenge)

## [1.0.1] - 2022-05-23
- First Release of MyoSuite.
- Basic Documentation

[#330]: https://github.com/MyoHub/myosuite/pull/330
