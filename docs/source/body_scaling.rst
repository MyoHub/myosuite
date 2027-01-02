Body scaling
============

Two calls scale a musculoskeletal model to a subject.
:func:`myosuite.core.body_scaling.scale_model` returns a scaled copy of a model,
using the rules of OpenSim's Scale Tool. ``make_env(env_id, scales=...,
total_mass=...)`` builds a task for that subject, on the CPU and on mjlab.

.. code-block:: python

    import gymnasium as gym
    from myosuite import make_env
    from myosuite.core.body_scaling import inherited_scales, scale_model
    from myosuite.core.model_builder import ModelBuilder

    model_path = gym.spec("myoLegWalk-v0").kwargs["model_path"]
    spec = ModelBuilder.from_xml_file(model_path).build_spec()

    # The supported use: one factor for the whole body. The factor of a root body
    # is passed on to every body below it.
    model = scale_model(spec, inherited_scales(spec, {"root": 1.05}))
    # Experimental: one factor per body, or three along the body's own axes.
    model = scale_model(spec, {"femur_r": 1.08, "tibia_r": (1.0, 0.96, 1.0)})
    # An OpenSim ScaleSet, or a model scaled by the Scale Tool or AddBiomechanics.
    model = scale_model(spec, "subject_scale.xml", total_mass=72.0)
    # Points on a body (in its frame) and the same points measured on the subject.
    model = scale_model(spec, {"femur_r": (model_points, measured_points)})

    env = make_env("myoLegWalk-v0", scales=inherited_scales(spec, {"root": 1.05}), total_mass=72.0)

.. note::

   One factor for the whole body is the supported use. Different factors per segment or axis are
   experimental: moment arms are not guaranteed to stay correct and can even change sign. Accuracy for a
   measured person has not been shown, the upper limbs have not been compared with OpenSim, and joint stiffness
   and damping are not scaled.

   With the `scale set of the OpenSim Rajagopal walk
   <https://github.com/opensim-org/opensim-models/blob/master/Pipelines/Rajagopal/Scale/scaleSet_applied_walk.xml>`__,
   ``iliacus`` and ``glmax3`` wrap on the other side on MuJoCo 3 (tested with 3.11.0 and 3.17.0), so their hip
   flexion moment arms change sign. MuJoCo 4.2.0 keeps the side of OpenSim. The check ``moment_arm_signs`` of
   ``myo_sim.check_scaled_model`` names such muscles.

``myo_sim.check_scaled_model(model, reference)`` checks a scaled model against the
unscaled one: normalised muscle lengths, signs of the moment arms in the default
pose, and stability and joint couplings in a short simulation:

.. code-block:: python

    from myo_sim import check_scaled_model

    model = scale_model(spec, {"femur_r": 1.08, "tibia_r": (1.0, 0.96, 1.0)})
    checks = check_scaled_model(model, spec.copy().compile())
    checks.passed  # False: checks["operating_range"].detail names the muscles

``scale_model`` never changes the spec it is given. Joints, actuators, sites and
tendons stay the same, so an env's observation and action spaces do not change.

The rules
---------

Each body gets factors ``(sx, sy, sz)`` along its own axes, as in OpenSim:

* Everything a body carries scales with that body: geoms, meshes, sites (muscle
  path points), joint anchors, wrapping geoms, cameras, lights and the inertial
  frame. A child body's position scales with its parent.
* Slide-joint translations, their ranges and their polynomial couplings (the
  knee's) scale with the parent body along the joint axis.
* Every muscle's optimal fibre length and tendon slack length scale by the change
  of its muscle-tendon length in the default pose. That pose is ``qpos0`` with
  every joint coupling satisfied, as OpenSim assembles it; MyoLeg's ``qpos0``
  leaves the patella 5 cm off its knee coupling. MuJoCo derives both lengths from
  ``lengthrange``, so that is what changes.
* Mass scales with volume (``sx * sy * sz``). Peak muscle force is kept, as in
  OpenSim. ``total_mass`` then rescales the subject's masses to a total.
* A free-floating subject is raised or lowered separately in ``qpos0`` and in
  each keyframe, so that its lowest collision point keeps the height it has in
  the unscaled model in that pose. A keyframe that stood on the floor still
  does, and one that floated above it floats as high.

The three forms of ``scales``
-----------------------------

**Factors per body.** One factor, or three along the body's own axes. A body
not named keeps its size; a body named with a factor of one counts as part of
the subject for ``total_mass``.

**An OpenSim scale file.** A ScaleSet (``<Scale><segment>...<scales>``), or a
scaled ``.osim`` model whose geometry carries the applied ``scale_factors``.
The segments are those of the Rajagopal model, which MyoLeg was built from.
They are mapped onto MyoLeg or the MuscleMimic MyoFullBody, whichever the spec
is. Each body takes the factors of its segment: the lumbar spine, thorax,
shoulder girdle and head of MyoFullBody follow ``torso``, and its 27 hand bodies
follow ``hand``. A segment missing from the file stays unscaled, as in OpenSim.

Parsing the scale file converts between the axis conventions of OpenSim
(y-up: x anterior, z to the right) and MuJoCo (z-up). It does so body by body,
because the converted models kept OpenSim's frames on most bodies: only
MyoLeg's ``root`` and ``torso`` and MyoFullBody's ``Full Body`` are z-up. Each
segment's factors are permuted onto its body's own axes. A 20% taller torso is
therefore 20% taller, not wider, and the y-up leg bodies take their factors
unchanged.

**Point correspondences.** ``(model_points, measured_points)`` are two ``(n, 3)``
arrays. The first holds points on the body in its own frame in the unscaled
model: markers, named landmarks or mesh vertices. The second holds the same
points measured on the subject, in metres, in any right-handed frame (a lab
frame, say). That frame may be y-up or z-up, since the fit includes the rotation
between the two frames. Each body is fitted on its own:

* Points that span all three directions (four or more) give three factors,
  fitted by least squares.
* Two points (a marker pair) give one factor, the ratio of their distances, as
  OpenSim's marker pairs do. Points on a plane give one factor, the ratio of
  their spreads.

Rows with NaN (missing markers) are skipped. A fitted factor outside 0.5 to 2 is
refused, since it usually means millimetres or mismatched points; pass the
factors directly if they are meant.

For skin markers, pass one pair per segment: two markers that lie far apart. The
markers of a segment can lie almost on a plane, and noise then dominates the factor
across it. In a `simulation <https://github.com/MyoHub/myosuite/issues/562#issuecomment-8124725466>`__
with five markers of the right femur, a true factor of 1.08 and 5 mm of noise
(standard deviation per axis), 243 of 300 fits with three factors were refused. In the
other 57, the factor across the plane had a standard deviation of 0.47. The pair with
the largest distance (0.29 m) gave factors with a mean of 1.080 and a standard
deviation of 0.024:

.. code-block:: python

    pair = [2, 4]  # rows of the two markers that lie farthest apart
    scales = {"femur_r": (model_points[pair], measured[pair])}

A subject in an environment
---------------------------

``scales`` and ``total_mass`` are ordinary task kwargs. Pass them to ``make_env``
or in ``EnvConfig.task_kwargs``. The task builds its model from them, and its
mjlab twin builds the same model from the same registration:

.. code-block:: python

    from myosuite import make_env
    from myosuite.core.config import EnvConfig

    cpu = make_env("myoLegWalk-v0", scales="subject_scale.xml", total_mass=72.0)
    gpu = make_env(
        EnvConfig("myoLegWalk-v0", task_kwargs={"scales": "subject_scale.xml"}),
        backend="mjlab",
        num_envs=4096,
    )

* ``myoLegWalk-v0`` takes a subject, and so do its muscle-condition variants
  ``myoSarcLegWalk-v0`` and ``myoFatiLegWalk-v0``. Any other task raises
  an error, on both backends. The
  terrain walks fix a knee threshold for the nominal body, so they refuse too.
* Without ``scales`` and ``total_mass``, every env is built exactly as before.
* The reset keyframe keeps its nominal ground clearance, and both backends
  reset to the same pose.
* Thresholds in metres stay task parameters, for example the fall height
  ``min_height`` (0.8 m). On the CPU, pass it with the scales. On mjlab,
  ``make_env`` takes only the task kwargs ``scales`` and ``total_mass`` for these
  envs. Set the height with ``rebuild_twin_cfg(env_id, task_kwargs={"scales": ...,
  "min_height": ...})`` from ``myosuite.envs.myo.backends.mjlab.tasks.registration``,
  and build mjlab's ``ManagerBasedRlEnv`` from this config.
* ``scripts/train_mjlab.py`` has no option for a subject yet. To train one, build
  the task with ``rebuild_twin_cfg(env_id, task_kwargs=...)`` in your own script.

A smaller body starts closer to the fall height. In ``myoLegWalk-v0`` the centre of
mass starts at about 1.00 m times a whole-body factor, so a factor of 0.9 leaves 10 cm
before the episode ends as a fall, instead of 20 cm. For any ``scales``, read this
distance after a reset, before a training run:

.. code-block:: python

    cpu.reset(seed=0)
    start = cpu.unwrapped.data.subtree_com[0, 2]  # height of the centre of mass
    print(start - cpu.unwrapped.min_height)  # 0.198 for the nominal body

The centre of mass drops by about 2 mm in the first step. A smaller or negative
distance ends the episode in that step, for example -7 mm with a whole-body factor of
0.79. A positive distance can also be too short: a factor of 0.82 leaves 22 mm, and with
zero actions the episode ends on step 6. Lower ``min_height`` for such a body. The
nominal limit is 80% of the start height.

The mjlab twin starts at the same height. If you set another ``min_height`` on mjlab,
pass it to ``cpu`` too.

Mass
----

``total_mass`` rescales the subject's bodies, keeping their mass distribution
after the volume scaling. The subject is every kinematic tree that holds a body
named in ``scales``, or one of the mapped segment bodies of an OpenSim file.
With no named body it is the model's single articulated tree. Static scenery and
other agents in a composed scene keep their mass. Several articulated trees and
no named body is an error: name a body of the subject, with a factor of one if
need be.

Muscle strength
---------------

Scaling keeps peak muscle force, so a heavier subject is weaker relative to body mass.
With a factor of 1.18 and ``total_mass=110``, peak force per kilogram is 31.6% lower
than in the nominal model (75.2 kg). This scales peak force with body mass on the CPU:

.. code-block:: python

    from myo_sim.physics.muscle_strength import scale_muscle_strength, strength_factor_from_body_mass

    nominal = spec.copy().compile()
    env = make_env("myoLegWalk-v0", scales=inherited_scales(spec, {"root": 1.18}), total_mass=110.0)
    factor = strength_factor_from_body_mass(110.0, nominal.body_mass.sum())  # 1.46
    scale_muscle_strength(env.unwrapped.model, factor)

The sum covers the whole model. In a scene with other heavy bodies, sum the bodies of
the subject only. The change applies to this env only: ``make_env`` has no option for
strength, and the mjlab twin keeps the nominal forces. ``scales`` and ``total_mass`` do
not describe strength, so ``write_manifest`` and ``check_contract`` need such an env as
``env=env``, before its first reset.

Skins
-----

Bind the bundled skin with the factors each body was scaled by. Moving bones
alone does not scale the offsets of their attached vertices:

.. code-block:: python

    from myosuite.viz.skin import SkinPose, load_skn

    # fullbody_spec: the MuscleMimic MyoFullBody, which the bundled skin fits.
    factors = {"femur_r": (1.0, 1.08, 1.0), "tibia_r": 1.05}
    model = scale_model(fullbody_spec, factors)
    pose = SkinPose.bind(load_skn("fullbody"), model, body_scales=factors)
    # pose.vertices(data) follows the scaled model in any pose.

The poser scales each bone influence in its own bind frame, anisotropic factors
included. Standard ``.skn`` and rigged GLB files store one bind vertex per
vertex. When differently scaled influences disagree, those formats cannot
represent the exact deformation in every pose, so ``pose.bake(model)`` and
``write_skin_glb(pose, model, path)`` refuse such exports. With
``allow_approximate=True`` they bake the rest shape and warn that the
deformation may differ. The bundled skin has small bind inconsistencies of its
own, so it may need this. Uniformly scaled skins round-trip exactly.

Checkpoints
-----------

A policy trained on a subject records it with its checkpoint. Check it before
loading the policy on another body:

.. code-block:: python

    from myosuite.utils.checkpoint_manifest import check_contract, write_manifest

    write_manifest(run_dir, "myoLegWalk-v0", scales=scales, total_mass=72.0)
    check_contract("myoLegWalk-v0", run_dir, scales=scales, total_mass=72.0, strict=True)

The manifest records the ``scales``, ``total_mass`` and a digest of the compiled
model. A scale file is recorded by its name and content hash, not by its path.
If the env has ``features`` that edit the model, pass ``env=env`` to both functions
instead of the scales. The digest covers the numbers of the model and ignores its file paths. It
matches across folders and machines with the same MuJoCo version, platform and type of CPU. On
another platform or type of CPU, the check can report another body for the same subject,
because the last digits differ. With another MuJoCo version
the bodies cannot be compared: the check warns, or raises with ``strict=True``. A checkpoint whose subject's digest differs
from the env's raises with ``strict=True``. This includes a subject checkpoint
on the nominal body, and the reverse. Without ``strict``, it warns and returns
``False``. Nominal envs and checkpoints are checked as before. A matching digest
identifies the body, not biomechanical accuracy or successful transfer.

Where scale factors come from
-----------------------------

* **Markers and the OpenSim Scale Tool**, from motion capture or
  `OpenCap <https://www.opencap.ai>`__ (Apache-2.0).
* **AddBiomechanics** publishes scaled Rajagopal models and motions of 273
  subjects (over 70 hours) under CC BY 4.0
  (`dataset <https://addbiomechanics.org/download_data.html>`__).
* **An SMPL body fit**, through virtual markers placed on SMPL vertices (e.g.
  Bittner et al., Sensors 2022). Pass the vertices and the model points as
  point correspondences. SMPL, SMPL-X, the ``smplx`` package code and AMASS are
  licensed for non-commercial use without redistribution, so MyoSuite does not
  ship them or anything derived from them.
* **Body height** gives one factor for the whole body and no factor per segment.

Limits
------

* Factors given per body are in that body's frame. Factors from an OpenSim file
  are permuted onto each body's axes; a body rotated from its segment by
  something other than an axis permutation takes the scale along each of its
  axes. Bodies with different factors change moment arms where a muscle crosses
  from one to the other (see the note above).
* Anisotropic scaling of a rotated primitive can require shear, which MuJoCo's
  primitive shapes cannot represent. Their dimensions use axis-scale
  approximations: spheres use the mean body factor, and cylinders average the
  transverse factors. Inertias use an affine mass-distribution transform.
  OpenSim uses its own inertia approximations, so external validation is still
  needed.
* OpenSim scales a joint's offset in the child body with the child's factors.
  Here a child body's position, which includes that offset, scales with the
  parent's. They agree when the offset is zero or the two factors are equal; at
  MyoLeg's knee, femur and tibia factors of 1.05 and 1.0 differ by 0.32 mm.
* Anisotropic scaling can move a muscle onto another branch of its wrapping path. ``myo_sim``'s
  ``scale_report(...).skipped`` lists these tendons with ``changes its path``. Their peak force is kept, but the
  force in the default pose can differ. Read the report before comparing policies between bodies.
* The world body is not scaled: a free root keeps its horizontal position, and
  only the root height of each pose changes (see the rules).
* A motion clip fits one body size: retarget clips against the scaled model.

  .. code-block:: python

      import myo_sim
      from myosuite.biomechanics.retarget import kinematic_fingerprint, refit_clip, save_refit
      from myosuite.biomechanics.retarget_smplh import landmark_bodies, smplh_source
      from myosuite.core.body_scaling import inherited_scales, scale_model
      from myosuite.core.retargeting import retarget

      full = myo_sim.load_spec("myofullbody")
      subject = scale_model(full, inherited_scales(full, {"Full Body": 1.05}))

      # An AMASS SMPL+H clip. body_models holds {male,female,neutral}/model.npz.
      source, lmap = smplh_source(subject, "body_models")
      # The fingerprint records the scaled body in the clip. myoMimic-v0 runs only the
      # unscaled body and refuses the clip because of it.
      body = kinematic_fingerprint(subject, landmark_bodies(source.smap), source.smap.feet)
      qpos, fps, meta = refit_clip(
          "walk_poses.npz", subject, "myofullbody", myo_sim.__version__, lmap, source,
          model_fingerprint=body,
      )
      save_refit("walk_subject.npz", subject, qpos, fps, meta)

      # A marker file: map each marker to a site of the model.
      sites = {"RHip": "hip_r", "RKnee": "knee_r", "RAnkle": "ankle_r"}
      y_up = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]  # only for y-up files such as OpenSim's
      clip = retarget(subject, "walk.trc", sites=sites, rotation=y_up)

* The model's ``boundmass`` and ``boundinertia`` floors still apply to tiny bodies.
* Meshes shared by bodies scaled differently, connect/weld equalities on scaled
  bodies, height fields and plugin meshes are refused before the model is
  edited.

Tests
-----

The model-scaling rules and their comparison with OpenSim's ``ModelScaler`` on a
pinned Rajagopal model live in ``myo_sim`` (``tests/test_scaling.py``,
``tests/test_scale_groups.py``, ``tests/test_opensim_comparison.py``,
``tests/test_opensim_pose_comparison.py`` and
``scripts/validate_opensim_scaling.py``).

In MyoSuite, ``test_scaling_facade.py`` and ``test_scaled_model_integration.py``
check that ``scale_spec`` and ``scale_model`` delegate to ``myo_sim.scale_spec``
without mutating the caller's spec, build the exact library model for body factors
and an OpenSim ScaleSet, and replay named-joint ``MotionClip`` trajectories on a
scaled MyoFullBody. ``test_scaled_env.py`` and ``test_scaled_env_mjlab.py``
check the subject envs: nominal envs stay
bit-identical, the twin builds the CPU model, both backends reset and step
alike, other tasks refuse ``scales``, and manifests record and check both the
subject digest and deployment model provenance. ``test_body_scaling_skin.py``
checks segment-local skin scaling and the fidelity of ``.skn``/GLB exports.

Remaining work is tracked in issues:
`subject scaling in the registered tasks and policy entry points <https://github.com/MyoHub/myosuite/issues/561>`__
and `optional estimation/retargeting adapters <https://github.com/MyoHub/myosuite/issues/562>`__.
