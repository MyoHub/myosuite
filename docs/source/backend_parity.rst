Backend parity
==============

CPU (Gymnasium) and mjlab (Warp) implementations of the same ``env_id`` must
agree on observation layout, action mapping, and control timing so a policy
trained on GPU can be played back on CPU (verified per family below; treat families
marked *experimental* as untested). Details:
``docs/source/developer/cross-backend-contract.md``.

Which muscle-command features (noise, fatigue, sarcopenia, ...) each env and backend accepts is
tabulated in the same page ("Which features run where").

Check CPU physics against frozen rollouts::

   pytest myosuite/tests/test_parity.py -v

Default absolute tolerance is ``1e-6`` (some contact-rich envs are relaxed).
Regenerate a baseline after an *intentional* env change::

   python scripts/generate_parity_baselines.py --env-id myoElbowPose1D6MRandom-v0

What is verified per family (``myosuite/tests/test_mjlab_cpu_twins.py``):

* **Pose, reach, ``myoLegStandRandom``, ``myoLegWalk`` (+ Sarc/Fati), ``myoLegDirectional*``
  and the terrain walks**: 25-step parity of observation, reward, termination and solved
  flag against the CPU env (the CPU state is written into both at every step). Random
  actions rarely reach a pose or reach target, so for those the solved flag and bonus are
  also checked with the target moved near the reached state
  (``test_success_parity_near_target``). The walks and directional walks are solved after
  one second on target, which random actions never reach, so their flag is also checked on
  a body held at the target velocity (``test_walk_sustained_success_parity``,
  ``test_directional_sustained_success_parity``). Tolerances
  are looser where contacts dominate: foot-contact events (walking), joint velocities of
  5-10 rad/s in the first steps (directional) and height-field terrain (see
  `Height-field contacts`_ and the constants in ``myosuite/tests/test_mjlab_cpu_twins.py``).
  Trajectories of trained locomotion policies still drift apart over hundreds of steps, so
  re-check them on the CPU env.
* **Torso exosuit twins** (experimental): the observation is compared with the CPU env
  over short free-running rollouts (``test_torso_exo_observation_matches_cpu``). Their
  two free bodies are 6-DoF chains on mjlab, converted back to the CPU layout. Policy
  transfer between the backends has not been tested yet.

Every twin must log the ``Episode_Metrics/success`` metric (checked for all envs).

MJX is experimental; do not treat MJX numerical match as a merge gate for new
tasks.

.. _height-field-contacts:

Height-field contacts
---------------------

Evaluate policies for the rough, hilly and stairs walks on the CPU env. The mjlab twins run
on MuJoCo Warp 3.11, which mjlab 1.6 requires. Its contacts between a foot capsule and a
height field differ from MuJoCo's in two ways:

* **Number.** MuJoCo Warp creates one contact per terrain prism and keeps at most four per
  geom pair. In the comparison below, MuJoCo returned up to six.
* **Depth.** The distance can be wrong
  (`mujoco_warp issue 2120 <https://github.com/google-deepmind/mujoco_warp/issues/2120>`__).

The table compares the deepest contact of each foot capsule in both engines at the same
states (MuJoCo 3.11.0 and MuJoCo Warp 3.11.0, 160 runs of 200 steps with random actions per
terrain). A capsule counts once per step in which both engines return a contact.

.. list-table::
   :header-rows: 1

   * - Terrain
     - Compared
     - Off by more than 1 mm
     - Largest difference
   * - Rough
     - 49,532
     - 1,262 (2.5 %)
     - 102 mm
   * - Hilly
     - 60,601
     - 2
     - 18 mm
   * - Stairs
     - 46,000
     - 6
     - 30 mm

`Commit 2ab844b8 <https://github.com/google-deepmind/mujoco_warp/commit/2ab844b8>`__ of
MuJoCo Warp rewrites these contacts. MuJoCo Warp 4.2.0 does not include it. The update needs
an mjlab release that allows it and a higher ``mujoco-warp`` bound in ``pyproject.toml``.
``test_rough_terrain_contact_depth`` in ``myosuite/tests/test_mjlab_cpu_twins.py`` expects
the difference and fails once it is gone. Then measure ``_HFIELD_OBS_TERM_ATOL`` and
``_HFIELD_REW_ATOL`` in the same file again.

.. _tendon-lengths:

Tendon lengths
--------------

MuJoCo Warp before 3.16 makes some tendons longer than MuJoCo does at the same joint positions. mjlab 1.6 installs
3.11. Two float32 errors in the wrap solver cause this:

* **Common in the arm, hand and full-body models, up to about 3 mm.** A wrap with its side site inside the geom gets
  an approximate contact point
  (`mujoco_warp issue 1713 <https://github.com/google-deepmind/mujoco_warp/issues/1713>`__).
* **Rare in every model with wrap geoms, up to 233 mm.** Close to the posture where a tendon starts to touch a wrap
  geom, it can take the wrong side of this geom
  (`mujoco_warp issue 1714 <https://github.com/google-deepmind/mujoco_warp/issues/1714>`__).

The table compares MuJoCo 3.11.0 and MuJoCo Warp 3.11.0 in 20,000 random postures per model of ``myo_sim`` 0.3.0 on
Linux. The error of a posture is the largest absolute difference over all tendons. The scripts of this section are in
`issue 1208 <https://github.com/MyoHub/myosuite/issues/1208>`__, and they need no GPU.

.. list-table::
   :header-rows: 1

   * - Model
     - Postures with an error above 1 mm
     - Above 5 mm
     - Largest error
   * - ``myofullbody``
     - 15.7 %
     - 0.42 %
     - 229 mm
   * - ``myoarm_r``
     - 8.3 %
     - 0.23 %
     - 69 mm
   * - ``myohand_r``
     - 2.2 %
     - 0.10 %
     - 42 mm
   * - ``myolegs``
     - 0.06 %
     - 0.06 %
     - 229 mm
   * - ``myofinger``
     - 0.01 %
     - 0.01 %
     - 41 mm
   * - ``myotorso``
     - 0.005 %
     - 0.005 %
     - 233 mm
   * - ``myoelbow``
     - 0 %
     - 0 %
     - below 0.05 mm

With MuJoCo and MuJoCo Warp 3.17.0, all errors in these postures are below 0.05 mm. :doc:`install` shows how to
install 3.17.0. In ``myoelbow``, random postures do not meet the rare error. Within 2e-4 rad of the angle where
``BRA_tendon`` starts to wrap, it is up to 27 mm too long with 3.11.0.

Rollouts meet both errors. With random actions, 19 % of the states of ``myoChallengeTableTennisP2-v0`` have an error
above 1 mm. The published policy of ``myoLegWalk-v0`` walks for 20 s, and in 11 of these 20,000 physics steps a leg
tendon is 31 to 115 mm too long. One such step changes a joint velocity by up to 0.36 rad/s. In the other steps, the
two engines differ by about 1e-5 rad/s. The effect of the errors on trained policies has not been measured.

**A third error remains in 3.17.0.** At the joint angle where a tendon starts to touch its wrap geom, the length can
be one circumference of the geom too long
(`mujoco_warp issue 1772 <https://github.com/google-deepmind/mujoco_warp/issues/1772>`__). The range of angles is so
narrow that none of the postures above shows the error, but training rollouts of the full body met it (see the issue).
The next table compares 41 angles within 1e-6 rad of each of 400 such places in ``myoarm_r``.
MuJoCo Warp 4 is almost free of the error, and only the development version of mjlab allows it (see :doc:`install`).

.. list-table::
   :header-rows: 1

   * - MuJoCo and MuJoCo Warp
     - Places with an error above 1 mm
     - Largest error
   * - 3.11.0
     - 41.2 %
     - 125.7 mm
   * - 3.17.0
     - 5.8 %
     - 125.7 mm
   * - 4.2.0
     - 0.5 %
     - 2.7 mm

If the installed MuJoCo Warp is older than 3.16, ``myo_sim`` 0.3.0 warns when it loads an arm, hand or full-body
model. This warning names only the error of up to 3 mm.

A higher ``mujoco-warp`` bound in ``pyproject.toml`` needs an mjlab release that allows 3.16 or newer. Then remove
the override from :doc:`install`, measure ``_WARP_WRAP_DIFF_OBS_ATOL`` and ``_WARP_WRAP_DIFF_REW_ATOL`` in
``myosuite/tests/test_mjlab_cpu_twins.py`` again, and remove ``_WARP_WRAP_ARM_ATOL`` from
``myosuite/tests/test_chasetag_fbp2_parity.py``. The ChaseTag test uses it only before 3.16, and the test passes
without it with 3.17.0.

Newton compatibility probe
--------------------------

`NVIDIA Newton <https://github.com/newton-physics/newton>`_ is not a MyoSuite backend.
``.github/newton_probe/newton_compat_probe.py`` measures how much of a MyoSuite model survives
Newton's MJCF import, so the gap can be followed across Newton releases.

For the elbow, hand, arm and leg env models and the MuscleMimic full-body and
bimanual models, the probe compiles the model with MuJoCo, imports the same file
into Newton, converts it back to MuJoCo with Newton's ``SolverMuJoCo`` and compares
the two. It reports the actuators and muscles that were lost, the muscle length
ranges that changed, how far the muscle forces moved (at the default pose, with all
activations and controls at 0.5), and the bodies, joints, tendons, equality
constraints and sensors on both sides. Each model is tried twice: as MyoSuite writes
it, and rewritten by MuJoCo into one plain file with ``-`` in names replaced by ``_``
(Newton 1.6.1 and 1.7.0 look up a spatial tendon's sites by their sanitized names, so they
drop hyphenated sites; `newton#4566 <https://github.com/newton-physics/newton/issues/4566>`_,
fixed in Newton 1.8.0 via `newton#4595 <https://github.com/newton-physics/newton/pull/4595>`_).
The rewrite also removes geoms using MuJoCo's binary ``.msh`` meshes, which
Newton 1.7.0 cannot read (fixed in Newton 1.8.0 via
`newton#4461 <https://github.com/newton-physics/newton/pull/4461>`_). The normalized comparison uses that modified model as its
reference; it does not establish that normalization preserved every property of
the authored model. Remaining differences can originate in either Newton's
importer or its conversion.

Run it on the CPU, in an environment with Newton and without mjlab (the two need
different ``mujoco-warp`` versions until `#818 <https://github.com/MyoHub/myosuite/issues/818>`_ lands)::

   uv venv --python 3.12 .venv-newton
   uv pip install --python .venv-newton "musclemimic_models==1.0.6" -e .
   uv pip uninstall --python .venv-newton mujoco mjviser
   uv pip install --python .venv-newton "newton[sim]==1.9.0"
   .venv-newton/bin/python .github/newton_probe/newton_compat_probe.py --out newton_probe

It prints a table and writes ``newton_probe/newton_probe.md`` and
``newton_probe.json``. ``--strict`` makes it exit with an error when a model fails
to load or convert, loses named elements or muscles, or changes the measured
structure, options, muscle length ranges or forces. Non-finite values fail the
comparison. Tolerances must be finite and non-negative. A converted model with
differences is labelled ``differences`` rather than ``ok``.
The *Newton probe* GitHub workflow runs the same command on the release pull request
(`dev` into `main`, not as a draft) with the latest Newton, and when started by hand
for a chosen version (Actions > Newton probe > Run workflow). It keeps the report as a
download and in the run summary. Installation and execution failures also produce
a summary and logs; the job is allowed to fail and does not gate the release.

The probe measures model conversion and forces at one pose on CPU MuJoCo. It
does not run Newton's GPU solver, trajectories, policy playback or training.
Newton remains outside MyoSuite's supported CPU and mjlab backends.
Remaining conversion blockers and the acceptance criteria for further validation
are tracked in `#563 <https://github.com/MyoHub/myosuite/issues/563>`_.

The separate manual trajectory diagnostic, matched CPU/CUDA measurements, source
identity maps and upstream fixes are recorded in :doc:`experimental/newton_validation`.
