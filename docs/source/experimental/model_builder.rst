ModelBuilder *(experimental)*
==============================

.. warning::

   **ModelBuilder is experimental and does not fully replicate the official
   MyoChallenge environments.**

   The challenge XML files include tendons, sites, mocap bodies, contact
   exclusions, keyframes, and composite multi-geom objects that ModelBuilder
   does not currently support natively.  **For training or evaluating agents
   against a benchmark, always use the registered Gymnasium entry points**
   (e.g. ``make_env("myoChallengeBaodingP2-v1")``) or instantiate the
   environment class directly.

   ModelBuilder is intended for rapid prototyping, ablation studies, and
   domain randomisation pipelines where partial scenes are sufficient.

``ModelBuilder`` is the programmatic interface for composing MuJoCo MJCF models
in MyoSuite.  It records a **lazy recipe** — fragment attachments, object
placements, and transform functions — and compiles everything into a
``(MjModel, MjSpec)`` pair on each call to :meth:`build`.

.. contents:: Contents
   :local:
   :depth: 2


Current limitations
-------------------

The table below lists scene features that are **not** natively supported.
Use the :ref:`apply_transform <apply-transform>` escape hatch or load from
XML directly for anything in this list.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Unsupported feature
     - Affected challenge envs
   * - Tendons / spatial constraints
     - Baoding (ball tracking tendons)
   * - Sites (tracking markers, sensor anchors)
     - Baoding, Die, Relocate, TableTennis
   * - Mocap / static kinematic bodies
     - Relocate (bin), Soccer (goal posts), ChaseTag (opponent)
   * - Non-freejoint object kinematics (slide / hinge joints on props)
     - Relocate, Die (6-DOF slide joints)
   * - Multi-geom composite bodies
     - Die (12 capsule edges + 3 box faces)
   * - Cube-map / grid-layout textures
     - Soccer ball, Die faces
   * - Aerodynamic fluid coefficients (``fluidcoef``)
     - TableTennis (ping-pong ball)
   * - Mirrored body assembly
     - TableTennis (left arm via spec processing)
   * - Heightfield terrain
     - RunTrack, ChaseTag
   * - Contact filtering / exclusion pairs
     - All locomotion envs
   * - Keyframes (initial pose snapshots)
     - TableTennis, Soccer
   * - Sensors (force, touch, accelerometer, …)
     - Any env with sensor obs

Anything marked above can be added via :meth:`apply_transform` — see the
:ref:`escape hatch <apply-transform>` section below.


Alternatives
------------

Direct XML loading
~~~~~~~~~~~~~~~~~~

For full challenge parity, load the environment's existing XML directly.
This is always the most reliable approach:

.. code-block:: python

   import mujoco
   import myosuite
   from pathlib import Path
   from myosuite.utils.asset_path_resolver import resolve_model_xml_path

   xml = Path(myosuite.__file__).parent / "envs/myo/assets/hand/myohand_baoding.xml"
   model = mujoco.MjModel.from_xml_path(str(resolve_model_xml_path(xml)))

Gymnasium entry points (recommended)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The safest way to get a fully-configured challenge environment:

.. code-block:: python

   from myosuite import make_env

   env = make_env("myoChallengeBaodingP2-v1")
   obs, info = env.reset()
   env.close()
   # Also registered: myoChallengeTableTennisP2-v0, myoChallengeSoccerP2-v0,
   # myoChallengeRelocateP2-v0, myoChallengeDieReorientP2-v0.

These environments load their own XML scene files which include all tendons,
sites, contacts, and other features that ModelBuilder does not cover.

apply_transform escape hatch
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. _apply-transform:

Use ``apply_transform`` to add any unsupported feature to a ModelBuilder scene:

.. code-block:: python

   import mujoco
   from myosuite.core.model_builder import ModelBuilder

   def add_tracking_sites(spec: mujoco.MjSpec) -> mujoco.MjSpec:
       """Add target tracking sites missing from the native API."""
       site = spec.worldbody.add_site(name="target1_site")
       site.pos = [-0.25, -0.5, 1.45]
       site.size = [0.005, 0.005, 0.005]
       return spec

   model, spec = (
       ModelBuilder()
       .attach_fragment("hand")
       .add_free_body("ball1", pos=[-0.227, -0.511, 1.452],
                      geom_type=mujoco.mjtGeom.mjGEOM_SPHERE,
                      geom_size=[0.022, 0, 0], rgba=[1, 0.8, 0.31, 1],
                      mass=0.043, condim=4)
       .apply_transform(add_tracking_sites)
       .build()
   )


Quick reference
---------------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Method
     - Purpose
   * - ``ModelBuilder.from_spec(spec)``
     - Start from a complete ``MjSpec``, e.g. ``myo_sim.load_spec("myolegs")``
   * - ``attach_spec(spec, name, parent)``
     - Attach an ``MjSpec`` of your own at the parent body's origin
   * - ``attach_fragment(name, parent)``
     - Attach a body-part XML at the parent body's origin
   * - ``place_fragment(name, pos, quat, parent)``
     - Attach a body-part at an explicit position / orientation
   * - ``add_free_body(name, pos, quat, geom_type, geom_size, rgba, mass, condim)``
     - Add a free-floating primitive prop (ball, box, cylinder, …) at a world position
   * - ``add_mesh_body(name, mesh_file, pos, quat, scale, texture_file, rgba, …)``
     - Add a free-floating body loaded from a mesh file with optional texture
   * - ``apply_transform(fn)``
     - Register an arbitrary ``MjSpec → MjSpec`` transform (escape hatch)
   * - ``set_timestep(dt)``
     - Override the simulation timestep (seconds)
   * - ``disable_cylinder_contacts()``
     - Set ``contype = conaffinity = 0`` on every cylinder geom
   * - ``apply_sarcopenia(force_scale)``
     - Scale all muscle peak forces by a positive, finite factor (e.g. 0.5 → 50 % of nominal)
   * - ``.build()``
     - Compile and return ``(mujoco.MjModel, mujoco.MjSpec)``


Fragment names
--------------

The following names are recognised out of the box. The DoF column is ``model.nv`` of the fragment alone. It counts coupled joints and the 6 DoF of a free root:

.. list-table::
   :header-rows: 1
   :widths: 15 15 15 55

   * - Name
     - DoF
     - Muscles
     - Description
   * - ``"elbow"``
     - 1
     - 6
     - Elbow flexion, 3 flexors and 3 extensors
   * - ``"finger"``
     - 4
     - 5
     - Single finger with DIP, PIP, MCP, abduction
   * - ``"hand"``
     - 23
     - 39
     - Full myoHand: 29 bones, 23 joints
   * - ``"arm"``
     - 38
     - 63
     - Full myoArm: shoulder through fingertips, 27 independent DoF
   * - ``"leg"``
     - 28
     - 80
     - Both legs of myoLeg: hip, knee, ankle and toes, 14 independent DoF
   * - ``"osl"``
     - 29
     - 54
     - Both legs with a free root, the right one with the Open Source Leg (OSL) prosthesis and its two motors
   * - ``"torso"``
     - 18
     - 216
     - Lumbar spine, 3 independent DoF

The full body has no fragment name. Start from it with
``ModelBuilder.from_spec(myo_sim.load_spec("myofullbody"))``.

A part of your own, for example an assistive device, has no name in this list. Load its XML file and attach it with
``attach_spec``. Its body keeps the position from the file, relative to the parent body. Every named element of the file,
assets included, needs a name that the model does not have yet:

.. code-block:: python

   import mujoco
   import myo_sim
   from myosuite.core.model_builder import ModelBuilder

   model, spec = (
       ModelBuilder.from_spec(myo_sim.load_spec("myolegs"))
       .attach_spec(mujoco.MjSpec.from_file("brace.xml"), name="brace", parent="tibia_r")
       .build()
   )


A body in your own scene
------------------------

To put a ``myo_sim`` body into your own MJCF scene, load the scene with ``from_xml_file`` or ``from_xml_string`` and
attach the body with ``attach_spec``. ``myofullbody`` has a ground plane, the geom ``floor``. Delete it if your scene
has a ground of its own. Otherwise the model has two ground planes, or ``build()`` raises an error if both are called
``floor``. The ``<option>`` of the scene, for example the timestep, applies to the model:

.. code-block:: python

   import myo_sim
   from myosuite.core.model_builder import ModelBuilder

   SCENE = """
   <mujoco>
     <worldbody>
       <geom name="floor" type="plane" size="5 5 0.1"/>
       <geom name="crate" type="box" pos="1 0 0.25" size="0.25 0.25 0.25"/>
       <body name="door" pos="2 0 1">
         <joint name="door_hinge" type="hinge" axis="0 0 1"/>
         <geom type="box" pos="0 0.4 0" size="0.02 0.4 1"/>
       </body>
     </worldbody>
   </mujoco>
   """

   body = myo_sim.load_spec("myofullbody")
   body.delete(body.geom("floor"))  # the scene brings its own floor
   model, spec = ModelBuilder.from_xml_string(SCENE).attach_spec(body, name="myofullbody").build()


Positioning objects
-------------------

attach_fragment — default (no offset)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Attaches the fragment at the parent body's origin.  Use this when the XML
already positions the body correctly, or when you don't need a specific offset:

.. code-block:: python

   from myosuite.core.model_builder import ModelBuilder

   model, spec = ModelBuilder().attach_fragment("elbow").build()

place_fragment — explicit offset
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use ``place_fragment`` when you need the fragment root to appear at a specific
position and/or orientation **relative to the parent body frame**.
The quaternion follows the MJCF convention ``[w, x, y, z]``:

.. code-block:: python

   import numpy as np
   from myosuite.core.model_builder import ModelBuilder

   # Offset a hand fragment in world coordinates
   model, spec = (
       ModelBuilder()
       .place_fragment("hand", pos=[0, 0, -0.35], parent="worldbody")
       .build()
   )

   # Rotate a fragment 90° around the Z axis
   angle = np.pi / 2
   quat_z90 = [np.cos(angle / 2), 0, 0, np.sin(angle / 2)]  # [w, x, y, z]
   model, spec = (
       ModelBuilder()
       .place_fragment("elbow", pos=[0, 0, 0], quat=quat_z90)
       .build()
   )

add_free_body — free-floating props
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``add_free_body`` creates a body with a 6-DoF freejoint and a single collision
geom.  Use it for balls, boxes, paddles, obstacles, and any other scene prop
whose position you want to control at runtime.

.. code-block:: python

   import mujoco
   from myosuite.core.model_builder import ModelBuilder

   model, spec = (
       ModelBuilder()
       .attach_fragment("hand")
       .add_free_body(
           "my_ball",
           pos=[0.1, 0.0, 1.3],                 # world-frame position (m)
           geom_type=mujoco.mjtGeom.mjGEOM_SPHERE,
           geom_size=[0.025, 0, 0],              # [radius, 0, 0] for sphere
           rgba=[1.0, 0.4, 0.0, 1.0],            # orange
       )
       .build()
   )

Each free body adds **7 dof** to ``model.nq`` (3 translation + 4 quaternion).
Set the initial pose at runtime:

.. code-block:: python

   import mujoco, numpy as np
   from myosuite.core.model_builder import ModelBuilder

   model, spec = (
       ModelBuilder()
       .attach_fragment("hand")
       .add_free_body(
           "my_ball",
           pos=[0.1, 0.0, 1.3],
           geom_type=mujoco.mjtGeom.mjGEOM_SPHERE,
           geom_size=[0.025, 0, 0],
           rgba=[1.0, 0.4, 0.0, 1.0],
       )
       .build()
   )

   data = mujoco.MjData(model)
   jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "my_ball_free")
   qadr = model.jnt_qposadr[jid]
   data.qpos[qadr:qadr+3] = [0.2, 0.0, 1.5]   # new position
   data.qpos[qadr+3:qadr+7] = [1, 0, 0, 0]     # identity quaternion
   mujoco.mj_forward(model, data)

**Supported geom types and size conventions:**

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - ``geom_type``
     - ``geom_size`` meaning
   * - ``mjGEOM_SPHERE``
     - ``[radius, 0, 0]``
   * - ``mjGEOM_BOX``
     - ``[half-x, half-y, half-z]``
   * - ``mjGEOM_CYLINDER``
     - ``[radius, half-height, 0]``
   * - ``mjGEOM_CAPSULE``
     - ``[radius, half-height, 0]``
   * - ``mjGEOM_ELLIPSOID``
     - ``[semi-x, semi-y, semi-z]``


apply_transform — arbitrary MjSpec edits
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For anything not covered by the methods above, pass a callable that receives
and returns ``mujoco.MjSpec``:

.. code-block:: python

   import mujoco
   from myosuite.core.model_builder import ModelBuilder

   def _move_target(spec):
       spec.body("target").pos = [0.2, 0.0, 0.8]
       return spec

   model, spec = (
       ModelBuilder()
       .attach_fragment("elbow")
       .add_free_body(
           "target",
           pos=[0.3, 0.0, 0.8],
           geom_type=mujoco.mjtGeom.mjGEOM_SPHERE,
           geom_size=[0.015, 0, 0],
           rgba=[0, 1, 0, 0.5],
       )
       .apply_transform(_move_target)
       .build()
   )


Challenge environment examples *(partial parity)*
---------------------------------------------------

The examples below show what ModelBuilder assembles natively for each challenge
environment.  Each example notes what is missing vs. the full XML scene.
For the complete scene, use the Gymnasium entry point or load from XML directly.

.. list-table:: Parity summary
   :header-rows: 1
   :widths: 20 40 40

   * - Environment
     - Natively composed
     - Missing (needs ``apply_transform`` or XML)
   * - Baoding
     - hand + 2 balls (mass, condim)
     - tendons, target sites, floor/lighting
   * - TableTennis
     - arm + ball + table/net/paddle meshes
     - mirrored left arm, ``fluidcoef``, contact sites
   * - Relocate
     - arm + box object (mass, condim)
     - table, bin mocap body, slide joints
   * - Soccer
     - leg + sphere ball
     - torso/head, goal meshes, cube-map ball texture
   * - Die Reorient
     - hand fragment only
     - 12-capsule die body, dice texture, slide joints

Baoding balls (``myoChallengeBaodingP2-v1``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Hand + two spheres with correct mass (43 g) and torsional-friction contact.
**Missing:** tendons linking ball sites to target sites; target tracking sites;
scene lighting and floor (``myosuite_scene.xml``).

.. code-block:: python

   import mujoco
   from myosuite.core.model_builder import ModelBuilder

   model, spec = (
       ModelBuilder()
       .attach_fragment("hand")
       .add_free_body(
           "ball1",
           pos=[-0.227, -0.511, 1.452],
           geom_type=mujoco.mjtGeom.mjGEOM_SPHERE,
           geom_size=[0.022, 0, 0],    # 22 mm radius (nominal)
           rgba=[1.0, 0.8, 0.31, 1.0], # yellow
           mass=0.043,                 # 43 g — matches challenge XML
           condim=4,                   # torsional friction
       )
       .add_free_body(
           "ball2",
           pos=[-0.256, -0.552, 1.442],
           geom_type=mujoco.mjtGeom.mjGEOM_SPHERE,
           geom_size=[0.022, 0, 0],
           rgba=[0.84, 0.59, 0.53, 1.0],  # peach
           mass=0.043,
           condim=4,
       )
       .build()
   )
   # model.nq = hand_nq + 7 + 7  (two freejoints)

Or via the named recipe (equivalent):

.. code-block:: python

   from myosuite.core.model_builder import build_from_recipe
   import myosuite.core.model_recipes  # registers recipes

   model, spec = build_from_recipe("challenge_baoding")

Per-episode ball-size randomisation (P2 variant, radius ∈ [0.018, 0.024]):

.. code-block:: python

   import random, mujoco
   from myosuite.core.model_builder import ModelBuilder

   def make_baoding_model(radius: float) -> mujoco.MjModel:
       model, _ = (
           ModelBuilder()
           .attach_fragment("hand")
           .add_free_body("ball1", pos=[-0.227, -0.511, 1.452],
                          geom_type=mujoco.mjtGeom.mjGEOM_SPHERE,
                          geom_size=[radius, 0, 0], rgba=[1.0, 0.8, 0.31, 1.0],
                          mass=0.043, condim=4)
           .add_free_body("ball2", pos=[-0.256, -0.552, 1.442],
                          geom_type=mujoco.mjtGeom.mjGEOM_SPHERE,
                          geom_size=[radius, 0, 0], rgba=[0.84, 0.59, 0.53, 1.0],
                          mass=0.043, condim=4)
           .build()
       )
       return model

   r = random.uniform(0.018, 0.024)
   model = make_baoding_model(r)

TableTennis (``myoChallengeTableTennisP2-v0``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Right arm + ping-pong ball + table / net / paddle as mesh bodies with textures.
**Missing:** mirrored left arm (requires spec processing); ellipsoid fluid model of the ball
(``fluidcoef``, set it with :ref:`apply_transform <apply-transform>`); contact zone sites on own/opponent halves; immobilised legs.

.. code-block:: python

   import mujoco
   from pathlib import Path
   import myosuite
   from myosuite.core.model_builder import ModelBuilder

   assets = Path(myosuite.__file__).parent / "envs/myo/assets"

   model, spec = (
       ModelBuilder()
       .attach_fragment("arm")
       .add_free_body(
           "pingpong",
           pos=[0.0, -0.35, 1.5],
           geom_type=mujoco.mjtGeom.mjGEOM_SPHERE,
           geom_size=[0.02, 0, 0],        # 40 mm diameter
           rgba=[0.9, 0.9, 0.9, 1.0],
           mass=0.0027,                   # 2.7 g — matches challenge XML
           condim=4,
       )
       .add_mesh_body(
           "tabletennis_table",
           mesh_file=assets / "tabletennis_table.obj",
           texture_file=assets / "tabletennis.png",
           material_shininess=0.4, material_specular=0.2,
       )
       .add_mesh_body(
           "tabletennis_net",
           mesh_file=assets / "tabletennis_net.obj",
           texture_file=assets / "tabletennis.png",
           material_shininess=0.4, material_specular=0.2,
       )
       .add_mesh_body(
           "paddle",
           mesh_file=assets / "paddle.obj",
           texture_file=assets / "paddle_1k.png",
           pos=[0.0, -0.2, 1.3],
           material_shininess=0.4, material_specular=0.2,
       )
       .build()
   )

For the ellipsoid fluid model, set ``geom.fluid_ellipsoid`` and ``geom.fluid_coefs`` in
:ref:`apply_transform <apply-transform>`. MuJoCo computes fluid forces only with a nonzero ``option.density`` or
``option.viscosity``. ``myoChallengeTableTennisP2-v0`` has both at zero, so its ball has no drag. A nonzero value also
acts on the other bodies of the model:

.. code-block:: python

   import mujoco
   from myosuite.core.model_builder import ModelBuilder

   def add_ball_drag(spec):
       ball = spec.geom("pingpong")
       ball.fluid_ellipsoid = 1
       ball.fluid_coefs = [0.235, 0.25, 0.0, 1.0, 1.0]  # fluidcoef of the challenge XML
       spec.option.density = 1.225  # air, kg/m^3
       return spec

   model, spec = (
       ModelBuilder()
       .add_free_body(
           "pingpong",
           pos=[0.0, -0.35, 1.5],
           geom_type=mujoco.mjtGeom.mjGEOM_SPHERE,
           geom_size=[0.02, 0, 0],
           rgba=[0.9, 0.9, 0.9, 1.0],
           mass=0.0027,
       )
       .apply_transform(add_ball_drag)
       .build()
   )

Relocate (``myoChallengeRelocateP2-v0``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Arm + free-floating cube object.
**Missing:** static table geometry; 4-wall target bin (mocap body); the original
XML uses 6 separate slide/hinge joints on the object rather than a freejoint.

.. code-block:: python

   import mujoco
   from myosuite.core.model_builder import ModelBuilder

   model, spec = (
       ModelBuilder()
       .attach_fragment("arm")
       .add_free_body(
           "object",
           pos=[0.0, -0.25, 0.95],
           geom_type=mujoco.mjtGeom.mjGEOM_BOX,
           geom_size=[0.0284, 0.0284, 0.0284],
           rgba=[0.5, 0.2, 0.7, 1.0],
           mass=0.1,      # nominal 100 g (P2 range: 50–300 g)
           condim=4,
       )
       .build()
   )

Soccer (``myoChallengeSoccerP2-v0``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Leg fragment + FIFA size-5 ball.
**Missing:** torso / head composite; goal post mesh bodies; cube-map soccer-ball
texture; full scene lighting.

.. code-block:: python

   import mujoco
   from myosuite.core.model_builder import ModelBuilder

   FIFA_RADIUS = 0.117   # size-5 ball, 450 g
   model, spec = (
       ModelBuilder()
       .attach_fragment("leg")
       .add_free_body(
           "soccer_ball",
           pos=[2.0, 0.0, FIFA_RADIUS],
           geom_type=mujoco.mjtGeom.mjGEOM_SPHERE,
           geom_size=[FIFA_RADIUS, 0, 0],
           rgba=[0.95, 0.95, 0.95, 1.0],
           mass=0.45,   # 450 g
           condim=4,
       )
       .build()
   )

Die Reorient (``myoChallengeDieReorientP2-v0``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Hand fragment + a free box stand-in for the die. The 12-capsule textured die
from the challenge XML is not expressible with ``add_free_body`` (no
``imass`` / cube-map texture on ``MjsBody``). Use
``make_env("myoChallengeDieReorientP2-v0")`` for the full object.

.. code-block:: python

   import mujoco
   from myosuite.core.model_builder import ModelBuilder

   model, spec = (
       ModelBuilder()
       .attach_fragment("hand")
       .add_free_body(
           "die",
           pos=[-0.240, -0.535, 1.46],
           geom_type=mujoco.mjtGeom.mjGEOM_BOX,
           geom_size=[0.0284, 0.0284, 0.0284],
           rgba=[1.0, 1.0, 1.0, 1.0],
           mass=0.108,
           condim=4,
       )
       .build()
   )


Named recipes
-------------

For the most common configurations, pre-built recipes are registered via
:func:`myosuite.core.model_builder.model_recipe` and can be loaded with
:func:`build_from_recipe`:

.. code-block:: python

   from myosuite.core.model_builder import build_from_recipe
   import myosuite.core.model_recipes  # registers recipes

   model, spec = build_from_recipe("elbow_standard")
   model, spec = build_from_recipe("elbow_sarcopenia")   # 50 % muscle force
   model, spec = build_from_recipe("hand_standard")
   model, spec = build_from_recipe("full_arm")           # shoulder + elbow + hand
   model, spec = build_from_recipe("walk_standard")      # both legs, the right one with the OSL

Hand models and the thumb joint order
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Two hand models are in use, and they differ in the order of the two thumb CMC joints:

* The **composed hand** (``myo_sim`` >= 0.2.0; the ``hand_*`` and ``full_arm`` recipes) is used by the hand pose,
  reach and reorient tasks, Relocate and the SAR tasks. Its first CMC joint is ``cmc_flexion`` (range -0.78 to
  0.7) followed by ``cmc_abduction`` (-0.5 to 0.78); the hand joints carry the ``_r`` suffix.
* The **legacy hand** (``_legacy_hand_builder()``, the release-era ``myohand_*.xml`` files; the ``hand_key``,
  ``hand_hold`` and ``hand_pen`` recipes) is used by ``myoHandKeyTurn*``, ``myoHandObjHold*`` and
  ``myoHandPenTwirl*``. It has ``cmc_abduction`` (-0.5 to 0.78) first, then ``cmc_flexion`` (-0.78 to 0.7), without
  the ``_r`` suffix. These tasks keep it on purpose, because the public NPG policies of MyoSuite 2.x for these
  contact tasks depend on the joint order (observation and action layout), and a swapped order would make them
  behave differently.

The ``myo_sim`` refactor of 2026-06 (PR #111, released as 0.2.0) exchanged the names and ranges of the two thumb
joints; MyoSuite handles it in the pose targets (``tasks/basic/__init__.py``) and checks the order of the legacy
envs in ``test_hand_recipe_parity.py``. Use joint names, not qpos indices, when you write targets or keyframes.

Register your own recipe to share it across a project:

.. code-block:: python

   from myosuite.core.model_builder import ModelBuilder, model_recipe, build_from_recipe

   @model_recipe("my_reach_scene")
   def _my_scene(b: ModelBuilder) -> ModelBuilder:
       return (
           b.attach_fragment("elbow")
            .add_free_body("target", pos=[0.3, 0.0, 0.8],
                           geom_type=__import__("mujoco").mjtGeom.mjGEOM_SPHERE,
                           geom_size=[0.015, 0, 0], rgba=[0, 1, 0, 0.5])
       )

   model, spec = build_from_recipe("my_reach_scene")


Pathological conditions
-----------------------

.. code-block:: python

   from myosuite.core.model_builder import ModelBuilder

   # Sarcopenia: all muscles generate only 60 % of their peak force
   model, spec = (
       ModelBuilder()
       .attach_fragment("hand")
       .apply_sarcopenia(force_scale=0.6)
       .build()
   )

   # Combine: Baoding balls + sarcopenic hand
   import mujoco
   model, spec = (
       ModelBuilder()
       .attach_fragment("hand")
       .apply_sarcopenia(force_scale=0.5)
       .add_free_body("ball1", pos=[-0.227, -0.511, 1.452],
                      geom_type=mujoco.mjtGeom.mjGEOM_SPHERE,
                      geom_size=[0.022, 0, 0], rgba=[1.0, 0.8, 0.0, 1.0])
       .add_free_body("ball2", pos=[-0.256, -0.552, 1.442],
                      geom_type=mujoco.mjtGeom.mjGEOM_SPHERE,
                      geom_size=[0.022, 0, 0], rgba=[0.8, 0.6, 0.4, 1.0])
       .build()
   )


Joint actuators in place of muscles
-----------------------------------

A body without muscles helps to test a task before the harder muscle control. The example takes the torso with both
arms and hands from ``myo_sim`` and gives each independent joint a position actuator:

.. code-block:: python

   import mujoco
   import myo_sim
   from myo_sim.physics import strip_muscles_for_joint_torque_sim
   from myosuite.core.model_builder import ModelBuilder

   TORSO = {"flex_extension", "lat_bending", "axial_rotation"}

   def use_joint_actuators(spec: mujoco.MjSpec) -> mujoco.MjSpec:
       """Replace the muscles by one position actuator per independent joint."""
       spec = strip_muscles_for_joint_torque_sim(spec)
       for motor in spec.actuators:
           kp = 1000 if motor.target in TORSO else 20  # N·m/rad
           motor.set_to_position(kp=kp, dampratio=1, inheritrange=True)
       return spec

   model, spec = (
       ModelBuilder.from_spec(myo_sim.load_spec("myotorso_arms"))
       .apply_transform(use_joint_actuators)
       .build()
   )
   data = mujoco.MjData(model)

``data.ctrl`` holds one target angle in radians for each of the 57 actuators, within the range of the joint. The
actuators are called ``tau_<joint>``. The other joints follow through the joint equality constraints of the model, so
they get no actuator. Without the ``set_to_position`` line, the actuators are torque motors.

With these gains, the model holds its start pose against gravity within 3.5°. The torso needs the high gain: with 20 it
folds forward by 75°. Tune the gains for your task. The actuators have no force limit, so their torques can exceed
those of the muscles.


Caching
-------

``build()`` composes and compiles a new model on every call. It caches nothing, so you can edit the returned model and
spec.

:func:`~myosuite.core.model_builder.build_from_recipe` caches specs within a process. It keeps a spec from the second
build with the same recipe, ``edit_fn``, working directory and keyword arguments, and compiles a private copy of it on
every call. The cache does not see changes to the files that a recipe reads. After you edit a model file in a running
process, call :func:`~myosuite.core.model_builder.clear_spec_caches`. The environment variable
``MYOSUITE_SPEC_CACHE=0`` turns the cache off.


See also
--------

* :doc:`/architecture` — CPU Gymnasium and mjlab GPU backends
* :doc:`/environments` — complete environment listing
* ``myosuite/core/model_builder.py`` — source
* ``myosuite/core/model_recipes.py`` — built-in recipes
* ``myosuite/tests/test_model_builder.py`` — unit tests
* ``myosuite/tests/test_model_builder_scenes.py`` — challenge-environment scene tests
