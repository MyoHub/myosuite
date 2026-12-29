Neuroscience Quick Start
=========================

This guide is for neuroscientists interested in using MyoSuite to study
motor control, sensory feedback, reflexes, and neuromuscular dynamics.

No machine learning background is required.

.. contents:: Contents
   :local:
   :depth: 2

Key Concepts
------------

MyoSuite models the musculoskeletal system using MuJoCo.
The mapping to neuroscience concepts is:

.. list-table::
   :header-rows: 1
   :widths: 35 35 30

   * - Neuroscience term
     - MyoSuite / MuJoCo equivalent
     - How to access
   * - Muscle excitation (proportional to neural drive)
     - ``data.ctrl`` (muscle excitation, 0–1)
     - ``env.unwrapped.data.ctrl``
   * - Muscle activation
     - ``data.act`` (filtered excitation, 0–1)
     - ``env.unwrapped.data.act``
   * - Muscle force
     - ``data.actuator_force`` (N; negative for muscle tension)
     - ``env.unwrapped.data.actuator_force``
   * - Proprioception (joint angle)
     - ``data.qpos`` (rad)
     - ``env.unwrapped.data.qpos``
   * - Proprioception (velocity, Ia)
     - ``data.qvel`` (rad/s)
     - ``env.unwrapped.data.qvel``
   * - Tendon length
     - ``data.ten_length``
     - ``env.unwrapped.data.ten_length``
   * - Tendon velocity
     - ``data.ten_velocity``
     - ``env.unwrapped.data.ten_velocity``
   * - Force feedback (Ib, GTO)
     - ``data.actuator_force``
     - ``env.unwrapped.data.actuator_force``
   * - Skin mechanoreceptors
     - Contact forces
     - ``data.contact``, ``mujoco.mj_contactForce``


Installation
------------

.. code-block:: bash

   pip install -U myosuite

See :doc:`install` for a from-source install and Python version support.


Simulating Proprioceptive Signals
-----------------------------------

The following example records signals analogous to muscle spindle (Ia, II)
and Golgi tendon organ (Ib) afferents during a reaching movement:

.. code-block:: python

    from myosuite import make_env
    import numpy as np

    # Create environment without automatic resets
    env = make_env('myoElbowPose1D6MRandom-v0', max_episode_steps=-1)
    obs, info = env.reset(seed=0)

    ia_afferent  = []   # velocity-sensitive (muscle spindle primary)
    ii_afferent  = []   # length-sensitive  (muscle spindle secondary)
    ib_afferent  = []   # force-sensitive   (Golgi tendon organ)


    # We'll apply a sinusoidal flexion-extension motion pattern
    movement_frequency = 0.5  # Hz
    excitation_scale = 2

    # Calling env.step advances the physics sim multiple times, ctrl_dt is the amount of total time that passes
    env_timestep = env.unwrapped._ctrl_dt
    for i in range(500):
        excitation = np.sin(2*np.pi*movement_frequency*i*env_timestep) * env.unwrapped.data.ten_J * excitation_scale
        obs, reward, terminated, truncated, info = env.step(excitation)
        d = env.unwrapped.data

        # Ia afferent: proportional to tendon velocity (sign preserved)
        ia_afferent.append(d.ten_velocity.copy())

        # II afferent: proportional to tendon length (subtract a rest length for the deviation)
        ii_afferent.append(d.ten_length.copy())

        # Ib afferent: proportional to actuator (muscle) force
        ib_afferent.append(np.abs(d.actuator_force.copy()))

    ia  = np.array(ia_afferent)
    ii  = np.array(ii_afferent)
    ib  = np.array(ib_afferent)

    print(f"Ia range:  {ia.min():.3f} – {ia.max():.3f} (tendon velocity units)")
    print(f"II range:  {ii.min():.3f} – {ii.max():.3f} (tendon length units)")
    print(f"Ib range:  {ib.min():.3f} – {ib.max():.3f} N")

    env.close()


Implementing a Stretch-Reflex Controller
-----------------------------------------

Instead of using a learned RL policy, you can write a simple reflex loop
that drives muscle excitations from sensory feedback.
This example implements a Ia-driven stretch reflex for the elbow:

.. code-block:: python

   from myosuite import make_env
   import numpy as np

   # add render_mode='human' to watch it (needs a display)
   env = make_env('myoElbowPose1D6MRandom-v0', normalize_act=False)
   obs, info = env.reset(seed=0)
   model = env.unwrapped.model
   data  = env.unwrapped.data

   # Map joint index → actuator indices that flex / extend it
   # (inspect model.actuator_trnid to build this automatically)
   GAIN = 0.2   # reflex gain
   scaled_gains = GAIN*np.where(data.ten_J>0, 1., -1.)  # sign based on flexor or extensor

   for step in range(1000):
       # Ia-like signal: joint velocity (positive = extension)
       joint_vel = data.qvel.copy()

       # Simple monosynaptic stretch reflex:
       # Flexors activate when joint extends (negative velocity → positive cmd)
       # Extensors activate when joint flexes (positive velocity → positive cmd)
       ctrl = np.clip(scaled_gains * joint_vel, 0, 1)

       obs, reward, terminated, truncated, info = env.step(ctrl)
       if terminated or truncated:
           obs, info = env.reset()

   env.close()

A more biologically realistic reflex controller (including co-activation and
reciprocal inhibition) is in ``tutorials/files/2.4/``.
See that notebook for playback of the published Song-Geyer walking gains.


Neuromuscular Fatigue Modeling
-------------------------------

MyoSuite implements the **three-compartment controller model with a rest-recovery
multiplier** (3CC-r; Xia & Frey-Law, 2008; Looft et al., 2018), which tracks active
(MA), fatigued (MF), and resting (MR) motor unit pools. Its per-muscle-group
parameters come from Frey-Law et al. (2012) and Rakshit et al. (2021); see
:doc:`fatigue_validation` for their sources and a comparison with measured
endurance times.

.. code-block:: python

   from myosuite import make_env
   from myosuite.core.config import EnvConfig
   import numpy as np

   # One 40 s episode: the registered episode is 2 s long, and a reset restores the muscles
   env = make_env(EnvConfig('myoFatiElbowPose1D6MFixed-v0', max_episode_steps=2000))
   obs, info = env.reset(seed=0)

   fatigued = []
   for _ in range(2000):
       # Apply sustained sub-maximal excitation
       ctrl = np.full(env.action_space.shape, 0.3)  # ~27 % excitation after the muscle sigmoid
       obs, reward, terminated, truncated, info = env.step(ctrl)

       # Fraction of motor units in the fatigued pool (MF), averaged over the muscles
       fatigued.append(env.muscle_fatigue.MF.mean())   # env.unwrapped.muscle_fatigue behind other wrappers

   print(f"Fatigued fraction: {fatigued[0]:.3f} → {fatigued[-1]:.3f}")

For detailed fatigue dynamics and recovery curves, see
``tutorials/4.2_Fatigue_Modeling.ipynb``.


Reaching with Fatigued Muscles
------------------------------

This example fatigues MyoArm by holding a posture, then reaches to that posture with an
unchanged controller. A PD law on a minimum-jerk reference sets the joint accelerations, and
static optimization turns them into excitations. The controller does not observe the fatigue.

.. code-block:: python

   import mujoco
   import numpy as np
   from myosuite import make_env
   from myosuite.biomechanics.static_optimization import StaticOptimizer
   from myosuite.core.muscle_conditions import CumulativeFatigue
   from myosuite.physics.joint_coupling import JointCouplings, project_joint_couplings

   DT, MOVE_TIME = 0.01, 0.6  # control step and duration of the reference movement [s]
   model = make_env('myoArmReachFixed-v0').unwrapped.model
   optimizer = StaticOptimizer(model)
   still = np.zeros(model.nv)

   def posture(elevation, elbow):
       """Joint positions for two joint angles [deg]; the shoulder girdle follows."""
       data = mujoco.MjData(model)
       data.joint('shoulder_elv_r').qpos = np.radians(elevation)
       data.joint('elbow_flexion_r').qpos = np.radians(elbow)
       project_joint_couplings(JointCouplings.from_model(model), data.qpos)
       return data.qpos.copy()

   def reach_time(hold, start=posture(10, 90), goal=posture(40, 60)):
       """Seconds until the fingertip stays within 3 cm of the goal for 0.1 s, or nan."""
       data = mujoco.MjData(model)
       data.qpos[:] = goal
       mujoco.mj_forward(model, data)
       target = data.site('IFtip').xpos.copy()

       # Hold the goal posture, then start the reach with the fatigued fraction this leaves
       fatigue = CumulativeFatigue(model)
       holding = optimizer.solve(goal, still, still).activation
       for _ in range(round(hold / DT)):
           fatigue.compute_act(holding, dt=DT)
       data.act[:] = np.minimum(optimizer.solve(start, still, still).activation, 1 - fatigue.MF)
       fatigue.load_state_dict({'MA': data.act, 'MF': fatigue.MF, 'MR': 1 - fatigue.MF - data.act})

       data.qpos[:] = start
       gain, inside = 6 / MOVE_TIME, 0
       for step in range(round(4 / DT)):
           s = min(step * DT / MOVE_TIME, 1)
           pos = start + (goal - start) * (10 * s**3 - 15 * s**4 + 6 * s**5)
           vel = (goal - start) * (30 * s**2 - 60 * s**3 + 30 * s**4) / MOVE_TIME
           acc = (goal - start) * (60 * s - 180 * s**2 + 120 * s**3) / MOVE_TIME**2
           acc += gain**2 * (pos - data.qpos) + 2 * gain * (vel - data.qvel)
           excitation = np.clip(optimizer.solve(data.qpos, data.qvel, acc).activation, 0, 1)
           data.ctrl[:] = fatigue.step(excitation, dt=DT)
           mujoco.mj_step(model, data, round(DT / model.opt.timestep))
           inside = inside + 1 if np.linalg.norm(data.site('IFtip').xpos - target) < 0.03 else 0
           if inside * DT >= 0.1:
               return (step + 1 - inside) * DT
       return np.nan

   for hold in (0, 60, 120, 240):
       print(f"{hold:3d} s hold: reach takes {reach_time(hold):.2f} s")

With myo_sim 0.3.0 and MuJoCo 3.17 the reach takes 0.50 s after 0 and 60 s of holding, 1.93 s
after 120 s and 2.33 s after 240 s. A higher or loaded posture tires the shoulder sooner, and the
hand may then never settle on the goal (``nan``). These times come from the model and this
controller. They have not been compared with measured reaches.


Sarcopenia (Age-Related Muscle Loss)
--------------------------------------

.. code-block:: python

   from myosuite import make_env
   import numpy as np

   # Sarcopenia variant: muscles generate only 50 % of peak force
   env_normal = make_env('myoElbowPose1D6MRandom-v0')
   env_sarco  = make_env('myoSarcElbowPose1D6MRandom-v0')

   # Compare force output under the same sequence of random actions
   for env, label in [(env_normal, 'Normal'), (env_sarco, 'Sarcopenia')]:
       obs, info = env.reset(seed=0)
       rng = np.random.default_rng(0)
       forces = []
       for _ in range(200):
           ctrl = rng.uniform(-1, 1, env.action_space.shape)
           obs, reward, terminated, truncated, info = env.step(ctrl)
           forces.append(env.unwrapped.data.actuator_force.copy())
       print(f"{label}: peak force = {max(abs(f).max() for f in forces):.1f} N")
       env.close()


Tendon Transfer / Reafferentation
-----------------------------------

The reafferentation variant models surgical tendon transfer
(EIP → EPL rerouting), creating a mismatch between motor command and
muscle action — a useful model for studying motor adaptation:

.. code-block:: python

   from myosuite import make_env

   env = make_env('myoReafHandPoseFixed-v0')
   obs, info = env.reset()
   for _ in range(500):
       obs, reward, terminated, truncated, info = env.step(env.action_space.sample())


Motor Noise (Signal-Dependent and Constant)
--------------------------------------------

Human motor commands are noisy, and the noise grows with the size of the command
(signal-dependent noise, Harris & Wolpert 1998). This noise produces the speed-accuracy
trade-off behind Fitts' law, so simulated users of interfaces (Fischer et al. 2021,
User-in-the-Box by Ikkala et al. 2022) add it to the controls. ``MotorNoiseWrapper`` adds it to
the muscle excitations ``u`` of the muscle envs (pose, reach, key-turn, object-hold, pen, torso, leg
and the MyoChallenge envs), and the mjlab twins apply it too:

.. math::

   u' = \mathrm{clip}\left(u + \sigma_{sd}\, u\, n_1 + \sigma_c\, n_2,\ 0,\ 1\right),
   \qquad n_1, n_2 \sim \mathcal{N}(0, 1)

with independent draws per muscle and per control step. The noise is applied after the
action-to-excitation mapping and before fatigue; motor (torque) actuators are not affected.
It is off by default. Envs whose pipeline does not run wrapper stages (for example MuscleMimic)
raise a ``TypeError`` instead of ignoring the wrapper.

.. code-block:: python

   from myosuite import make_env
   from myosuite.envs.wrappers import MotorNoiseWrapper
   from myosuite.terms.base_action import MotorNoiseCfg

   # Levels 0.103 (signal-dependent) and 0.185 (constant), after van Beers et al. (2004).
   env = MotorNoiseWrapper(make_env('myoElbowPose1D6MRandom-v0'), MotorNoiseCfg.van_beers_2004())
   # Any levels, also as a dict:
   env = MotorNoiseWrapper(make_env('myoElbowPose1D6MRandom-v0'),
                           {'signal_dependent_std': 0.1, 'constant_std': 0.02})
   obs, info = env.reset(seed=0)  # the noise comes from the env's seeded np_random

   # Noise and fatigue together: the stage order is fixed (noise, then fatigue), whatever the wrapping order.
   from myosuite.envs.wrappers import FatigueWrapper
   env = FatigueWrapper(MotorNoiseWrapper(make_env('myoElbowPose1D6MRandom-v0'), {'constant_std': 0.05}))

The same features can be listed in an ``EnvConfig``, which builds the CPU env **and** the mjlab twin identically
(the wrappers above work on the CPU env only):

.. code-block:: python

   from myosuite import make_env
   from myosuite.core.config import EnvConfig
   from myosuite.envs.wrappers import FatigueWrapper, MotorNoiseWrapper

   cfg = EnvConfig(
       'myoElbowPose1D6MRandom-v0',
       features=((MotorNoiseWrapper, {'motor_noise': {'constant_std': 0.05}}), FatigueWrapper),
   )
   env_cpu = make_env(cfg)                               # CPU
   env_gpu = make_env(cfg, backend='mjlab', num_envs=1024)  # GPU twin with the same noise and fatigue

For GPU training from the command line, ``scripts/train_mjlab.py ... --feature fatigue --feature 'motor-noise={"constant_std": 0.05}'``
takes the same features (see :doc:`quickstart_ml`).

Each wrapper can be applied **once** per env: a second ``MotorNoiseWrapper`` raises a ``ValueError``, and so does a
``FatigueWrapper`` on a ``myoFati*`` id (which already contains it). Wrap the base id, or change the options of the
installed wrapper (``env.set_motor_noise(...)``, ``env.set_fatigue_reset_random(...)``).

To add your own stage on the muscle excitations (a filter, a cap, per-muscle gains, ...), subclass
``ExcitationStage``: a function of the excitations ``u`` and the array module ``xp`` (numpy on the CPU env, torch on
mjlab), with an optional ``reset(env_ids)`` that clears per-episode state:

.. code-block:: python

   from myosuite.envs.muscle_stages import ExcitationStage
   from myosuite.envs.wrappers import ExcitationStageWrapper

   class Cap(ExcitationStage):
       name = 'cap'                       # runs after the built-in stages, in installation order
       def __call__(self, u, xp):
           return xp.clip(u, 0.0, 0.8)    # only operations numpy and torch share

   env = ExcitationStageWrapper(make_env('myoElbowPose1D6MRandom-v0'), Cap)

The stage runs on the CPU env and, when the id is registered with the wrapper, on the mjlab twin. The built-in stages
(noise, fatigue, reroute) run in a fixed order; custom stages run after them, in the order they were added. To insert
one earlier, set ``order`` to a priority between 10 (the env's own map) and 100 (the ``ctrl`` write); the built-ins are
noise 20, fatigue 30 and reroute 40. Two stages with the same explicit order raise a ``StageOrderWarning``. A stage that needs the env itself (``CtrlStageWrapper``) runs on the CPU only. To act on the raw
action instead, use a plain ``gymnasium.ActionWrapper``.

To configure both backends, register an env id with a ``MotorNoiseWrapper`` in its
``additional_wrappers``: the mjlab twin reads it from the CPU registration like the muscle
condition. For a single mjlab config, set ``env_cfg.actions["muscles"].motor_noise``. See
``docs/source/developer/cross-backend-contract.md`` for the order of operations and the random streams.

Mind the clip at low excitation: with the van Beers levels a command of ``u = 0.076`` (policy
output 0 through the sigmoid) is clipped to 0 in 34 % of the steps and its mean rises to 0.118,
so the constant term also acts as a tonic drive on idle muscles.

The levels are a starting point, not a calibration. They were estimated for human arm
movements and are applied here to every muscle's excitation once per control step (20 ms in
most envs). As an example, take an open-loop elbow flexion on ``myoElbowPose1D6MRandom-v0``:
a 0.1 s pulse on the three flexors (excitation 0.1 to 0.6) from 0.05 rad, then all muscles idle,
and the peak flexion angle over 0.6 s as the endpoint (400 trials per level, forearm length
0.27 m). Signal-dependent noise alone (0.103) gives an endpoint SD of 1 to 2 % of the movement
extent (0.2 to 0.8 cm), and almost none once the joint reaches its range limit. The constant term
alone (0.185) gives an endpoint SD of 3 to 7.5 cm, because it also drives the idle antagonists.
With both terms the spread is that of the constant term. Calibrate the levels against human
variability for your model and control rate.

References:

* Harris, C. M. & Wolpert, D. M. (1998). Signal-dependent noise determines motor planning.
  *Nature* 394, 780-784. doi:10.1038/29528
* van Beers, R. J., Haggard, P. & Wolpert, D. M. (2004). The role of execution noise in
  movement variability. *J. Neurophysiol.* 91, 1050-1063. doi:10.1152/jn.00652.2003
* Fischer, F., Bachinski, M., Klar, M., Fleig, A. & Müller, J. (2021). Reinforcement learning
  control of a biomechanical model of the upper extremity. *Sci. Rep.* 11, 14445.
  doi:10.1038/s41598-021-93760-1 (noise levels 0.103 and 0.185, "following van Beers et al.")
* Ikkala, A., Fischer, F., Klar, M., Bachinski, M., Fleig, A., Howes, A., Hämäläinen, P.,
  Müller, J., Murray-Smith, R. & Oulasvirta, A. (2022). Breathing life into biomechanical user
  models. *UIST '22*. doi:10.1145/3526113.3545689


Computed Muscle Control
------------------------

For feedforward control (driving muscles to reproduce a target motion without
RL), see ``tutorials/3.4_Computed_Muscle_Control.ipynb``.
This tutorial computes muscle excitations that minimise a muscular effort
cost while tracking a joint-angle trajectory.


Recording a Full Neural-Motor Trace
-------------------------------------

.. code-block:: python

   from myosuite import make_env
   import numpy as np

   env = make_env('myoElbowPose1D6MRandom-v0')
   obs, info = env.reset(seed=0)

   trace = []
   for _ in range(300):
       ctrl = env.action_space.sample()
       obs, reward, terminated, truncated, info = env.step(ctrl)
       d = env.unwrapped.data
       trace.append({
           "time":          d.time,
           "excitation":    d.ctrl.copy(),        # neural drive [0, 1]
           "activation":    d.act.copy(),         # muscle activation [0, 1]
           "muscle_force":  d.actuator_force.copy(),  # N
           "joint_angle":   d.qpos.copy(),        # rad
           "joint_vel":     d.qvel.copy(),        # rad/s
           "tendon_len":    d.ten_length.copy(),  # m
           "tendon_vel":    d.ten_velocity.copy(),# m/s
       })
       if terminated or truncated:
           obs, info = env.reset()

   # Convert to structured numpy arrays for analysis / plotting
   times = np.array([r["time"] for r in trace])
   excitations = np.array([r["excitation"] for r in trace])
   activations  = np.array([r["activation"]  for r in trace])
   forces       = np.array([r["muscle_force"] for r in trace])


Next Steps
----------

* ``tutorials/4.2_Fatigue_Modeling.ipynb`` — cumulative fatigue dynamics
* ``tutorials/3.4_Computed_Muscle_Control.ipynb`` — feedforward CMC
* ``tutorials/files/2.4/`` — Song-Geyer reflex walking baseline
* :doc:`quickstart_biomechanics` — kinematics and kinetics extraction
* :doc:`quickstart_rehabilitation` — clinical applications and assistive devices
