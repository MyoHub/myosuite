MyoChallenge-2025 Documentations
#############################################


* :ref:`challenge25_table_tennis_rally`
* :ref:`challenge25_soccer_shootout`



.. _challenge25_table_tennis_rally:

Table Tennis Rally
--------------------------------------------------------------

The agent must hit a pingpong ball such that the ball lands on the opponent's side using a paddle. This task requires coordination of a
'myoArm' model and a 'myoTorso' model as to allow the agent to accurately hit the pingpong ball without missing and allowing enough force
so that the ball reaches within the dimensions of the opponent's side.


.. image:: images/MyoChallenge25TableTennis.png
    :width: 450
    :align: center



Objective
^^^^^^^^^^^^^^^^^^^^^^^^^^^

To develop a general policy to  engage in a high-speed rally.
Move the ball from the agent's side to the opposite side by hitting the ball with a paddle.



Action Space
^^^^^^^^^^^^^^^^^^^^^^^^
The action space includes three major parts, the :ref:`myoArm`, consisting of 63 muscles, the :ref:`myoTorso`, consisting of 210 muscles
and two position actuators for pelvis translation in the x,y plane.


Observation Space
^^^^^^^^^^^^^^^^^^^^^^^^^

The observation vector has 417 entries, in this order:

+-----------------------------------+---------------+-----------+
| **Description**                   | **Component** | **Count** |
+-----------------------------------+---------------+-----------+
| Pelvis Position                   | pelvis_pos    | 3         |
+-----------------------------------+---------------+-----------+
| Joint Positions                   | body_qpos     | 58        |
+-----------------------------------+---------------+-----------+
| Joint Velocities                  | body_qvel     | 58        |
+-----------------------------------+---------------+-----------+
| Ball Position                     | ball_pos      | 3         |
+-----------------------------------+---------------+-----------+
| Ball Velocity                     | ball_vel      | 3         |
+-----------------------------------+---------------+-----------+
| Paddle Position                   | paddle_pos    | 3         |
+-----------------------------------+---------------+-----------+
| Paddle Velocity                   | paddle_vel    | 3         |
+-----------------------------------+---------------+-----------+
| Paddle Orientation (quaternion)   | paddle_ori    | 4         |
+-----------------------------------+---------------+-----------+
| Paddle Reaching Error (see below) | reach_err     | 3         |
+-----------------------------------+---------------+-----------+
| Touching Information (see below)  | touching_info | 6         |
+-----------------------------------+---------------+-----------+
| Muscle Activations                | act           | 273       |
+-----------------------------------+---------------+-----------+





**Description of observations**

    - The paddle reaching error is the paddle position minus the ball position.
    - The touching information has one flag per kind of object that the ball touches, in this order:
        - Paddle: the paddle.
        - Own: the agent's half of the table.
        - Opponent: the opponent's half of the table.
        - Net: the net.
        - Ground: the ground.
        - Env: anything else.



**Ping Pong Object Properties**

+-----------------------+----------------------------------+
| **Object**            | **Properties**                   |
+-----------------------+----------------------------------+
| Table Top (Total)     | 2.74 × 1.52 × 1.59 m³            |
+-----------------------+----------------------------------+
| Table Top (Each Side) | 1.37 × 1.52 × 1.59 m³            |
+-----------------------+----------------------------------+
| Net                   | 0.01 × 1.825 × 0.305 m³          |
+-----------------------+----------------------------------+
| Paddle Handle         | Radius: 1.6 cm, Height: 5.1 cm   |
+-----------------------+----------------------------------+
| Paddle Face           | Radius: 9.3 cm, Height: 2 cm     |
+-----------------------+----------------------------------+
| Paddle Mass           | 150 g                            |
+-----------------------+----------------------------------+
| Ball Radius           | 2 cm                             |
+-----------------------+----------------------------------+
| Ball Mass             | 2.7 g                            |
+-----------------------+----------------------------------+
| Ball Inertia          | 7.2×10⁻⁷ kg·m²                   |
+-----------------------+----------------------------------+





Starting Criteria: Phase 1 :code:`myoChallengeTableTennisP1-v0`
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
- The ball starts with the same speed
- The agent has the same starting position
- The paddle initially starts in the grasping position with the hand,
  but is not connected.
- The starting position of the ball is randomly reset between [-1.20, -0.45, 1.50] and [-1.25, -0.50, 1.40] in x, y, z direction respectively at the start of the episode.
- Maximum time: 3 seconds

Starting Criteria: Phase 2 :code:`myoChallengeTableTennisP2-v0` (Please note the exact evaluation would be hidden.)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
- The ball starts with a different velocity, guaranteed to land on the model's side of the table
- The agent has the same starting position
- The paddle initially starts in the grasping position with the hand,
  but is not connected.
- Table Tennis Paddle: mass is randomized between 100g - 150g.
- Ball friction: sampled at each episode, sliding in [0.9, 1.1], torsional in [0.004, 0.006] and rolling in [0.00001, 0.00003]. The model's value is [1.0, 0.005, 0.0001]. The contacts of the ball have :code:`condim` 3, so only the sliding friction has an effect.
- The starting position of the ball is randomly reset between [-0.80, 0.50, 1.50] and [-1.25, -0.50, 1.40] in x, y, z direction respectively at the start of the episode.
- Maximum time: 3 seconds


Success Criteria
^^^^^^^^^^^^^^^^^^^^^^^^^

- The ball is hit by the paddle once and only once
- The ball touches the agent's side of the table at most once
- The ball hits the opponent's side of the table


Ranking Criteria
^^^^^^^^^^^^^^^^^^^^^^^^^

1. Success rate of hitting the ball (successful_attempts / total_attempts)
2. Effort: based on muscle activation energy



.. _challenge25_soccer_shootout:

Soccer Shootout
--------------------------------------------------------------

The locomotion task focuses on goal-scoring using dynamic muscular control.
The agent must kick a soccer ball, such that it enters the goal net. This task requires coordination of a 'myoLeg' model and a 'myoTorso' model as to
allow the agent to accurately hit the ball without missing and allowing enough force that the ball
reaches within the confines of the net.


.. image:: images/MyoChallenge25Soccer.png
    :width: 450
    :align: center



Objective
^^^^^^^^^^^^^^^^^^^^^^^^^^^

To develop policies that allow for coordinated locomotion and kicking of a ball to score goals
in a net with and without a goalkeeper.


Action Space
^^^^^^^^^^^^^^^^^^^^^^^^
The action space includes two major parts, the :ref:`myoLeg`, consisting of 80 leg muscles, and the :ref:`myoTorso`, consisting of 210 lumbar muscles.


Observation Space
^^^^^^^^^^^^^^^^^^^^^^^^^

The observation vector has 1273 entries, in this order. The sizes are those of MyoSuite 3. In MyoSuite 2, ``internal_qpos`` and
``internal_qvel`` had 46 entries, because the leg model had 14 more knee joints.

+-----------------------------------------+-----------------+-----------+
| **Description**                         | **Component**   | **Count** |
+-----------------------------------------+-----------------+-----------+
| Joint Angles (torso and legs)           | internal_qpos   | 32        |
+-----------------------------------------+-----------------+-----------+
| Joint Velocities (see below)            | internal_qvel   | 32        |
+-----------------------------------------+-----------------+-----------+
| Foot and Toe Contact Forces (see below) | grf             | 4         |
+-----------------------------------------+-----------------+-----------+
| Torso Orientation (world quaternion)    | torso_angle     | 4         |
+-----------------------------------------+-----------------+-----------+
| Pelvis Orientation (world quaternion)   | pelvis_angle    | 4         |
+-----------------------------------------+-----------------+-----------+
| Ball Position                           | ball_pos        | 3         |
+-----------------------------------------+-----------------+-----------+
| Root Pose (see below)                   | model_root_pos  | 7         |
+-----------------------------------------+-----------------+-----------+
| Root Velocity (see below)               | model_root_vel  | 6         |
+-----------------------------------------+-----------------+-----------+
| Muscle Lengths                          | muscle_length   | 290       |
+-----------------------------------------+-----------------+-----------+
| Muscle Velocities                       | muscle_velocity | 290       |
+-----------------------------------------+-----------------+-----------+
| Muscle Forces (see below)               | muscle_force    | 290       |
+-----------------------------------------+-----------------+-----------+
| Toe Position (Right)                    | r_toe_pos       | 3         |
+-----------------------------------------+-----------------+-----------+
| Toe Position (Left)                     | l_toe_pos       | 3         |
+-----------------------------------------+-----------------+-----------+
| 4 Position Coords (bounding goal area)  | goal_bounds     | 12        |
+-----------------------------------------+-----------------+-----------+
| Goalkeeper Position (x, y)              | goalkeeper_pos  | 2         |
+-----------------------------------------+-----------------+-----------+
| Time in seconds                         | time            | 1         |
+-----------------------------------------+-----------------+-----------+
| Muscle Activations                      | act             | 290       |
+-----------------------------------------+-----------------+-----------+

**Description of observations**

    - The joint velocities are multiplied by the control time step (0.01 s).
    - The contact forces are the touch sensors of the right foot, the right toes, the left foot and the left toes.
    - The root pose is the free joint of the body in the world frame, in the form of [x, y, z, qw, qx, qy, qz].
    - The root velocity is in the form of [vx, vy, vz, wx, wy, wz]. The linear part is in the world frame, the angular part in the body frame.
    - The muscle forces are divided by 1000. Muscle forces and velocities are clipped to [-100, 100].



**Soccer Object Properties**


+-----------------------+----------------------------------+
| **Object**            | **Properties**                   |
+-----------------------+----------------------------------+
| Soccer Net            | Width: 7.32 m, Height: 2.50 m    |
+-----------------------+----------------------------------+
| Ball Radius           | 0.117m                           |
+-----------------------+----------------------------------+
| Ball Mass             | 450g                             |
+-----------------------+----------------------------------+




Starting Criteria: Phase 1
^^^^^^^^^^^^^^^^^^^^^^^^^^^^
- The soccer ball is in a fixed location
- The agent starts every episode at [39, 0] in [x, y].
- The agent is always placed in front of the ball, facing the goal.
- The goalkeeper is stationary at a y position sampled between -3.3 and 3.3 at each episode.
- The episode ends early if the pelvis height falls below 0.2 m.
- Maximum time: 10 seconds

The organisers `named MyoSuite 2.10.0 <https://github.com/MyoHub/myosuite/discussions/313#discussioncomment-14118400>`__ for the official phase 1. That release has an agent start sampled in x [38, 39] and y [-1, 1], a goalkeeper at y = 0, a time limit of 20 seconds and no episode end on a fall. Its results are not comparable with results on the present environment.

Starting Criteria: Phase 2
^^^^^^^^^^^^^^^^^^^^^^^^^^^^
- The ball is placed in a fixed starting location.
- The starting position of the agent is randomly reset with x in [38, 39] and y in [-1, 1] at the start of the episode.
- The agent is always placed in front of the ball, facing the goal.
- Goalkeeper is now active, choosing between 3 movement strategies: Stationary (60 %), Random movement (30 %) and Track ball (10 %)
- Velocity of goalkeeper will also be randomized at each episode
- The episode ends early if the pelvis height falls below 0.2 m.
- Maximum time: 10 seconds

Success Criteria
^^^^^^^^^^^^^^^^^^^^^^^^^

1. The soccer ball is fully within the confines of the net.

Ranking Criteria
^^^^^^^^^^^^^^^^^^^^^^^^^

1. Success rate of scoring goals (goals_scored / total_attemps)
2. Effort: based on muscle activation energy

.. _challenge25_tutorial:


Challenge Tutorial
--------------------------------------------------------------

This section aims to provide the basics to get started with the challenge.

For a step-by-step tutorial, please check our :doc:`tutorials` page and :doc:`baselines` page. The `MyoChallenge 2025 paper <https://arxiv.org/abs/2605.15650>`__ describes a PPO baseline for the table tennis track and reports about 2 % success in phase 1. Its `checkpoint <https://huggingface.co/cheryl-tootty/mc25-tt-baseline/tree/4051710efbc11a432330223278e2f1aa877a5621>`__ was trained before MyoSuite 3. It returns 89 values, which the `evaluation agent <https://github.com/cherylwang20/myochallenge_2025eval/blob/20156989a16ebc8f48e78eece945111fb483563f/agent/agent_tabletennis_random.py>`__ expands to the 275 actions of the environment. There is no baseline for the soccer track.


.. code-block:: python

   from myosuite import make_env

   env = make_env("myoChallengeTableTennisP1-v0")
   obs, info = env.reset()
   for _ in range(10):
       obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
       if terminated or truncated:
           obs, info = env.reset()
   env.close()

The interactive MuJoCo window is not part of the Gymnasium ``step()`` loop.
On macOS open it with ``mjpython`` and ``env.unwrapped.mj_render()``. For class
notebooks prefer ``render_mode="rgb_array"`` and ``env.render()``.
