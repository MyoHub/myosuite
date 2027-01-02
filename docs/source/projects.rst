Projects with Myosuite
#########################################

.. _projects:

* :ref:`myochallenge`
    * :ref:`myo_challenge_22`
    * :ref:`myo_challenge_23`
    * :ref:`myo_challenge_24`
    * :ref:`myo_challenge_25`
* :ref:`pub_with_myosuite`
    * :ref:`ref_myodex`
    * :ref:`ref_deprl`
    * :ref:`ref_lattic`
    * :ref:`ref_sar`
    * :ref:`ref_musclemimic`
    * :ref:`ref_myointeract`


.. _myochallenge:

MyoChallenge
========================================
MyoChallenge is an annual event organized by the MyoSuite team to advance our understanding
of the physiological motor control essential for dexterous and agile movements of the human body.

.. _myo_challenge_22:

MyoChallenge-2022: Learning Physiological Dexterity
++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

`MyoChallenge 2022 <https://sites.google.com/view/myochallenge>`__ : Learning Physiological Dexterity

This competition focuses on learning contact-rich manipulation skills for a physiologically
realistic musculo-skeletal hand. The goal of MyoChallenge is to push our understanding of physiological motor-control responsible
for nimble and agile movements of the human body. In the current edition of MyoChallenge,
we are focusing on developing controllers for contact rich dexterous manipulation behaviors.
This challenge builds upon the MyoSuite ecosystem -- a fast (>4000x faster) and contact-rich framework
for musculoskeletal motor control.



.. _myo_challenge_23:

MyoChallenge-2023: Towards Human-Level Dexterity and Agility
++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

`MyoChallenge 2023 <https://sites.google.com/view/myosuite/myochallenge/myochallenge-2023>`__ : Towards Human-Level Dexterity and Agility

Humans effortlessly grasp objects of diverse shapes and properties and execute
agile locomotion without overwhelming their cognitive capacities. This ability was acquired
through millions of years of evolution, which honed the symbiotic relationship between the central and
peripheral nervous systems and the musculoskeletal structure. Consequently, it is not surprising that
uncovering the intricacies of these complex, evolved systems underlying human movement remains a formidable
challenge. Advancements in neuromechanical simulations and data driven methods offer promising avenues to
overcome these obstacles.

.. _myo_challenge_24:


MyoChallenge 2024: Physiological Dexterity and Agility in Enhanced Humans
++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++


`MyoChallenge 2024 <https://sites.google.com/view/myosuite/myochallenge/myochallenge-2024>`__: Physiological Dexterity and Agility in Enhanced Humans

The movement generalization and environment adaptability skills displayed by humans using bionic extensions are
a testament to motor intelligence, a capability yet unmatched by current artificial intelligence.

Limb loss profoundly affects an individual's quality of life and independence. Bionic prosthetic limbs provide a chance to restore mobility and functionality, enabling
users to compensate for their lost limbs and regain motor abilities. The adaptability and movement skills of bionic limb users highlight a level of motor intelligence
that current artificial intelligence agents have yet to achieve.

The MyoChallenge 2024 will push the boundaries on how symbiotic human-robotic interaction needs to be coordinated to produce agile and dexterous behaviors.

.. _myo_challenge_25:

MyoChallenge 2025: Towards Human Athletic Intelligence
++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

`MyoChallenge 2025 <https://sites.google.com/view/myosuite/myochallenge/myochallenge-2025>`__: Towards Human Athletic Intelligence

The challenge had two tracks. In the table tennis rally, a model of the arm and the torso returns a ball. In the soccer shootout, a model of the legs and the torso shoots at a goal with a goalkeeper.
The `MyoChallenge 2025 paper <https://arxiv.org/abs/2605.15650>`__ describes the tasks and the results, and the :doc:`challenge page <challenge-doc2025>` documents the environments.

.. _pub_with_myosuite:

Publications with Myosuite
========================================


Please feel free to create a PR for your own project with Myosuite

.. _ref_myodex:

MyoDex: A Generalizable Prior for Dexterous Manipulation
++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

Caggiano, V., Dasari, S., Kumar, V. (2023). *International Conference on Machine Learning (ICML)*. `Paper <https://arxiv.org/abs/2309.03130>`__, `project page <https://sites.google.com/view/myodex>`__

MyoSuite 3.0.0 removed MyoDM, a set of environments for similar object manipulation tasks. The last release with MyoDM is 2.12.2. The maintainers state that MyoDM was not tuned to reproduce the MyoDex results (`discussion 357 <https://github.com/MyoHub/myosuite/discussions/357>`__).



.. _ref_deprl:

DEP-RL: Embodied Exploration for Reinforcement Learning in Overactuated and Musculoskeletal Systems
++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

Schumacher, P., Haeufle, D.F.B., Büchler, D., Schmitt, S., Martius, G. (2023). *International Conference on Learning Representations (ICLR)*. `Paper <https://openreview.net/forum?id=C-xa_D3oTj6>`__, `code <https://github.com/martius-lab/depRL>`__



.. _ref_lattic:

Lattice: Latent Exploration for Reinforcement Learning
++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

Chiappa, A.S., Marin Vargas, A., Huang, A.Z., Mathis, A. (2023). *Advances in Neural Information Processing Systems (NeurIPS)*. `Paper <https://arxiv.org/abs/2305.20065>`__, `code <https://github.com/amathislab/lattice>`__



.. _ref_sar:

SAR: Generalization of Physiological Agility and Dexterity via Synergistic Action Representation
++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++


Berg, C., Caggiano, V., Kumar, V. (2023). *Robotics: Science and Systems (RSS)*. `Paper <https://arxiv.org/abs/2307.03716>`__, `project page <https://sites.google.com/view/sar-rl>`__



.. _ref_musclemimic:

MuscleMimic: Towards Embodied AI with MuscleMimic: Unlocking full-body musculoskeletal motor learning at scale
++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

Li, C., Wang, C., Ziliotto, B., Simos, M., Kovecses, J., Durandau, G., Mathis, A. (2026). arXiv:2603.25544.
`Paper <https://arxiv.org/abs/2603.25544>`__, `code <https://github.com/amathislab/musclemimic>`__. Used for the full-body
tutorials 5.1-5.5; the motion data and retargeting sources are listed on :doc:`references`.



.. _ref_myointeract:

MyoInteract: A Framework for Fast Prototyping of Biomechanical HCI Tasks using Reinforcement Learning
+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

Bhattarai, A., Selder, H., Fischer, F., Fleig, A., Kristensson, P.O. (2026). *ACM Designing Interactive Systems Conference (DIS)*.
`Paper <https://arxiv.org/abs/2602.15245>`__, `DOI <https://doi.org/10.1145/3800645.3812899>`__. Builds on MyoSuite: designers set up
interaction tasks, user models and training from a GUI and train muscle-actuated simulated users within minutes.
