Tutorials
=========

Notebooks live in the repository ``tutorials/`` directory, not under
``docs/source/``. `Notebook index, GitHub sources and installation notes <https://github.com/MyoHub/myosuite/blob/main/tutorials/README.md>`__.

Notebooks are numbered ``<track>.<number>``; extra files of ``X.Y`` live in ``tutorials/files/X.Y/``.

1. **Basics** — ``1.1_Get_Started`` (create an env and step it), ``1.2_Load_Policy`` (run an mjlab or SB3 checkpoint), ``1.3_Browser_Policy_mjswan`` (run a trained policy in the browser with mjswan)
2. **Training** — ``2.1_Train_SB3_Policy`` (PPO, CPU), ``2.2_Train_MjLab_Policy`` (GPU), ``2.3_SAR``, ``2.4_MyoReflex_Walk``
3. **Analysis** — ``3.1_Analyse_Movements``, ``3.2_Inverse_Kinematics``, ``3.3_Inverse_Dynamics``, ``3.4_Computed_Muscle_Control``, ``3.5_Playback_Mot_File``, ``3.6_Blender_Rendering`` (studio renders with volumetric muscles, :doc:`blender_rendering`), ``3.7_Marker_Retargeting`` (marker trajectories to a ``MotionClip``)
4. **Modelling and conditions** — ``4.1_Move_Hand_Fingers``, ``4.2_Fatigue_Modeling``, ``4.3_Modular_Task_Config``, ``4.4_Programmatic_Waypoint_Tasks`` (TERRA course, anatomical reference ghost, optional Blender preview)
5. **Full-body control and ChaseTag** — ``5.1_Fullbody_Load_Policy``, ``5.2_Fullbody_Train_Policy``, ``5.3_Fullbody_Train_MjLab_Policy``, ``5.4_Directional_Locomotion``, ``5.5_MuscleMimic_SAR``, ``5.6_ChaseTag_MyoChallenge``, ``5.7_ChaseTag_Steered_Teacher``

Muscle-condition IDs:

* Fatigue: ``myoFatiElbowPose1D6MRandom-v0`` (not ``…Fatigue…``)
* Sarcopenia: ``myoSarcElbowPose1D6MRandom-v0``
* Tendon transfer (hands): ``myoReafHandKeyTurnFixed-v0``

GPU training (NVIDIA GPU, Linux or Windows)::

   python scripts/train_mjlab.py myoElbowPose1D6MRandom-v0 --env.scene.num-envs 1024

Add ``--video True`` to record videos during training (it renders offscreen, so it also works on a remote, headless machine).
Walk-through: ``tutorials/2.2_Train_MjLab_Policy.ipynb``.

New CPU tasks subclass :class:`~myosuite.envs.gymnasium_env.MyoGymnasiumEnv`
and register with ``registry.register_env`` — see
``docs/source/developer/adding-a-new-task.md`` and :doc:`architecture`.
