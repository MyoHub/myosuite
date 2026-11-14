Biomechanics
============

Musculoskeletal kinematics, retargeting, inverse dynamics, muscle redundancy solvers, and muscle effort metrics in :mod:`myosuite.biomechanics`.

Inverse kinematics
------------------

.. automodule:: myosuite.biomechanics.inverse_kinematics
   :members:

OpenSim motions
---------------

.. automodule:: myosuite.biomechanics.opensim_motion
   :members:

Motion retargeting
------------------

.. automodule:: myosuite.biomechanics.retarget
   :members:

.. automodule:: myosuite.biomechanics.retarget_smplh
   :members:

.. automodule:: myosuite.biomechanics.retarget_instanthmr
   :members:

Inverse dynamics
----------------

.. automodule:: myosuite.biomechanics.retarget
   :members:

.. automodule:: myosuite.biomechanics.smplh
   :members:

.. automodule:: myosuite.biomechanics.retarget_smplh
   :members:

Inverse dynamics & muscle redundancy
------------------------------------

.. automodule:: myosuite.biomechanics.inverse_dynamics
   :members:

.. automodule:: myosuite.biomechanics.static_optimization
   :members:

.. automodule:: myosuite.biomechanics.computed_muscle_control
   :members:

Uncertainty bands
-----------------

Every nominal and sampled frame must converge before quantiles are reported.
``UncertaintySolveError`` retains the failed result, sample index (``None`` for
the nominal model) and rejected frame indices. ``allow_inaccurate=True`` explicitly
accepts OSQP's ``solved inaccurate`` status; iteration failures and nonfinite
values still raise. Failed draws are not discarded or resampled.
Returned bands include every sample's status, iteration count and QP residuals;
the nominal diagnostics are on ``bands.nominal``.

.. automodule:: myosuite.biomechanics.uncertainty
   :members:

Muscle mesh reconstruction
--------------------------

.. automodule:: myosuite.viz.muscle_meshes
   :members:
