FORM-HOI landmark fitting
=========================

The fitted fingertips can overestimate how well a hand follows an object. In a sample of 20 episodes from `NVIDIA FORM-HOI <https://huggingface.co/datasets/nvidia/form-hoi/tree/46e25c0583db24d3d95e01a126170e8032f84bf5>`_, fingertip proximity reached an F1 score of 0.968 at 10 mm. Ten finger joints excluded from fitting reached 0.702. Evaluate both sets when comparing a change in landmark weights, morphology or solver settings.

Run the example
---------------

Download the :download:`example <../examples/form_hoi/benchmark_form_hoi.py>`, :download:`geometry tests <../examples/form_hoi/test_form_hoi.py>` and :download:`episode list <../examples/form_hoi/episodes.txt>`. The repository keeps them together under ``docs/examples/form_hoi``. The example reads local files. Obtain access to FORM-HOI and the `SOMA-X assets <https://huggingface.co/nvidia/SOMA-X/tree/466879a83d57eabf3d875ded2d869f2075f90348>`_ from NVIDIA. Follow the dataset and asset terms.

Use a separate environment with MyoSuite installed. The pilot used Python 3.13, myo-sim 0.2.5, MuJoCo 3.17.0, NumPy 2.5.4, SciPy 1.18.1 and CPU PyTorch 2.14.1. Install the additional example dependencies in this environment.

.. code-block:: console

   python -m pip install py-soma-x==0.2.3 point-cloud-utils==0.34.0 trimesh==5.2.4
   python -m pytest -q test_form_hoi.py

Start with one extracted episode. Set ``EPISODES`` to its parent directory and ``ASSETS`` to the SOMA directory containing ``SOMA_neutral.npz``, ``correctives_model.pt`` and the MHR files. Keep the following members for each episode. Include ``pose_valid_mask.npy`` whenever the archive supplies it.

.. code-block:: text

   EPISODES/
       EPISODE_ID/
           soma_params.npz
           ground_plane.json
           poses.npy
           pose_valid_mask.npy
           failure_segments.json
           object_mesh/output_aligned.glb

Run the command from the example directory. Use a separate output directory for each model and solver configuration.

.. code-block:: console

   python benchmark_form_hoi.py EPISODES ASSETS RESULTS --max-iters 30

The JSON file contains errors in millimetres and counts for three proximity thresholds. The NPZ file stores the fitted poses, landmark names, original frame indices, iteration counts, errors and surface distances. The arrays use metres. Source frames are sampled at 30 Hz. Two adjacent output rows can span a missing interval. Use the frame indices for temporal analyses.

Fit and evaluation
------------------

The example decodes the public SOMA rig with the episode's MHR identity and scale. It uses four CPU threads for decoding. Keep this count fixed across runs because floating point reductions can change source positions. The object poses use OpenCV coordinates. The script reverses the vertical and depth axes of the SOMA positions, then aligns both trajectories to the ground plane.

The example excludes the union of flagged intervals and invalid object poses. It aligns the pelvis to the hips at the start of each continuous interval. ``LandmarkIK`` then fits the hips, knees, ankles, toe bases, shoulders, elbows, wrists and ten fingertips. A separate ``LandmarkMap`` measures the thumb interphalangeal joints and the four distal interphalangeal joints per hand. These landmarks share kinematic chains with the fitted tips.

For each source and fitted landmark, the script computes the unsigned distance to the nearest triangle in the moving object's frame. At a given threshold a true positive requires both distances to be within the threshold. Sum the true positives, false positives and false negatives over episodes before calculating ``2 * TP / (2 * TP + FP + FN)``. A zero denominator leaves F1 undefined. Weight each episode's mean position error by its retained frame count.

The pilot retained 5,742 of 6,240 frames from six participants and 16 objects. It included 223 frames that reached the iteration cap. The 24 fitted landmarks had a mean error of 11.54 mm. The ten excluded joints had a mean error of 16.36 mm. At 10 mm those joints produced 3,369 true positives, 1,476 false positives and 1,389 false negatives.

.. list-table:: Pooled proximity F1 for myo-sim 0.2.5
   :header-rows: 1

   * - Threshold
     - Fitted tips
     - Excluded joints
   * - 5 mm
     - 0.921
     - 0.396
   * - 10 mm
     - 0.968
     - 0.702
   * - 20 mm
     - 0.984
     - 0.877

The convenience sample favours smaller archives. Adjacent frames and fingers within a participant are dependent. The reference positions come from video reconstruction. A point just inside the mesh can count as proximal. These scores cannot establish physical contact, force or grasp stability.
