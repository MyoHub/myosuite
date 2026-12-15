Installation
============

Python 3.11+ is recommended (Python 3.10–3.14 is supported; the GPU ``[mjlab]`` extra needs Python ≤3.13).

Security updates
~~~~~~~~~~~~~~~~

Use Python 3.11 or newer for patched Pillow (>=13.0.0) and filelock (>=4.2.5).
Python 3.10 remains supported, but their fixed releases no longer support it;
its compatible versions retain known security advisories. Upgrade Python to
receive these fixes.

Use an isolated environment: Gradio 6.31.0 requires Pillow <13 and cannot be
installed together with MyoSuite's patched image/plotting extras (``[viz]``,
``[rl]``, ``[mjlab]``, ``[mjx]``). Base ``pip install myosuite`` does not pull Pillow or
Gradio.

From PyPI
~~~~~~~~~

.. code-block:: bash

   pip install -U myosuite                       # minimal CPU simulation runtime
   pip install -U "myosuite[viz]"                # video export, plotting, HDF5 traces, mjviser
   pip install -U "myosuite[biomechanics]"       # solve_ik (mink) and static optimization / CMC (osqp)
   pip install -U "myosuite[capture]"            # .c3d marker files (ezc3d); HDF5 traces are in [viz]
   pip install -U "myosuite[onnx]"               # ONNX Runtime policy playback & verification
   pip install -U "myosuite[examples]"           # full tutorial / example dependency bundle
   pip install -U "myosuite[all]"                # all CPU extras (viz, biomechanics, capture, onnx, rl, musclemimic)

Python 3.15 CPU environments
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Native CPU environment construction and stepping ship with minimal base dependencies
(``numpy``, ``scipy``, ``mujoco``, ``myo-sim``, ``gymnasium``, ``huggingface_hub``,
``click``, ``termcolor``, ``ml-collections``, ``colorednoise``) and do not require ONNX Runtime.
Install ``pip install 'myosuite[onnx]'`` explicitly when using ONNX policy inference
or verification.

As of October 19, 2026, ONNX Runtime publishes no Python 3.15 wheels, including
in its official nightly feed. Use Python 3.14 for ONNX features until compatible
builds are available; the CPU environment path remains usable independently.
Other native packages still need compatible builds: h5py provides Python 3.15
wheels through its maintainer-supported
`nightly index <https://pypi.anaconda.org/scientific-python-nightly-wheels/simple/h5py/>`_,
and PyTorch CPU wheels are available from its
`official CPU index <https://download.pytorch.org/whl/cpu/>`_. Pin any nightly
artifacts used for reproducible environments.

From source
~~~~~~~~~~~

.. code-block:: bash

   git clone https://github.com/MyoHub/myosuite.git
   cd myosuite
   pip install -e ".[rl,viz]"    # CPU training (Stable-Baselines3) + offscreen video export
   # or with uv: uv sync -p 3.11 --extra rl --extra viz

GPU training (mjlab)
~~~~~~~~~~~~~~~~~~~~

An NVIDIA GPU on Linux (tested) or Windows; on macOS mjlab runs on the CPU only. The torch and Warp wheels on PyPI are built for the newest CUDA; on an
older driver they install but cannot use the GPU. `uv <https://docs.astral.sh/uv/>`_ picks the torch
build that matches your driver:

.. code-block:: bash

   uv pip install -e ".[mjlab]" --torch-backend=auto
   # with pip: install a matching torch first (nvidia-smi shows the driver's CUDA version), e.g.
   # pip install torch --index-url https://download.pytorch.org/whl/cu129 && pip install -e ".[mjlab]"

On a CUDA 12 driver, also install the CUDA 12 build of Warp from its
`releases <https://github.com/NVIDIA/warp/releases>`_ (otherwise mjlab fails with
``Invalid device identifier: cuda:0``), e.g. on Linux
``pip install --force-reinstall --no-deps https://github.com/NVIDIA/warp/releases/download/v1.18.0/warp_lang-1.18.0+cu12-py3-none-manylinux_2_28_x86_64.whl``.

Musculoskeletal models ship in the ``myo-sim`` pip package; the few MPL, YCB and
furniture assets MyoSuite uses are bundled in the package. No git submodule checkout is required.
A source install uses the ``myo-sim`` pin in ``pyproject.toml``.

Elbow, finger, arm and hand tasks
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The elbow pose and finger tasks use the XML files in ``myo-sim==0.2.5``, including the exoskeleton and motor variants. Arm reach requires the composed ``myoarm_r`` model. Hand pose and reach require the standalone right hand (``myohand_r``). A package that provides a full body can omit these models. Keep a separate Python environment for each model package.

From the MyoSuite source root, create an environment for the original models. These versions target Linux with an NVIDIA GPU and a CUDA 13 compatible driver.

.. code-block:: bash

   uv venv --python 3.12 .venv-limb
   uv pip install --python .venv-limb ".[mjlab]" "myo-sim==0.2.5" "mjlab==1.6.1" \
       "mujoco==3.11.0" "mujoco-warp==3.11.0" "torch==2.14.0" "warp-lang==1.20.1"
   uv pip check --python .venv-limb
   source .venv-limb/bin/activate

MuJoCo Warp 3.11 can overestimate tendon lengths. For example, `issue 1713 <https://github.com/google-deepmind/mujoco_warp/issues/1713>`_ reports a 0.33 mm discrepancy for the hand tendon ``EDC2_tendon_r``. This difference can change the observations after one step.

Run this example with the activated Python interpreter. It checks observation sizes and finite values after one step on CPU and one step in four CUDA worlds. The 90 registrations include 28 base tasks and 62 muscle condition variants.

.. code-block:: python

   import numpy as np
   import torch
   from myosuite import make_env, myosuite_env_suite

   families = (
       "ElbowPose1D6M", "FingerPose", "FingerReach",
       "ArmReach", "HandPose", "HandReach",
   )
   tasks = [name for name in myosuite_env_suite if any(f in name for f in families)]
   assert len(tasks) == 90, len(tasks)
   for name in tasks:
       with make_env(name) as cpu:
           cpu.reset(seed=42)
           action = np.zeros(cpu.action_space.shape, dtype=np.float32)
           obs, reward, *_ = cpu.step(action)
           assert np.isfinite(obs).all() and np.isfinite(reward), name
       gpu = make_env(name, backend="mjlab", device="cuda:0", num_envs=4)
       try:
           gpu.reset(seed=42)
           batch = torch.zeros((4, action.size), device="cuda:0")
           out, rewards, *_ = gpu.step(batch)
           assert out["actor"].shape == (4, obs.size), name
           assert torch.isfinite(out["actor"]).all(), name
           assert torch.isfinite(rewards).all(), name
       finally:
           gpu.close()
   print(len(tasks), "registrations passed")

Verify
~~~~~~

.. code-block:: bash

   python -c "import myosuite; print(len(myosuite.myosuite_env_suite), 'envs')"
   python -m myosuite.benchmarks.examine_env --env_name myoElbowPose1D6MRandom-v0

On macOS the viewer needs ``mjpython`` instead of ``python``.

.. note::

   Run these commands from a directory that does not directly contain a folder named ``myosuite``, such as
   the parent of your clone. There Python imports that folder as a namespace package instead of the installed
   package, and fails with ``ImportError: cannot import name ... from 'myosuite' (unknown location)``, for
   editable and regular installs alike. Inside the clone, or anywhere else, it works.

Minimal usage
~~~~~~~~~~~~~

.. code-block:: python

   from myosuite import make_env

   env = make_env("myoElbowPose1D6MRandom-v0")
   obs, info = env.reset(seed=0)
   obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
   env.close()
