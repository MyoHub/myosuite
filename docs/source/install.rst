Installation
============

Python 3.11+ is recommended (Python 3.10–3.14 is supported; the GPU ``[mjlab]`` extra needs Python ≤3.13).

MyoSuite requires MuJoCo 3.11 or newer. Supported platforms are Linux (x86_64 and AArch64), Windows (x86_64), and macOS on Apple Silicon. Use a native ARM64 Python interpreter on macOS. Intel macOS support ends with this release because MuJoCo 3.11 publishes macOS wheels for ARM64.

Security updates
~~~~~~~~~~~~~~~~

Use Python 3.11 or newer for patched Pillow (>=13.0.0) and filelock (>=4.2.5).
Python 3.10 remains supported, but their fixed releases no longer support it;
its compatible versions retain known security advisories. Upgrade Python to
receive these fixes.

Use an isolated environment: Gradio 6.31.0 requires Pillow <13 and cannot be
installed together with these patched MyoSuite image dependencies. MyoSuite
does not require Gradio.

From PyPI
~~~~~~~~~

.. code-block:: bash

   pip install -U myosuite

Python 3.15 CPU environments
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Native CPU environment construction and stepping do not require ONNX Runtime.
On Python 3.15 it is therefore an optional dependency, installed explicitly with
``pip install 'myosuite[onnx]'`` when using ONNX policy inference or verification.
The default dependencies on Python 3.10–3.14 are unchanged.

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
   pip install -e ".[rl]"        # CPU training (Stable-Baselines3)
   # or with uv: uv sync -p 3.11 --extra rl

MuJoCo 4 (experimental)
~~~~~~~~~~~~~~~~~~~~~~~

MyoSuite installs MuJoCo 3, which the published baselines were trained on. The CPU backend also runs on MuJoCo 4.0
to 4.2 (Python 3.11 or newer). To try it, override the version with `uv <https://docs.astral.sh/uv/>`_ in a fresh
environment:

.. code-block:: bash

   echo "mujoco==4.2.0" > mujoco4.txt
   uv pip install myosuite --override mujoco4.txt    # from source: -e . instead of myosuite

``uv pip check`` then reports that MyoSuite requires ``mujoco<4``; that is expected. Do not switch between MuJoCo 3
and 4 in place with ``pip``: it leaves a broken or mixed installation.

The ``mjlab`` and ``mjx`` extras need MuJoCo 3; for mjlab on MuJoCo 4.2, see *GPU training* below.
MuJoCo 4 moves some muscle paths and contacts, so several envs do not replay their MuJoCo 3 trajectories and
some baselines score differently; see *Compatibility notes for MuJoCo 4* in ``docs/baseline_checkpoints.md``.
CI runs the CPU tests on 4.2.0 after each merge to ``dev`` and for releases.

GPU training (mjlab)
~~~~~~~~~~~~~~~~~~~~

An NVIDIA GPU on Linux (tested) or Windows; on Apple Silicon Macs mjlab runs on the CPU only. The torch and Warp wheels on PyPI are built for the newest CUDA; on an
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

**MuJoCo 4.2 (experimental).** Released mjlab versions need MuJoCo 3. mjlab's development version supports
MuJoCo 4.2. Use this commit in a fresh environment without the ``mjlab``
extra (Python 3.11 or newer):

.. code-block:: bash

   echo "mujoco==4.2.0" > mujoco4.txt
   uv pip install -e ".[rl]" --override mujoco4.txt
   uv pip install --torch-backend=auto "mujoco==4.2.0" \
     "mjlab @ git+https://github.com/mujocolab/mjlab@ee7df0329cac999e9dec69415ee2346151fc9be9"

The published GPU policies were trained on MuJoCo 3. ``uv pip check`` reports MuJoCo 4 and the
newer ``mjviser`` that this mjlab needs; that is expected.

Musculoskeletal models ship in the ``myo-sim`` pip package; the few MPL, YCB and
furniture assets MyoSuite uses are bundled in the package. No git submodule checkout is required.
A source install uses the ``myo-sim`` pin in ``pyproject.toml``.

Model versions
~~~~~~~~~~~~~~

Each environment ID is registered for the ``myo-sim`` release series it runs on.
``make_env`` refuses an ID with an install hint when another series is installed,
and mjlab registers only the twins that run on the installed series. One
installation holds one series.

.. list-table::
   :header-rows: 1
   :widths: 18 52 30

   * - ``myo-sim``
     - Environment IDs
     - Install
   * - 0.2 or 0.3
     - Every ID of MyoSuite 3.1.0 and 3.2.0, including MyoChallenge and OSL.
       These IDs receive bug fixes only. 0.3 keeps the bodies of 0.2 and adds
       scaling.
     - Installed with MyoSuite. By hand: ``myo-sim==0.2.*`` or ``myo-sim==0.3.*``
   * - 1.0
     - IDs added for the new body models. None is registered yet.
     - ``myo-sim==1.0.*``, once released

Verify
~~~~~~

.. code-block:: bash

   python -c "import myosuite; print(len(myosuite.myosuite_env_suite), 'envs')"
   python -m myosuite.utils.examine_env --env_name myoElbowPose1D6MRandom-v0

On macOS the viewer needs ``mjpython`` instead of ``python``.

.. note::

   Run these commands from a directory that does not directly contain a folder named ``myosuite``, such as
   the parent of your clone. There Python imports that folder as a namespace package instead of the installed
   package, and fails with ``ImportError: cannot import name ... from 'myosuite' (unknown location)``, for
   editable and regular installs alike. Inside the clone, or anywhere else, it works.

Recovering a mixed MuJoCo installation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

If importing MyoSuite 3.1.0 fails with a missing ``libmujoco.so`` library,
run ``python -m pip show mujoco mujoco-core mjviser`` (with uv: ``uv pip show``).
If both MuJoCo 3 and ``mujoco-core`` 4 are installed, they may have overwritten
each other's files: ``mjviser`` 0.0.17 requires ``mujoco-core`` 4. For a 3.1.0
environment, start in a fresh virtual environment and run:

.. code-block:: bash

   python -m pip install "myosuite==3.1.0" "mjviser<0.0.17"  # with uv: uv pip install ...
   python -c "from myosuite import make_env; env = make_env('myoElbowPose1D6MRandom-v0'); env.reset(seed=0); env.step(env.action_space.sample()); env.close()"

MyoSuite 3.2.0 and later constrain ``mjviser`` for MuJoCo 3.

Minimal usage
~~~~~~~~~~~~~

.. code-block:: python

   from myosuite import make_env

   env = make_env("myoElbowPose1D6MRandom-v0")
   obs, info = env.reset(seed=0)
   obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
   env.close()
