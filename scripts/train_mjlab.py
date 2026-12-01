# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Deprecated: runs ``myosuite-ppo mjlab`` (``myosuite_ppo.mjlab_train`` in ``training/ppo``).

The command line and its defaults are unchanged::

    python scripts/train_mjlab.py myoElbowPose1D6MRandom-v0 --env.scene.num-envs 1024

In a source checkout this uses ``training/ppo`` directly, so ``myosuite-ppo`` need not be
installed. Importing this file gives the ``myosuite_ppo.mjlab_train`` module itself.
"""

import importlib as _importlib
import os as _os
import sys as _sys
import warnings as _warnings
from pathlib import Path as _Path

_PPO_ROOT = _Path(__file__).resolve().parents[1] / "training" / "ppo"
if _PPO_ROOT.is_dir() and str(_PPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PPO_ROOT))
    # Worker processes (torchrunx) import the trainer too.
    _os.environ["PYTHONPATH"] = _os.pathsep.join(
        p for p in (str(_PPO_ROOT), _os.environ.get("PYTHONPATH", "")) if p
    )

_warnings.warn(
    "scripts/train_mjlab.py is deprecated and will be removed in MyoSuite 4.0; run "
    "`myosuite-ppo mjlab ...` with the same arguments (pip install --no-deps -e "
    "training/ppo, after MyoSuite from the same checkout).",
    DeprecationWarning,
    # Run as a script, the warning belongs to __main__ (shown); imported, to the importer.
    stacklevel=1 if __name__ == "__main__" else 2,
)

_trainer = _importlib.import_module("myosuite_ppo.mjlab_train")

if __name__ == "__main__":
    _trainer.main()
else:
    _sys.modules[__name__] = _trainer
    # A module object loaded by path (spec_from_file_location) gets the trainer's names too.
    globals().update(
        {k: v for k, v in vars(_trainer).items() if not k.startswith("__")}
    )
