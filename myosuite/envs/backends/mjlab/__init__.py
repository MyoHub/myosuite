# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""mjlab backend task discovery module.

.. note::
    This is the **supported GPU training path**. MJX (JAX) is experimental.
    Task IDs share the CPU ``env_id`` (see :func:`list_mjlab_tasks`).

Task registration with ``mjlab.tasks`` runs via the dedicated entry-point module
registered in ``pyproject.toml`` as::

    [project.entry-points."mjlab.tasks"]
    myosuite = "myosuite.envs.backends.mjlab.bootstrap"

When mjlab is installed, importing this package registers all MyoSuite mjlab
tasks into ``mjlab.tasks.registry``; when ``mjlab`` has triggered deferred
entry-point discovery, registration completes once package initialization
finishes. Any registration failure raises immediately.

Public API::

    list_mjlab_tasks  — sorted MyoSuite task IDs registered in mjlab.tasks.registry
    MjlabEnvAccessor  — EnvAccessor implementation returning torch.Tensor
"""

from __future__ import annotations

import warnings
from typing import Any

from myosuite.envs.backends.mjlab.mjlab_env_base import MjlabEnvAccessor
from myosuite.envs.tasks.hand.baoding.mjlab_cfg import BaodingCfg
from myosuite.envs.backends.mjlab.configs.elbow_pose_cfg import ElbowPoseCfg
from myosuite.envs.backends.mjlab.configs.finger_pose_cfg import FingerPoseCfg
from myosuite.envs.backends.mjlab.configs.finger_reach_cfg import FingerReachCfg
from myosuite.envs.backends.mjlab.configs.hand_pose_cfg import HandPoseCfg
from myosuite.envs.backends.mjlab.configs.hand_reach_cfg import HandReachCfg
from myosuite.envs.tasks.fullbody.bimanual.mjlab_cfg import (
    MuscleMimicBimanualCfg,
)
from myosuite.envs.tasks.mimic.fullbody_mjlab_cfg import (
    MuscleMimicFullbodyCfg,
)
from myosuite.envs.tasks.games.tabletennis.mjlab_cfg import TableTennisCfg
from myosuite.envs.backends.mjlab.configs.walk_cfg import WalkCfg

# mjlab attaches each entity spec to its scene: the entity's own <option> is dropped (the
# physics options come from MujocoCfg) and attach reports differing compiler/visual settings.
# Masses, inertias and timestep are unaffected; hide exactly these two messages.
for _message in (
    r"Entity '.*' has non-default <option> fields",
    r"Attach conflict when attaching",
):
    warnings.filterwarnings("ignore", message=_message, category=UserWarning)


def list_mjlab_tasks() -> list[str]:
    """Return sorted MyoSuite task IDs registered in ``mjlab.tasks.registry``."""
    from myosuite.envs.backends.mjlab.bootstrap import _is_mjlab_installed

    if not _is_mjlab_installed():
        return []
    from myosuite.envs.backends.mjlab.tasks.registration import (
        list_mjlab_tasks as _list_mjlab_tasks,
    )

    return _list_mjlab_tasks()


def __getattr__(name: str) -> Any:
    if name == "REGISTERED_TASKS":
        warnings.warn(
            "myosuite.envs.backends.mjlab.REGISTERED_TASKS is deprecated; "
            "use list_mjlab_tasks() or mjlab.tasks.registry.list_tasks().",
            DeprecationWarning,
            stacklevel=2,
        )
        from myosuite.envs.backends.mjlab.bootstrap import _is_mjlab_installed

        if not _is_mjlab_installed():
            return {}
        from mjlab.tasks.registry import load_env_cfg

        return {task_id: type(load_env_cfg(task_id)) for task_id in list_mjlab_tasks()}
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "list_mjlab_tasks",
    "MjlabEnvAccessor",
    "ElbowPoseCfg",
    "FingerPoseCfg",
    "FingerReachCfg",
    "HandPoseCfg",
    "HandReachCfg",
    "WalkCfg",
    "BaodingCfg",
    "TableTennisCfg",
    "MuscleMimicBimanualCfg",
    "MuscleMimicFullbodyCfg",
]

from myosuite.envs.backends.mjlab.bootstrap import (  # noqa: E402
    finish_deferred_mjlab_bootstrap as _finish_deferred_mjlab_bootstrap,
)

_finish_deferred_mjlab_bootstrap(__name__)
del _finish_deferred_mjlab_bootstrap
