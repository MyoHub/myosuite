# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Stable-Baselines3 training callbacks.

``OnnxCheckpointCallback`` is defined once, in :mod:`myosuite.utils.sb3_callbacks`, until
MyoSuite 4.0; this module re-exports the same class without the ``DeprecationWarning``
that its name there emits.
"""

from __future__ import annotations

import warnings

with warnings.catch_warnings():
    # The warning is meant for users of the old name, not for this re-export.
    warnings.simplefilter("ignore", DeprecationWarning)
    from myosuite.utils.sb3_callbacks import OnnxCheckpointCallback

__all__ = ["OnnxCheckpointCallback"]
