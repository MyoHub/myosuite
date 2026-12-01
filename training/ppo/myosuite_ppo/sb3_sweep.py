# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Helpers for the SB3 all-environment learnability sweep.

The helpers are defined once, in :mod:`myosuite.utils.sb3_sweep`, until MyoSuite 4.0;
this module re-exports the same objects without the ``DeprecationWarning`` that their
names there emit. ``solved_from_info`` stays in :mod:`myosuite.utils.sb3_sweep`, which
``scripts/render_sb3_solutions.py`` also uses, without a warning.
"""

from __future__ import annotations

import warnings

from myosuite.utils.sb3_sweep import solved_from_info

with warnings.catch_warnings():
    # The warning is meant for users of the old names, not for this re-export.
    warnings.simplefilter("ignore", DeprecationWarning)
    from myosuite.utils.sb3_sweep import (
        WinnerPpoConfig,
        budget_for,
        improved,
        improvement_threshold,
        is_excluded_env_id,
        parse_act_dim,
    )

__all__ = [
    "WinnerPpoConfig",
    "budget_for",
    "improved",
    "improvement_threshold",
    "is_excluded_env_id",
    "parse_act_dim",
    "solved_from_info",
]
