# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.

"""Shoulder pose conversion for versions of myo_sim with ball joints."""

import myo_sim

retarget_holzbaur_qpos = getattr(myo_sim, "retarget_holzbaur_qpos", None)
