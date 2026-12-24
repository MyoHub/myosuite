"""Migration contracts for the canonical model-library scaler."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from myosuite.core import body_scaling

pytestmark = pytest.mark.tier1


def test_scaled_spec_is_an_independent_copy() -> None:
    spec = mujoco.MjSpec.from_string(
        '<mujoco><worldbody><body name="limb"><joint/>'
        '<geom type="capsule" size=".02 .2"/></body></worldbody></mujoco>'
    )
    source = spec.compile()
    before = source.geom_size.copy()
    scaled = body_scaling.scale_spec(spec, {"limb": 1.2})
    assert scaled is not spec
    np.testing.assert_array_equal(spec.compile().geom_size, before)
    np.testing.assert_allclose(scaled.compile().geom_size, before * 1.2)
