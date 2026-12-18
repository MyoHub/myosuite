"""Subject personalisation arguments are rejected, not silently ignored."""

import pytest

from myosuite import make_env

pytestmark = pytest.mark.tier1


@pytest.mark.parametrize(
    "kwargs, name",
    [({"total_mass": 72.0}, "total_mass"), ({"scales": {"femur_r": 1.08}}, "scales")],
)
def test_personalisation_kwargs_rejected(kwargs, name):
    with pytest.raises(ValueError, match=name):
        make_env("myoLegWalk-v0", **kwargs)


@pytest.mark.parametrize(
    "kwargs", [{}, {"scales": None}, {"scales": {}}, {"total_mass": None}]
)
def test_default_unchanged(kwargs):
    env = make_env("myoLegWalk-v0", **kwargs)
    assert env.unwrapped.model.nq > 0
