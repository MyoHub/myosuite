# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""What each MuscleMimic host keeps, on the packaged MJCF and on myo_sim's (#917)."""

from __future__ import annotations

import sys

import numpy as np
import pytest
from ml_collections import config_dict

from myosuite.integrations.musclemimic import bimanual_model as arms
from myosuite.integrations.musclemimic import fullbody_model as fullbody
from myosuite.integrations.musclemimic import myotorso_bimanual_model as torso
from myosuite.tests.support.optional_deps import require_musclemimic_models

pytestmark = pytest.mark.tier1

_ARM_SITES = arms.BODY2SITES_FOR_MIMIC
_FULLBODY_SITES = fullbody.FULLBODY_BODY2SITES_FOR_MIMIC


@pytest.mark.parametrize(
    ("build", "sites", "native", "hips", "ctrl_low"),
    [
        (arms.build_mimic_bimanual_spec, _ARM_SITES, False, None, {-1.0}),
        (arms.build_native_mimic_bimanual_spec, _ARM_SITES, True, None, {0.0}),
        (torso.build_myotorso_bimanual_mimic_spec, _ARM_SITES, False, 0, {-1.0, 0.0}),
        (torso.build_native_myotorso_bimanual_mimic_spec, _ARM_SITES, True, 0, {0.0}),
        (fullbody.build_mimic_fullbody_spec, _FULLBODY_SITES, False, 2, {-1.0}),
        (fullbody.build_native_mimic_fullbody_spec, _FULLBODY_SITES, True, 2, {-1.0}),
    ],
)
def test_host_sites_legs_and_control_range(build, sites, native, hips, ctrl_low):
    """Mimic sites sit on their bodies, and finger removal spares the hips."""
    if not native:
        require_musclemimic_models()
    built = build(config_dict.create(disable_fingers=True))
    model = (built if native else built[0]).compile()

    for body, site in sites.items():
        body = "torso" if native and body == "thorax" else body
        assert model.site(site).bodyid[0] == model.body(body).id, site
    joints = {model.joint(i).name for i in range(model.njnt)}
    bodies = {model.body(i).name for i in range(model.nbody)}
    assert "mcp2_flexion_r" not in joints and "mcp2_flexion_l" not in joints
    # None: no legs at all; 0: legs welded to the pelvis.
    assert ({"femur_r", "femur_l"} <= bodies) == (hips is not None)
    assert len(joints & {"hip_flexion_r", "hip_flexion_l"}) == (hips or 0)
    assert set(np.unique(model.actuator_ctrlrange[:, 0])) == ctrl_low


@pytest.mark.parametrize(
    ("build", "build_native", "model"),
    [
        (
            arms.build_mimic_bimanual_spec,
            arms.build_native_mimic_bimanual_spec,
            "myoarms",
        ),
        (
            torso.build_myotorso_bimanual_mimic_spec,
            torso.build_native_myotorso_bimanual_mimic_spec,
            "myotorso_arms",
        ),
        (
            fullbody.build_mimic_fullbody_spec,
            fullbody.build_native_mimic_fullbody_spec,
            "myofullbody",
        ),
    ],
)
def test_fallback_builds_the_native_host_of_the_variant(
    build, build_native, model, monkeypatch
):
    """Without musclemimic_models a host warns its caller and uses its myo_sim model."""
    monkeypatch.setitem(sys.modules, "musclemimic_models", None)
    config = config_dict.create(disable_fingers=True)
    with pytest.warns(UserWarning, match=f"myo_sim's own {model} ") as caught:
        spec, source = build(config)
    assert __file__ in {warning.filename for warning in caught}
    assert source == f"myo_sim:{model}"
    native = build_native(config)
    assert [body.name for body in spec.bodies] == [body.name for body in native.bodies]
    # Only the full body gets the [-1, 1] of musclemimic_models; the text says which.
    text = " ".join(str(warning.message) for warning in caught)
    unchanged = spec.compile().actuator_ctrlrange.min() == 0.0
    assert ("keep the ctrlrange [0, 1]" in text) == unchanged
    assert ("get the ctrlrange of musclemimic_models" in text) != unchanged


def test_myotorso_keeps_the_release_with_an_unread_model_path():
    """The MyoTorso host never reads model_path, so model_version still applies."""
    require_musclemimic_models()
    config = torso.default_myotorso_bimanual_mimic_config()
    config.model_version = "1.0.5"
    expected = torso.build_myotorso_bimanual_mimic_spec(config)[0].compile()
    config.model_path = "unread.xml"
    model = torso.build_myotorso_bimanual_mimic_spec(config)[0].compile()
    np.testing.assert_array_equal(model.geom_pos, expected.geom_pos)
