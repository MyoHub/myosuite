# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.

"""Smoke tests for MyoTorso + MuscleMimic bimanual composite MJCF."""

from __future__ import annotations

from pathlib import Path

import mujoco
import pytest

import myosuite
from myosuite.integrations.musclemimic.bimanual_model import (
    default_mimic_config,
)
from myosuite.integrations.musclemimic.myotorso_bimanual_model import (
    build_myotorso_bimanual_mimic_spec,
    build_native_myotorso_bimanual_mimic_spec,
    compile_myotorso_bimanual_mimic_mjmodel,
    save_myotorso_bimanual_mimic_xml,
)
from myosuite.tests.support.optional_deps import require_musclemimic_models

pytestmark = pytest.mark.tier1


def _config():
    return default_mimic_config()


def test_myotorso_bimanual_mimic_spec_compiles() -> None:
    """Composite spec should load and compile with dual arms + torso + legs.

    Exercises the external musclemimic_models MJCF path specifically (the
    body names asserted below - "thorax", "bimanual_attachment" - are unique
    to that package's model); see
    test_myotorso_bimanual_mimic_native_spec_compiles for the myo_sim-native
    fallback path.
    """
    require_musclemimic_models()
    spec, tag = build_myotorso_bimanual_mimic_spec(_config())
    assert tag == "myotorso_bimanual_mimic"
    m = spec.compile()
    assert m.nq >= 48
    assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "thorax") >= 0
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "bimanual_attachment")
    assert bid >= 0
    assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "humerus_r") >= 0
    assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "humerus_l") >= 0
    assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "L1_L2_FE") >= 0
    assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "pelvis_x") < 0
    assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "hip_flexion_r") < 0
    assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "femur_r") >= 0


def test_myotorso_bimanual_mimic_build_survives_a_concurrent_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second build between preparing and loading the first must not break it.

    Processes building at once interleave this way. No temporary file may be added.
    """
    require_musclemimic_models()
    from musclemimic_models import get_xml_path

    legs = Path(get_xml_path("myofullbody")).parents[1] / "leg" / "assets"
    arm = Path(myosuite.__file__).parent / "envs" / "myo" / "assets" / "arm"

    def temporary_files() -> set[Path]:
        return {*legs.glob("_tmp_*"), *arm.glob("*_myotorso_bimanual_host.xml")}

    # A killed build may have left some before this test.
    before = temporary_files()
    pending = [True]
    # Both loaders, so the test holds for either way of loading.
    for name in ("from_file", "from_string"):

        def load(*args, _load=getattr(mujoco.MjSpec, name), **kwargs):
            if pending:
                pending.clear()
                build_myotorso_bimanual_mimic_spec(_config())
            return _load(*args, **kwargs)

        monkeypatch.setattr(mujoco.MjSpec, name, staticmethod(load))

    spec, _ = build_myotorso_bimanual_mimic_spec(_config())
    spec.compile()
    assert not pending, "the second build never ran"
    assert temporary_files() <= before


def test_myotorso_bimanual_mimic_native_spec_compiles() -> None:
    """myo_sim-native fallback should compile with dual arms + torso + legs.

    Built directly: with musclemimic_models installed, the auto-selecting
    builder never takes the fallback.
    """
    m = build_native_myotorso_bimanual_mimic_spec(_config()).compile()
    assert m.nq >= 48
    assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso") >= 0
    assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "humerus_r") >= 0
    assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "humerus_l") >= 0
    assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "pelvis_x") < 0
    assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "hip_flexion_r") < 0


def test_myotorso_bimanual_mimic_mjmodel_solver_options() -> None:
    """Compiled model uses Mimic timestep and solver flags from config."""
    require_musclemimic_models()
    mj, _, _ = compile_myotorso_bimanual_mimic_mjmodel(_config())
    cfg = _config()
    assert mj.opt.timestep == float(cfg.sim_dt)
    assert mj.opt.iterations == int(cfg.model_iterations)


def test_myotorso_bimanual_mimic_saved_xml_loads(tmp_path: Path) -> None:
    """The monolithic MyoTorso+bimanual MJCF written to disk compiles on its own."""
    require_musclemimic_models()
    xml = save_myotorso_bimanual_mimic_xml(tmp_path / "myotorso_bimanual_mimic.xml")
    assert xml.is_file(), f"missing {xml}"
    m = mujoco.MjModel.from_xml_path(str(xml))
    assert m.nq >= 48
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "bimanual_attachment")
    assert bid >= 0
    assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "humerus_r") >= 0
    assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "humerus_l") >= 0
    assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "hip_flexion_r") < 0
