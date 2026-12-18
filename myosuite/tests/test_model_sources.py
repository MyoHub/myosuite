# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.

"""Envs registered against models from several installed model-package versions."""

from __future__ import annotations

import importlib
import sys
from collections.abc import Iterator
from pathlib import Path

import gymnasium as gym
import pytest

import myosuite
from myosuite import make_env
from myosuite.core import model_sources, registry
from myosuite.core.model_builder import build_from_recipe
from myosuite.core.model_sources import (
    DEFAULT_MODEL_SOURCE,
    ModelSource,
    get_model_source,
    import_model_source,
    model_source_available,
    register_model_source,
)
from myosuite.core.registry import register_env, unavailable_envs

pytestmark = pytest.mark.tier1

_ENTRY_POINT = "myosuite.envs.myo.tasks.basic.arm.reach:ReachEnvV0"
_MODEL = {"model_recipe": "finger"}
_PACKAGE = '''
"""Fake model package: myo_sim's models with {mass} times the mass."""
import myo_sim


def load_spec(name, **kwargs):
    spec = myo_sim.load_spec(name, **kwargs)
    for geom in spec.geoms:
        geom.density *= {mass}
    return spec
'''


def _fake_package(root: Path, import_name: str, version: str, mass: float) -> None:
    """Write an installed package *import_name* that composes heavier models."""
    (root / import_name).mkdir(parents=True)
    (root / import_name / "__init__.py").write_text(_PACKAGE.format(mass=mass))
    dist_info = root / f"{import_name}-{version}.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {import_name}\nVersion: {version}\n"
    )


@pytest.fixture
def sandbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Two fake model packages on ``sys.path``; all registries restored afterwards."""
    myosuite.register_all_envs()
    _fake_package(tmp_path, "fake_models_a", "1.2.0", mass=2.0)
    _fake_package(tmp_path, "fake_models_b", "2.0.0", mass=3.0)
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    live = (
        gym.registry,
        registry._ENV_REGISTRY,
        registry._REGISTERED_BY,
        registry._UNAVAILABLE,
        registry._MODEL_SOURCE,
        model_sources._SOURCES,
    )
    saved = tuple(dict(store) for store in live)
    model_sources.model_source_unavailable_reason.cache_clear()
    yield tmp_path
    for store, snapshot in zip(live, saved):
        store.clear()
        store.update(snapshot)
    model_sources.model_source_unavailable_reason.cache_clear()
    for name in ("fake_models_a", "fake_models_b"):
        sys.modules.pop(name, None)


def test_default_source_is_myo_sim_and_unchanged() -> None:
    """Existing envs keep the ``myo_sim`` source."""
    import myo_sim

    myosuite.register_all_envs()
    source = get_model_source(DEFAULT_MODEL_SOURCE)
    assert (source.import_name, source.required) == ("myo_sim", True)
    assert unavailable_envs() == {}
    assert all(
        registry._MODEL_SOURCE[env_id] == DEFAULT_MODEL_SOURCE
        for env_id in registry._ENV_REGISTRY
    )
    assert import_model_source(DEFAULT_MODEL_SOURCE) is myo_sim


def test_default_source_keeps_kwargs(sandbox: Path) -> None:
    """A default-source registration passes its env kwargs through untouched."""
    kwargs = {"model_path": "relative/model.xml", "frame_skip": 5}
    register_env("FakeDefault-v0", _ENTRY_POINT, kwargs=dict(kwargs))
    assert gym.spec("FakeDefault-v0").kwargs == kwargs


def test_absent_source_skips_registration(sandbox: Path) -> None:
    """An env of an optional source that is not installed is not registered."""
    register_model_source(ModelSource("absent", "fake_models_absent", "absent"))
    register_env(
        "FakeAbsent-v1",
        _ENTRY_POINT,
        model_source="absent",
        kwargs=_MODEL,
    )
    assert "FakeAbsent-v1" not in gym.registry
    assert "not installed" in unavailable_envs()["FakeAbsent-v1"]
    with pytest.raises(ImportError, match="model source 'absent'"):
        make_env("FakeAbsent-v1")
    with pytest.raises(ImportError):
        import_model_source("absent")


@pytest.mark.parametrize(
    ("version_spec", "registered"),
    [(">=1,<2", True), (">=2", False), ("", True)],
)
def test_version_spec_gates_registration(
    sandbox: Path, version_spec: str, registered: bool
) -> None:
    """The installed version (1.2.0) must satisfy the source's version spec."""
    register_model_source(
        ModelSource("a", "fake_models_a", "fake_models_a", version_spec)
    )
    register_env(
        "FakeA-v1",
        _ENTRY_POINT,
        model_source="a",
        kwargs=_MODEL,
    )
    assert ("FakeA-v1" in gym.registry) is registered
    assert model_source_available("a") is registered
    if not registered:
        assert "1.2.0" in unavailable_envs()["FakeA-v1"]


def test_one_recipe_builds_the_bodies_of_each_source(sandbox: Path) -> None:
    """``-v0``, ``-v1`` and ``-v2`` share a recipe and run on three model packages."""
    register_model_source(ModelSource("a", "fake_models_a", "fake_models_a"))
    register_model_source(ModelSource("b", "fake_models_b", "fake_models_b", ">=2"))
    task = gym.spec("myoFingerReachFixed-v0").kwargs
    masses = []
    for i, source in enumerate((DEFAULT_MODEL_SOURCE, "a", "b")):
        env_id = f"FakeFinger-v{i}"
        register_env(env_id, _ENTRY_POINT, model_source=source, kwargs=dict(task))
        env = make_env(env_id)
        masses.append(float(env.unwrapped.model.body_mass.sum()))
        env.close()
    assert gym.spec("FakeFinger-v0").kwargs["model_recipe"] == "finger"
    assert gym.spec("FakeFinger-v2").kwargs["model_recipe"] == "b:finger"
    assert masses[0] < masses[1] < masses[2]


def test_unqualified_recipe_override_keeps_the_env_source(sandbox: Path) -> None:
    """``model_recipe="finger"`` on an env of source ``a`` builds the bodies of ``a``."""
    register_model_source(ModelSource("a", "fake_models_a", "fake_models_a"))
    register_env(
        "FakeFinger-v1",
        _ENTRY_POINT,
        model_source="a",
        kwargs=dict(gym.spec("myoFingerReachFixed-v0").kwargs),
    )
    masses = []
    for overrides in ({}, {"model_recipe": "finger"}):
        env = make_env("FakeFinger-v1", **overrides)
        masses.append(float(env.unwrapped.model.body_mass.sum()))
        env.close()
    assert masses[0] == pytest.approx(masses[1])


def test_recipe_without_a_body_of_the_source_raises(sandbox: Path) -> None:
    """A recipe that reads the default models cannot serve another source."""
    register_model_source(ModelSource("a", "fake_models_a", "fake_models_a"))
    with pytest.raises(ValueError, match="takes no body from 'a'"):
        build_from_recipe("a:hand_keyturn")
    with pytest.raises(ValueError, match="comes from myo_sim"):
        build_from_recipe("a:elbow_standard")
    with pytest.raises(KeyError, match="Unknown model source"):
        build_from_recipe("unknown:finger")


def test_register_model_source_conflicts(sandbox: Path) -> None:
    """Names are unique, identical re-registration is a no-op, import names differ."""
    source = ModelSource("a", "fake_models_a", "fake_models_a")
    register_model_source(source)
    register_model_source(source)
    with pytest.raises(ValueError, match="already registered"):
        register_model_source(ModelSource("a", "fake_models_b", "fake_models_b"))
    with pytest.raises(ValueError, match="own import name"):
        register_model_source(ModelSource("b", "myo_sim", "myo-sim"))
    with pytest.raises(KeyError, match="Unknown model source"):
        register_env("FakeUnknown-v1", _ENTRY_POINT, model_source="unknown")


def test_env_id_keeps_its_model_source(sandbox: Path) -> None:
    """An id cannot move to another source, even when that source is absent."""
    register_model_source(ModelSource("a", "fake_models_a", "fake_models_a"))
    register_model_source(ModelSource("absent", "fake_models_absent", "absent"))
    register_env("FakeArm-v1", _ENTRY_POINT, model_source="a", kwargs=_MODEL)
    with pytest.raises(ValueError, match="runs on model source 'a'"):
        register_env("FakeArm-v1", _ENTRY_POINT, kwargs={"model_path": "x.xml"})
    with pytest.raises(ValueError, match="runs on model source 'myo_sim'"):
        register_env(
            "myoElbowPose1D6MRandom-v0",
            _ENTRY_POINT,
            model_source="absent",
            kwargs=_MODEL,
        )
    with pytest.raises(ValueError, match="already registered"):
        register_env("CartPole-v1", _ENTRY_POINT, model_source="absent", kwargs=_MODEL)
    assert "CartPole-v1" not in registry._REGISTERED_BY
    assert not {"myoElbowPose1D6MRandom-v0", "CartPole-v1"} & set(unavailable_envs())
    register_env("FakeLater-v1", _ENTRY_POINT, model_source="absent", kwargs=_MODEL)
    with pytest.raises(ValueError, match="runs on model source 'absent'"):
        register_env("FakeLater-v1", _ENTRY_POINT, kwargs={"model_path": "x.xml"})
    with pytest.raises(ValueError, match="already registered by"):
        exec(
            "register_env('FakeLater-v1', ep, model_source='absent', kwargs=kw)",
            {"__name__": "other_module", "register_env": register_env},
            {"ep": _ENTRY_POINT, "kw": _MODEL},
        )


@pytest.mark.parametrize("env_kwargs", [{}, {"model_path": "arm/model.xml"}])
def test_non_default_source_takes_a_recipe(
    sandbox: Path, env_kwargs: dict[str, str]
) -> None:
    """Files lack what the composer of a source adds to a body: rejected."""
    register_model_source(ModelSource("absent", "fake_models_absent", "absent"))
    with pytest.raises(ValueError, match="from a model_recipe, not from a file"):
        register_env(
            "FakePlain-v1", _ENTRY_POINT, model_source="absent", kwargs=env_kwargs
        )


def test_source_must_be_a_regular_package_with_its_own_name(sandbox: Path) -> None:
    """A bare directory is not installed; names and version specs are checked."""
    (sandbox / "fake_models_bare").mkdir()
    register_model_source(ModelSource("bare", "fake_models_bare", "bare"))
    assert not model_source_available("bare")
    with pytest.raises(ValueError, match="no colon"):
        register_model_source(ModelSource("b:c", "fake_models_b", "b"))
    with pytest.raises(ValueError, match="Invalid specifier"):
        register_model_source(ModelSource("b", "fake_models_b", "b", "1.0"))
    with pytest.raises(ValueError, match="top-level import name"):
        register_model_source(ModelSource("b", "pkg.fake_models_b", "b"))
    with pytest.raises(ValueError, match="Only the default"):
        register_model_source(ModelSource("b", "fake_models_b", "b", required=True))
