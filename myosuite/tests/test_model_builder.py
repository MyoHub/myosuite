# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.

"""Unit tests for ModelBuilder (Phase 1)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from myosuite import make_env
from myosuite.physics.compliant_plant import _has_later_myo_sim, has_dgf_actuators


pytestmark = pytest.mark.tier1

# myo_sim provides the fragment XMLs; it is a core dependency, so this only
# skips in a stripped-down install.
_REQUIRES_MYO_SIM = pytest.mark.skipif(
    importlib.util.find_spec("myo_sim") is None,
    reason="Requires myo_sim package to build",
)


@pytest.fixture
def attachment_fragment() -> str:
    """Exercise static elbow XML or the composed hand on the installed provider."""
    return "elbow" if not _has_later_myo_sim() else "hand"


def test_model_builder_imports():
    """ModelBuilder and model_recipe are importable."""
    from myosuite.core.model_builder import ModelBuilder, model_recipe, get_recipe

    assert ModelBuilder is not None
    assert model_recipe is not None
    assert get_recipe is not None


def test_recipes_registered():
    """Standard recipes are registered after importing model_recipes."""
    import myosuite.core.model_recipes  # noqa: F401 — triggers registration
    from myosuite.core.model_builder import get_recipe

    for name in (
        "elbow_standard",
        "elbow_sarcopenia",
        "hand_standard",
        "walk_standard",
    ):
        fn = get_recipe(name)
        assert callable(fn), f"recipe {name!r} is not callable"


@_REQUIRES_MYO_SIM
@pytest.mark.parametrize(
    "env_id, model_name",
    [
        ("myoArmReachFixed-v0", "myoarm_r"),
        ("myoHandPoseFixed-v0", "myohand_r"),
        ("myoHandReachFixed-v0", "myohand_r"),
        ("myoHandReorient8-v0", "myohand_r"),
    ],
)
def test_missing_actor_reports_required_model(
    env_id: str, model_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A partial provider must identify the unavailable actor before assembly."""
    from myosuite.core import model_recipes

    monkeypatch.setenv("MYOSUITE_SPEC_CACHE", "0")
    monkeypatch.setattr(model_recipes, "_HAS_V1_PLANT", True)
    monkeypatch.setattr(model_recipes, "_AVAILABLE_COMPOSED", {"myolegs"})
    with pytest.raises(ImportError, match=f"myo_sim.*{model_name}"):
        make_env(env_id)


def test_get_recipe_unknown_raises():
    """get_recipe raises KeyError for unknown recipe names."""
    import myosuite.core.model_recipes  # noqa: F401
    from myosuite.core.model_builder import get_recipe

    with pytest.raises(KeyError, match="Unknown model recipe"):
        get_recipe("nonexistent_recipe_xyz")


def test_resolve_fragment_path_fallback() -> None:
    """_resolve_fragment_path resolves via myo_sim pip package or bundled fallback."""
    from myosuite.core.model_builder import _resolve_fragment_path

    path = _resolve_fragment_path("elbow" if not _has_later_myo_sim() else "torso")
    assert path.is_file(), f"Resolved path does not exist: {path}"
    assert path.suffix == ".xml"


@_REQUIRES_MYO_SIM
def test_model_builder_build_elbow() -> None:
    """Build the provider's static elbow or its reduced arm recipe."""
    import mujoco
    from myosuite.core.model_builder import ModelBuilder, build_from_recipe

    if not _has_later_myo_sim():
        model, spec = ModelBuilder().attach_fragment("elbow").build()
    else:
        from myo_sim.build.elbow import build_elbow_spec

        reference = build_elbow_spec().compile()
        model, spec = build_from_recipe("elbow_standard")
        assert (model.nq, model.nu) == (1, 6)
        assert model.joint(0).name == "elbow_flexion_r"
        assert has_dgf_actuators(model)
        np.testing.assert_array_equal(model.actuator_user, reference.actuator_user)
    assert isinstance(spec, mujoco.MjSpec)
    assert isinstance(model, mujoco.MjModel)
    assert model.nq > 0


@_REQUIRES_MYO_SIM
def test_place_fragment_sets_position(attachment_fragment: str) -> None:
    """place_fragment attaches with a non-zero offset that survives compilation."""
    import mujoco
    from myosuite.core.model_builder import ModelBuilder

    target_pos = np.array([0.1, 0.0, 0.5])
    model_ref, _ = ModelBuilder().attach_fragment(attachment_fragment).build()
    model, spec = (
        ModelBuilder().place_fragment(attachment_fragment, pos=target_pos).build()
    )
    assert isinstance(model, mujoco.MjModel)
    assert model.nbody == model_ref.nbody > 1

    # Every body's world position is shifted by exactly the offset.
    data_ref, data = mujoco.MjData(model_ref), mujoco.MjData(model)
    mujoco.mj_forward(model_ref, data_ref)
    mujoco.mj_forward(model, data)
    np.testing.assert_allclose(
        data.xpos[1:] - data_ref.xpos[1:] - target_pos, 0.0, atol=1e-12
    )


@_REQUIRES_MYO_SIM
def test_add_free_body_increases_nq(attachment_fragment: str) -> None:
    """add_free_body adds 7 dof (freejoint) to the compiled model."""
    from myosuite.core.model_builder import ModelBuilder

    model_bare, _ = ModelBuilder().attach_fragment(attachment_fragment).build()
    model_with, _ = (
        ModelBuilder()
        .attach_fragment(attachment_fragment)
        .add_free_body("prop", pos=[0.2, 0.0, 0.1])
        .build()
    )
    assert model_with.nq == model_bare.nq + 7
    assert model_with.nbody == model_bare.nbody + 1


@_REQUIRES_MYO_SIM
def test_multiple_free_bodies(attachment_fragment: str) -> None:
    """Multiple add_free_body calls each add 7 dof."""
    from myosuite.core.model_builder import ModelBuilder

    n_objects = 3
    model_bare, _ = ModelBuilder().attach_fragment(attachment_fragment).build()
    builder = ModelBuilder().attach_fragment(attachment_fragment)
    for i in range(n_objects):
        builder.add_free_body(f"obj_{i}", pos=[i * 0.1, 0.0, 0.1])
    model_multi, _ = builder.build()
    assert model_multi.nq == model_bare.nq + 7 * n_objects
    assert model_multi.nbody == model_bare.nbody + n_objects


def test_model_builder_build_returns_distinct_models():
    """Each build() call returns a distinct MjModel instance."""
    import mujoco

    from myosuite.core.model_builder import ModelBuilder

    b = ModelBuilder()
    model1, _ = b.build()
    model2, _ = b.build()
    assert isinstance(model1, mujoco.MjModel)
    assert model2 is not model1


# --- Minimal OBJ mesh fixture ---
# A tetrahedron (4 vertices, 4 triangular faces) satisfies MuJoCo's minimum.
_MINIMAL_OBJ = """\
v 0.0 0.0 0.0
v 1.0 0.0 0.0
v 0.5 1.0 0.0
v 0.5 0.5 1.0
f 1 2 3
f 1 2 4
f 1 3 4
f 2 3 4
"""


def _make_minimal_png() -> bytes:
    """Generate a valid 1x1 white RGB PNG using only stdlib modules."""
    import struct
    import zlib

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    sig = b"\x89PNG\r\n\x1a\n"
    ihdr = _chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
    idat = _chunk(b"IDAT", zlib.compress(b"\x00\xff\xff\xff"))  # filter + RGB white
    iend = _chunk(b"IEND", b"")
    return sig + ihdr + idat + iend


_MINIMAL_PNG = _make_minimal_png()


@pytest.fixture()
def minimal_mesh(tmp_path):
    """Return path to a minimal valid OBJ mesh file."""
    p = tmp_path / "test_mesh.obj"
    p.write_text(_MINIMAL_OBJ)
    return p


@pytest.fixture()
def minimal_texture(tmp_path):
    """Return path to a minimal valid PNG texture file."""
    p = tmp_path / "test_tex.png"
    p.write_bytes(_MINIMAL_PNG)
    return p


def test_add_mesh_body_missing_mesh_raises():
    """add_mesh_body raises FileNotFoundError for a non-existent mesh file."""
    from myosuite.core.model_builder import ModelBuilder

    with pytest.raises(FileNotFoundError, match="Mesh file not found"):
        ModelBuilder().add_mesh_body("obj", mesh_file="/nonexistent/mesh.obj")


def test_add_mesh_body_missing_texture_raises(minimal_mesh):
    """add_mesh_body raises FileNotFoundError for a non-existent texture file."""
    from myosuite.core.model_builder import ModelBuilder

    with pytest.raises(FileNotFoundError, match="Texture file not found"):
        ModelBuilder().add_mesh_body(
            "obj",
            mesh_file=minimal_mesh,
            texture_file="/nonexistent/tex.png",
        )


def test_add_mesh_body_compiles(minimal_mesh):
    """add_mesh_body produces a valid compiled MjModel."""
    import mujoco
    from myosuite.core.model_builder import ModelBuilder

    model, spec = (
        ModelBuilder()
        .add_mesh_body("prop", mesh_file=minimal_mesh, pos=[0.0, 0.0, 0.5])
        .build()
    )
    assert isinstance(model, mujoco.MjModel)
    assert model.nmesh == 1
    assert model.nbody > 1  # worldbody + prop
    # freejoint → 7 dof
    assert model.nq == 7


def test_add_mesh_body_with_texture_compiles(minimal_mesh, minimal_texture):
    """add_mesh_body with a texture file compiles and registers the texture."""
    import mujoco
    from myosuite.core.model_builder import ModelBuilder

    model, spec = (
        ModelBuilder()
        .add_mesh_body(
            "prop",
            mesh_file=minimal_mesh,
            pos=[0.0, 0.0, 0.5],
            texture_file=minimal_texture,
        )
        .build()
    )
    assert isinstance(model, mujoco.MjModel)
    assert model.nmesh == 1
    assert model.ntex == 1
    assert model.nmat == 1


def test_add_mesh_body_no_texture_uses_rgba(minimal_mesh):
    """Without a texture, the material still compiles (rgba-only rendering)."""
    import mujoco
    from myosuite.core.model_builder import ModelBuilder

    model, spec = (
        ModelBuilder()
        .add_mesh_body(
            "prop",
            mesh_file=minimal_mesh,
            rgba=[1.0, 0.0, 0.0, 1.0],
        )
        .build()
    )
    assert isinstance(model, mujoco.MjModel)
    assert model.ntex == 0  # no texture loaded
    assert model.nmat == 1  # but material is still created


@_REQUIRES_MYO_SIM
def test_add_mesh_body_combined_with_fragment(
    minimal_mesh: Path, minimal_texture: Path, attachment_fragment: str
) -> None:
    """add_mesh_body works alongside attach_fragment."""
    from myosuite.core.model_builder import ModelBuilder

    model_bare, _ = ModelBuilder().attach_fragment(attachment_fragment).build()
    model_with, _ = (
        ModelBuilder()
        .attach_fragment(attachment_fragment)
        .add_mesh_body(
            "prop",
            mesh_file=minimal_mesh,
            pos=[0.3, 0.0, 0.1],
            texture_file=minimal_texture,
        )
        .build()
    )
    assert model_with.nq == model_bare.nq + 7
    assert model_with.nmesh >= 1
    assert model_with.ntex >= 1


# ---------------------------------------------------------------------------
# attach_spec tests
# ---------------------------------------------------------------------------


def _make_minimal_spec():
    import mujoco

    s = mujoco.MjSpec()
    body = s.worldbody.add_body(name="test_body")
    body.add_geom(
        name="test_geom", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.01, 0, 0]
    )
    return s


def test_attach_spec_basic():
    """attach_spec() accepts a pre-built MjSpec and produces a valid model."""
    import mujoco
    from myosuite.core.model_builder import ModelBuilder

    model, spec = ModelBuilder().attach_spec(_make_minimal_spec(), name="test").build()
    assert isinstance(model, mujoco.MjModel)
    assert model.nbody > 1  # worldbody + test_body


def test_attach_spec_body_present():
    """Body from the inline spec is reachable by name in the compiled model."""
    import mujoco
    from myosuite.core.model_builder import ModelBuilder

    model, _ = ModelBuilder().attach_spec(_make_minimal_spec(), name="test").build()
    body_names = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)
        for i in range(model.nbody)
    ]
    assert any("test_body" in (n or "") for n in body_names)


def test_attach_spec_combined_with_free_body():
    """attach_spec can be chained with add_free_body."""
    from myosuite.core.model_builder import ModelBuilder

    model, _ = (
        ModelBuilder()
        .attach_spec(_make_minimal_spec(), name="test")
        .add_free_body("ball", pos=[0.1, 0, 0])
        .build()
    )
    assert model.nbody > 2  # worldbody + test_body + ball


def _myo_sim_has_compose() -> bool:
    """Return whether myo_sim ships the compose API that the hand recipes use."""
    try:
        from myo_sim.build.compose import build_right_hand_from_arm_spec  # noqa: F401

        return True
    except ImportError:
        return False


@pytest.mark.skipif(
    not _myo_sim_has_compose(), reason="myo_sim.build.compose not available"
)
def test_hand_standard_recipe_via_compose():
    """hand_standard recipe builds a valid hand model via myo_sim compose path."""
    import mujoco
    from myosuite.core.model_builder import build_from_recipe

    model, spec = build_from_recipe("hand_standard")
    assert isinstance(model, mujoco.MjModel)
    assert model.nu > 0
    assert model.njnt > 0


@pytest.mark.skipif(
    not _myo_sim_has_compose(), reason="myo_sim.build.compose not available"
)
def test_attach_spec_hand_from_arm():
    """attach_spec with myo_sim composed hand produces a model with finger joints."""
    import mujoco
    from myo_sim.build.compose import build_right_hand_from_arm_spec
    from myosuite.core.model_builder import ModelBuilder

    hand_spec = build_right_hand_from_arm_spec()
    assert isinstance(hand_spec, mujoco.MjSpec)
    model, _ = ModelBuilder().attach_spec(hand_spec, name="hand").build()
    assert isinstance(model, mujoco.MjModel)
    # MyoHand: 23 joints driven by 39 muscles, including the finger joints.
    assert (model.njnt, model.nu) == (23, 39)
    joint_names = {
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
        for i in range(model.njnt)
    }
    assert {"mcp2_flexion_r", "ip_flexion_r"} <= joint_names


@pytest.mark.skipif(
    not _myo_sim_has_compose(), reason="myo_sim.build.compose not available"
)
def test_hand_standard_numerically_equivalent_to_myo_sim_main():
    """hand_standard recipe must be structurally equivalent to myo_sim.load('myohand_r').

    myo_sim.load('myohand_r') attaches the same hand spec to a passive torso
    scaffold, so njnt/nu and all joint+actuator names must match exactly.
    """
    import mujoco
    import myo_sim
    from myosuite.core.model_builder import build_from_recipe

    # Myosuite side: hand_standard recipe (hand-only, no torso).
    m_recipe, _ = build_from_recipe("hand_standard")

    # myo_sim side: composed myohand_r (torso scaffold + same hand).
    m_ref, _ = myo_sim.load("myohand_r")

    # Structural counts must match.
    assert (
        m_recipe.njnt == m_ref.njnt
    ), f"njnt mismatch: recipe={m_recipe.njnt} myo_sim={m_ref.njnt}"
    assert (
        m_recipe.nu == m_ref.nu
    ), f"nu mismatch: recipe={m_recipe.nu} myo_sim={m_ref.nu}"

    def _joint_names(m):
        return sorted(
            mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(m.njnt)
        )

    def _actuator_names(m):
        return sorted(
            mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)
        )

    assert _joint_names(m_recipe) == _joint_names(m_ref), "joint names diverge"
    assert _actuator_names(m_recipe) == _actuator_names(m_ref), "actuator names diverge"

    # Joint range equivalence (order-independent via name lookup).
    for jnt_id in range(m_recipe.njnt):
        name = mujoco.mj_id2name(m_recipe, mujoco.mjtObj.mjOBJ_JOINT, jnt_id)
        ref_id = mujoco.mj_name2id(m_ref, mujoco.mjtObj.mjOBJ_JOINT, name)
        lo_r, hi_r = m_recipe.jnt_range[jnt_id]
        lo_f, hi_f = m_ref.jnt_range[ref_id]
        assert (
            abs(lo_r - lo_f) < 1e-6 and abs(hi_r - hi_f) < 1e-6
        ), f"joint {name!r}: range ({lo_r:.4f},{hi_r:.4f}) != ({lo_f:.4f},{hi_f:.4f})"


@pytest.mark.skipif(
    not _myo_sim_has_compose(), reason="myo_sim.build.compose not available"
)
def test_attach_fragment_hand_routes_through_compose():
    """attach_fragment('hand') must use myo_sim compose, not the bundled static XML.

    Verified by checking that joint names carry the _r suffix produced by the
    compose pipeline (prune_arm_spec_to_hand) rather than the un-suffixed names
    in the legacy myo_sim hand/myohand.xml.
    """
    import mujoco
    from myosuite.core.model_builder import ModelBuilder

    model, _ = ModelBuilder().attach_fragment("hand").build()
    assert model.njnt == 23
    assert model.nu == 39
    joint_names = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
        for i in range(model.njnt)
    ]
    assert all(
        n.endswith("_r") for n in joint_names
    ), f"Expected all joints to end with '_r' (compose path); got: {joint_names}"


def test_model_builder_from_xml_string_and_from_spec():
    """In-memory seeds compile and accept transforms."""
    import mujoco
    from myosuite.core.model_builder import ModelBuilder

    xml = """
    <mujoco model="tiny">
      <worldbody>
        <body name="box" pos="0 0 0.1">
          <geom type="box" size="0.05 0.05 0.05"/>
          <freejoint/>
        </body>
      </worldbody>
    </mujoco>
    """
    model, spec = ModelBuilder.from_xml_string(xml).build()
    assert isinstance(model, mujoco.MjModel)
    assert model.nbody >= 2

    def _rename(s: mujoco.MjSpec) -> mujoco.MjSpec:
        s.worldbody.add_site(name="marker", size=[0.01, 0, 0])
        return s

    model2, _ = ModelBuilder.from_spec(spec).apply_transform(_rename).build()
    assert model2.nsite >= 1


def test_legacy_hand_recipes_compile_without_wrapper_xml():
    """Contact-hand recipes seed from shared assets via in-memory MjSpec."""
    from pathlib import Path

    import myosuite.core.model_recipes  # noqa: F401
    from myosuite.core.model_builder import build_from_recipe

    wrapper = (
        Path(__file__).resolve().parents[1]
        / "envs"
        / "assets"
        / "hand"
        / "myohand_legacy.xml"
    )
    assert not wrapper.exists(), "legacy wrapper XML must not ship"

    for recipe, counts in (
        ("hand_keyturn", (40, 101, 330)),
        ("hand_hold", (40, 99, 330)),
        ("hand_pen", (41, 106, 334)),
    ):
        model, _ = build_from_recipe(recipe)
        assert (model.nbody, model.ngeom, model.nsite) == counts
        names = [model.joint(i).name for i in range(model.njnt)]
        cmc = [n for n in names if "cmc" in n]
        assert cmc[:2] == ["cmc_abduction", "cmc_flexion"]


def _counting_recipe(calls: list[int]):
    """Recipe building one free box; appends to *calls* on every build."""
    from myosuite.core.model_builder import ModelBuilder

    def _recipe(b: ModelBuilder) -> ModelBuilder:
        calls.append(1)
        return b.add_free_body("box", geom_size=[0.1, 0.1, 0.1])

    return _recipe


def test_build_from_recipe_keeps_the_spec_from_its_second_build(monkeypatch):
    """A recipe is built at most twice per process; each call gets its own spec and model."""
    from myosuite.core import model_builder

    calls: list[int] = []
    monkeypatch.setitem(
        model_builder._RECIPES, "_test_counting", _counting_recipe(calls)
    )
    kept = model_builder._recipe_spec.cache_info().currsize
    model_builder.build_from_recipe("_test_counting")
    assert model_builder._recipe_spec.cache_info().currsize == kept
    model_a, spec_a = model_builder.build_from_recipe("_test_counting")
    spec_a.worldbody.add_body(name="edit_of_a")
    spec_a.geoms[0].size = [0.5, 0.5, 0.5]
    model_a.geom_size[:] = 9.0
    model_b, spec_b = model_builder.build_from_recipe("_test_counting")
    model_builder.build_from_recipe("_test_counting")

    assert len(calls) == 2
    assert model_builder._recipe_spec.cache_info().currsize == kept + 1
    assert spec_b is not spec_a and model_b is not model_a
    assert spec_b.body("edit_of_a") is None
    np.testing.assert_array_equal(model_b.geom_size, [[0.1, 0.1, 0.1]])
    np.testing.assert_array_equal(spec_b.geoms[0].size, [0.1, 0.1, 0.1])


def test_build_from_recipe_cache_keys_recipe_and_cwd(monkeypatch, tmp_path):
    """Re-registering a recipe or changing directory builds the spec again."""
    from myosuite.core import model_builder

    calls: list[int] = []
    monkeypatch.setitem(
        model_builder._RECIPES, "_test_counting", _counting_recipe(calls)
    )
    for _ in range(3):
        model_builder.build_from_recipe("_test_counting")
    assert len(calls) == 2  # kept from the second build on
    monkeypatch.chdir(tmp_path)
    model_builder.build_from_recipe("_test_counting")
    assert len(calls) == 3
    monkeypatch.setitem(
        model_builder._RECIPES, "_test_counting", _counting_recipe(calls)
    )
    model_builder.build_from_recipe("_test_counting")
    assert len(calls) == 4


def test_build_from_recipe_keys_registered_spec_callback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Replacing a spec callback rebuilds only that recipe and keeps private copies."""
    from collections.abc import Callable

    import mujoco

    from myosuite.core import model_builder

    calls: list[float] = []
    regular_calls: list[int] = []
    unrelated_calls: list[int] = []

    def factory(radius: float) -> Callable[[], mujoco.MjSpec]:
        def build() -> mujoco.MjSpec:
            calls.append(radius)
            spec = mujoco.MjSpec()
            spec.worldbody.add_geom(size=[radius, 0.0, 0.0])
            return spec

        return build

    name = "_test_registered_spec"
    monkeypatch.setitem(model_builder._RECIPES, name, _counting_recipe(regular_calls))
    monkeypatch.setitem(model_builder._SPEC_RECIPES, name, factory(0.1))
    monkeypatch.setitem(
        model_builder._RECIPES,
        "_test_unrelated_spec",
        _counting_recipe(unrelated_calls),
    )
    for _ in range(3):
        model_builder.build_from_recipe("_test_unrelated_spec")
        model, _ = model_builder.build_from_recipe(name)
        assert model.geom_size[0, 0] == pytest.approx(0.1)

    model_builder.register_spec_recipe(name, factory(0.2))
    for _ in range(3):
        model, spec = model_builder.build_from_recipe(name)
        assert model.geom_size[0, 0] == pytest.approx(0.2)
        model.geom_size[:] = 9.0
        spec.geoms[0].size = [0.9, 0.0, 0.0]
    model_builder.build_from_recipe("_test_unrelated_spec")

    assert calls == [0.1, 0.1, 0.2, 0.2]
    assert regular_calls == []
    assert len(unrelated_calls) == 2


def test_build_from_recipe_caches_the_edit_with_the_recipe(monkeypatch):
    """An edit_fn runs once, on the uncompiled recipe spec; the plain recipe stays unedited."""
    from myosuite.core import model_builder

    calls: list[int] = []
    edits: list[int] = []
    monkeypatch.setitem(
        model_builder._RECIPES, "_test_counting", _counting_recipe(calls)
    )

    def _edit(spec) -> None:
        edits.append(1)
        spec.worldbody.add_site(name="edited")

    edited = [
        model_builder.build_from_recipe("_test_counting", edit_fn=_edit)[0]
        for _ in range(3)
    ]
    plain, _ = model_builder.build_from_recipe("_test_counting")
    assert len(edits) == 2  # the third edited call is served from the cache
    assert len(calls) == 3
    assert [model.nsite for model in edited] == [1, 1, 1]
    assert plain.nsite == 0


def test_recipe_edit_fn_and_recursive_immobilize_skip_throwaway_compiles() -> None:
    """Recipe edits run before compilation and recursive_immobilize accepts temp_model=None."""
    import mujoco

    from myosuite.core import model_builder
    from myosuite.core.model_builder import ModelBuilder
    from myosuite.tests.support.model_compare import assert_same_model
    from myosuite.utils.spec_processing import recursive_immobilize

    spec_a = mujoco.MjSpec()
    child_a = spec_a.worldbody.add_body(name="arm")
    child_a.add_geom(size=[0.05, 0.0, 0.0])
    child_a.add_joint(name="hinge_a", type=mujoco.mjtJoint.mjJNT_HINGE)
    child_a.add_site(name="tip_a")
    spec_b = spec_a.copy()

    removed = recursive_immobilize(spec_a, spec_a.copy().compile(), spec_a.body("arm"))
    assert removed == [0]
    assert recursive_immobilize(spec_b, None, spec_b.body("arm")) == []
    assert_same_model(spec_a.compile(), spec_b.compile())

    seen_specs: list[mujoco.MjSpec] = []

    def _prune(spec: mujoco.MjSpec) -> None:
        seen_specs.append(spec)
        spec.delete(spec.meshes[0])
        spec.delete(spec.worldbody.bodies[0])

    def _recipe(builder: ModelBuilder) -> ModelBuilder:
        def _seed(spec: mujoco.MjSpec) -> mujoco.MjSpec:
            spec.add_mesh(name="pruned_before_compile", file="missing_pruned_mesh.stl")
            body = spec.worldbody.add_body(name="tmp")
            body.add_geom(size=[0.02, 0.0, 0.0])
            return spec

        return builder.apply_transform(_seed)

    model_builder._RECIPES["_test_uncompiled_edit"] = _recipe
    try:
        model, _ = model_builder.build_from_recipe(
            "_test_uncompiled_edit", edit_fn=_prune
        )
        assert model.nbody == 1
        assert len(seen_specs) == 1
    finally:
        model_builder._RECIPES.pop("_test_uncompiled_edit", None)


def test_spec_cache_opt_out_builds_every_call(monkeypatch):
    """MYOSUITE_SPEC_CACHE=0 builds the recipe on every call and keeps nothing."""
    from myosuite.core import model_builder

    monkeypatch.setenv("MYOSUITE_SPEC_CACHE", "0")
    calls: list[int] = []
    monkeypatch.setitem(
        model_builder._RECIPES, "_test_counting", _counting_recipe(calls)
    )
    size = model_builder._recipe_spec.cache_info().currsize
    for _ in range(3):
        model_builder.build_from_recipe("_test_counting")
    assert len(calls) == 3
    assert model_builder._recipe_spec.cache_info().currsize == size


def test_cached_spec_unhashable_arguments_and_clear():
    """Unhashable arguments bypass the cache; clear_spec_caches drops cached specs."""
    import mujoco

    from myosuite.core.model_builder import cached_spec, clear_spec_caches

    calls: list[object] = []

    @cached_spec(min_uses=1)
    def _build(size) -> mujoco.MjSpec:
        calls.append(size)
        spec = mujoco.MjSpec()
        spec.worldbody.add_geom(size=list(size))
        return spec

    _build((0.1, 0.0, 0.0))
    _build((0.1, 0.0, 0.0))
    _build([0.2, 0.0, 0.0])
    _build([0.2, 0.0, 0.0])
    assert len(calls) == 3
    clear_spec_caches()
    _build((0.1, 0.0, 0.0))
    assert len(calls) == 4


def test_cached_spec_keeps_a_spec_from_its_second_build():
    """A first build is handed over and not kept; the second is kept and copied out."""
    import mujoco

    from myosuite.core.model_builder import cached_spec

    built: list[mujoco.MjSpec] = []

    @cached_spec(maxsize=1)
    def _build(name: str) -> mujoco.MjSpec:
        spec = mujoco.MjSpec()
        spec.worldbody.add_body(name=name)
        built.append(spec)
        return spec

    assert _build("a") is built[0]
    assert _build.cache_info().currsize == 0
    second, third = _build("a"), _build("a")
    assert len(built) == 2 and _build.cache_info().currsize == 1
    assert second is not built[1] and third is not built[1] and second is not third
    _build("b")
    _build("b")  # kept, evicts "a" (maxsize=1)
    _build("a")
    assert len(built) == 5


def test_motor_finger_recipe_uses_the_provider_gears() -> None:
    """Use the XML gears or the reduced finger muscles' maximum isometric forces."""
    import mujoco

    from myosuite.envs.assets._resolve import resolve_finger_xml

    if not _has_later_myo_sim():
        gears = mujoco.MjModel.from_xml_path(
            str(resolve_finger_xml("motorfinger_v0.xml"))
        ).actuator_gear[:, 0]
        np.testing.assert_array_equal(gears, [160, 80, 80, 160, 160])
    else:
        from myo_sim.build.finger import build_finger_spec

        muscles = build_finger_spec().compile()
        gears = muscles.actuator_gainprm[:, 2]
        assert gears.shape == (5,) and np.all(gears > 0)
    for env_id in (
        "motorFingerPoseFixed-v0",
        "motorFingerPoseRandom-v0",
        "motorFingerReachFixed-v0",
        "motorFingerReachRandom-v0",
    ):
        with make_env(env_id) as env:
            np.testing.assert_array_equal(
                env.unwrapped.model.actuator_gear[:, 0], gears
            )


_CYLINDER_XML = """
<mujoco>
  <option timestep="0.002"/>
  <worldbody>
    <body name="link">
      <joint type="hinge"/>
      <geom name="cyl" type="cylinder" size="0.05 0.1"/>
      <geom name="box" type="box" size="0.05 0.05 0.05" pos="0 0 0.2"/>
    </body>
  </worldbody>
</mujoco>
"""


def test_set_timestep_sets_option_timestep():
    """set_timestep() overrides <option timestep> (it used to crash build())."""
    from myosuite.core.model_builder import ModelBuilder

    model, spec = ModelBuilder.from_xml_string(_CYLINDER_XML).set_timestep(0.01).build()
    assert model.opt.timestep == pytest.approx(0.01)
    assert spec.option.timestep == pytest.approx(0.01)


def test_disable_cylinder_contacts_clears_only_cylinders():
    """disable_cylinder_contacts() zeroes contype/conaffinity of cylinder geoms only."""
    import mujoco

    from myosuite.core.model_builder import ModelBuilder

    def _add_cylinder_prop(spec: mujoco.MjSpec) -> mujoco.MjSpec:
        spec.worldbody.add_geom(
            name="prop", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.02, 0.02, 0]
        )
        return spec

    model, _ = (
        ModelBuilder.from_xml_string(_CYLINDER_XML)
        .apply_transform(_add_cylinder_prop)
        .disable_cylinder_contacts()
        .build()
    )
    for name, enabled in (("cyl", 0), ("prop", 0), ("box", 1)):
        geom = model.geom(name)
        assert (int(geom.contype[0]), int(geom.conaffinity[0])) == (enabled, enabled)


def test_build_twice_leaves_seed_and_attached_specs_untouched():
    """build() works on copies: a builder can be built again with the same result."""
    import mujoco

    from myosuite.core.model_builder import ModelBuilder

    seed = mujoco.MjSpec.from_string(_CYLINDER_XML)
    child = mujoco.MjSpec.from_string(
        '<mujoco><worldbody><body name="child"><geom size="0.01"/></body>'
        "</worldbody></mujoco>"
    )
    builder = (
        ModelBuilder.from_spec(seed)
        .attach_spec(child, name="child")
        .add_free_body("ball", pos=[0, 0, 1])
    )
    first, _ = builder.build()
    second, _ = builder.build()  # raised "repeated name 'ball'" before
    assert [b.name for b in seed.bodies] == ["world", "link"]
    names = [first.body(i).name for i in range(first.nbody)]
    assert names == [second.body(i).name for i in range(second.nbody)]
    assert {"link", "child", "ball"} <= set(names)


def test_try_myo_sim_compose_raises_compose_errors(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    """A failing compose is raised; only an unavailable builder falls back (logged)."""
    import sys
    import types

    from myosuite.core import model_builder

    def _broken() -> None:
        raise ValueError("bad compose")

    def _unavailable() -> None:
        raise ModuleNotFoundError("No module named 'myo_sim.build'")

    fake = types.ModuleType("myo_sim")
    fake.FRAGMENT_SPEC_BUILDERS = {"hand": _broken, "myolegs": _unavailable}
    monkeypatch.setitem(sys.modules, "myo_sim", fake)

    with pytest.raises(ValueError, match="bad compose"):
        model_builder._try_myo_sim_compose("hand")
    with caplog.at_level("WARNING", logger=model_builder.__name__):
        assert model_builder._try_myo_sim_compose("leg") is None
    assert "falling back" in caplog.text
    assert model_builder._try_myo_sim_compose("elbow") is None


@_REQUIRES_MYO_SIM
def test_materialize_recipe_xml_applies_edit_fn(tmp_path: Path) -> None:
    """materialize_recipe_xml writes the recipe as an env's edit_fn changes it."""
    import mujoco

    from myosuite.core.model_recipes import materialize_recipe_xml

    def _add_site(spec: mujoco.MjSpec) -> None:
        spec.worldbody.add_site(name="edit_fn_site")

    path = materialize_recipe_xml("hand_pose", tmp_path / "hand.xml", edit_fn=_add_site)
    mujoco.MjModel.from_xml_path(str(path)).site("edit_fn_site")  # KeyError if lost
    with pytest.raises(ValueError, match="explicit dest"):
        materialize_recipe_xml("hand_pose", edit_fn=_add_site)


@_REQUIRES_MYO_SIM
def test_materialize_recipe_xml_default_file_is_named_by_content(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Processes building the default file share one, named by its content."""
    import hashlib
    import tempfile

    import mujoco

    from myosuite.core.model_recipes import materialize_recipe_xml

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    first = materialize_recipe_xml("hand_pose")
    assert materialize_recipe_xml("hand_pose") == first

    digest = hashlib.sha256(first.read_bytes()).hexdigest()[:16]
    assert first.name == f"hand_pose_{digest}.xml"
    assert list(first.parent.iterdir()) == [first]
    assert first.parent == (tmp_path / "myosuite_recipes").resolve()
    mujoco.MjModel.from_xml_path(str(first))


# Visual-only target geoms added through the MjSpec API after an empty-prefix
# attach: MuJoCo 3 gave them the attached body's main default (contype 0),
# MuJoCo 4 gives them the parent's (1/1), so they must set 0/0 explicitly.
_TARGET_GEOM_RECIPES = (
    "hand_sar",
    "hand_pen",
    "hand_hold",
    "hand_keyturn",
    "arm_reach",
)
# hand_pen's target cylinder collides on MuJoCo 3 and 4 alike; kept as it is.
_COLLIDING_TARGETS = {("hand_pen", "target")}


@_REQUIRES_MYO_SIM
@pytest.mark.parametrize("recipe", _TARGET_GEOM_RECIPES)
def test_recipe_target_geoms_do_not_collide(recipe: str) -> None:
    """Translucent target/goal/marker geoms of a recipe have contype=conaffinity=0."""
    import myosuite.core.model_recipes  # noqa: F401
    from myosuite.core.model_builder import build_from_recipe

    model, _ = build_from_recipe(recipe)
    colliding = [
        model.geom(i).name
        for i in range(model.ngeom)
        if any(k in model.geom(i).name.lower() for k in ("target", "goal", "marker"))
        and model.geom_rgba[i][3] < 1.0
        and (recipe, model.geom(i).name) not in _COLLIDING_TARGETS
        and (model.geom_contype[i] or model.geom_conaffinity[i])
    ]
    assert not colliding, f"{recipe}: visual target geoms collide: {colliding}"


@_REQUIRES_MYO_SIM
@pytest.mark.parametrize(
    "env_id",
    [
        f"myo{v}HandReorient{s}-v0"
        for v in ("", "Fati", "Sarc", "Reaf")
        for s in ("8", "100", "ID", "OOD")
    ],
)
def test_hand_reorient_target_does_not_collide(env_id: str) -> None:
    """The HandReorient goal ellipsoid is visual only in every registered variant."""
    env = make_env(env_id)
    model = env.unwrapped.model
    for name in ("target", "t_top", "t_bot"):
        geom = model.geom(name)
        assert (int(geom.contype[0]), int(geom.conaffinity[0])) == (0, 0), name
    env.close()


def _tint_first_geom(spec: object, alpha: float = 1.0) -> None:
    spec.geoms[0].rgba = [1.0, 0.0, 0.0, alpha]


def test_a_partial_edit_fn_hits_the_recipe_cache() -> None:
    """``gymnasium.make`` deep-copies kwargs; a copied partial must still hit."""
    import copy
    import functools

    import myosuite.core.model_recipes  # noqa: F401
    from myosuite.core import model_builder

    model_builder.clear_spec_caches()
    edit = functools.partial(_tint_first_geom, alpha=0.5)
    recipe = "elbow_standard"
    for _ in range(4):
        model, _ = model_builder.build_from_recipe(recipe, edit_fn=copy.deepcopy(edit))
    info = model_builder._recipe_spec.cache_info()
    assert (info.hits, info.misses) == (2, 2)
    assert model.geom_rgba[0][3] == pytest.approx(0.5)


@_REQUIRES_MYO_SIM
def test_empty_prefix_attach_warning_is_suppressed_without_hiding_others(
    tmp_path: Path,
    attachment_fragment: str,
) -> None:
    """Intentional empty-prefix fragment builds suppress only MuJoCo's prefix warning."""
    import warnings

    import myosuite.core.model_recipes  # noqa: F401
    from myosuite.core.model_builder import (
        ModelBuilder,
        build_from_recipe,
        clear_spec_caches,
        suppress_empty_prefix_attach_warning,
    )
    from myosuite.core.model_recipes import materialize_recipe_xml

    clear_spec_caches()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ModelBuilder().attach_fragment(attachment_fragment).build()
        build_from_recipe("elbow_sarcopenia")
        materialize_recipe_xml("hand_pose", tmp_path / "hand_pose.xml")
        with suppress_empty_prefix_attach_warning():
            warnings.warn(
                "Attaching a spec with an empty prefix may prevent the model from "
                "being saved correctly.",
                UserWarning,
                stacklevel=1,
            )
            warnings.warn("Unrelated compiler warning", UserWarning, stacklevel=1)

    messages = [str(w.message) for w in caught]
    assert not any("empty prefix" in m for m in messages), messages
    assert any("Unrelated compiler warning" in m for m in messages), messages


def test_attached_fragments_accumulate_nuserdata() -> None:
    """Fragment nuserdata (such as myo_sim 0.3 compliant tendon state) survives attach."""
    import warnings

    import mujoco

    from myosuite.core.model_builder import ModelBuilder

    def fragment(body_name: str, nuserdata: int) -> mujoco.MjSpec:
        spec = mujoco.MjSpec()
        spec.nuserdata = nuserdata
        body = spec.worldbody.add_body(name=body_name)
        body.add_geom(size=[0.05, 0.0, 0.0], mass=1.0)
        return spec

    seed = fragment("base", 10)
    arm_r = fragment("arm_r", 72)
    arm_l = fragment("arm_l", 72)
    builder = (
        ModelBuilder.from_spec(seed)
        .attach_spec(arm_r, name="arm_r")
        .attach_spec(arm_l, name="arm_l")
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        single, _ = ModelBuilder().attach_spec(fragment("leg", 144), name="leg").build()
        first, _ = builder.build()
        second, _ = builder.build()

    assert single.nuserdata == 144
    assert first.nuserdata == 154
    assert second.nuserdata == 154
    assert (seed.nuserdata, arm_r.nuserdata, arm_l.nuserdata) == (10, 72, 72)
    assert not any("nuserdata" in str(w.message) for w in caught)
