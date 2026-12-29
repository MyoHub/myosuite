# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""CPU MuJoCo model builder for MuscleMimic-compatible MyoFullBody.

Mirrors ``MuscleMimic`` ``MyoFullBody._apply_spec_changes`` (finger removal,
mimic sites, muscle ``ctrlrange``) for the ``musclemimic_models`` full-body
MJCF — importable without MJX or ``mujoco_playground``.

Does **not** apply ``_modify_spec_for_mjx`` (MJX contact stripping / warp
budgets); that path is only used when building the JAX/Warp training env.

Finger joint/muscle name lists are shared with
:mod:`myosuite.integrations.musclemimic.bimanual_model` (same names as upstream
``MyoFullBody``).
"""

from __future__ import annotations

import tempfile
import xml.etree.ElementTree as ET
from collections.abc import Callable
from pathlib import Path

import mujoco
from ml_collections import config_dict

from myosuite.core.model_builder import cached_spec
from myosuite.integrations.musclemimic.bimanual_model import (
    MimicVariant,
    _resolve_musclemimic_xml,
    apply_mimic_bimanual_spec_edits,
    build_mimic_spec,
    build_native_mimic_spec,
    default_mimic_config,
)

NATIVE_FULLBODY_MODEL = "myofullbody"
"""The myo_sim model the native full body is built from (``model_name`` overrides it)."""

# Body → mimic site names (``MyoFullBody.body2sites_for_mimic``).
FULLBODY_BODY2SITES_FOR_MIMIC = {
    "pelvis": "pelvis_mimic",
    "lumbar1": "upper_body_mimic",
    "head": "head_mimic",
    "humerus_l": "left_shoulder_mimic",
    "ulna_l": "left_elbow_mimic",
    "lunate_l": "left_hand_mimic",
    "humerus_r": "right_shoulder_mimic",
    "ulna_r": "right_elbow_mimic",
    "lunate_r": "right_hand_mimic",
    "femur_l": "left_hip_mimic",
    "tibia_l": "left_knee_mimic",
    "talus_l": "left_ankle_mimic",
    "toes_l": "left_toes_mimic",
    "femur_r": "right_hip_mimic",
    "tibia_r": "right_knee_mimic",
    "talus_r": "right_ankle_mimic",
    "toes_r": "right_toes_mimic",
}

# Arena (contacts, constraint rows, solver scratch) of each CPU ``MjData``. The
# musclemimic_models MJCF declares legacy ``<size nconmax="2000" njmax="5000">``,
# from which MuJoCo reserves 1.3 GB per MjData (committed up front on Windows).
# Measured high-water mark with MuJoCo 3.11: 0.48 MiB over seeded rollouts and
# clip resets, 1.46 MiB with every contact candidate and joint limit active at
# once (analytic bound 296 contacts / 1176 rows, about 1.6 MiB).
MIMIC_FULLBODY_ARENA_BYTES = 16 * 2**20


def resolve_mimic_fullbody_xml(config: config_dict.ConfigDict) -> str:
    """Return absolute path to the MuscleMimic MyoFullBody MJCF.

    When ``config.model_path`` is set, it is used. Otherwise the packaged
    ``musclemimic_models`` ``myofullbody`` entry XML is used (same as
    ``MuscleMimic`` ``MjxMyoFullBody`` / ``MyoFullBody``).

    Args:
        config: Task configuration with optional ``model_path``.

    Returns:
        Path string for :func:`mujoco.MjSpec.from_file`.

    Raises:
        ImportError: If the default asset is requested but
            ``musclemimic_models`` is not installed.
    """
    return _resolve_musclemimic_xml(
        config, "myofullbody", "MyoFullBody parity requires the same MJCF as"
    )


def _prepare_scene_xml_keep_only_floor(scene_xml: Path) -> Path:
    """Materialize a scene XML with worldbody reduced to only floor geom.

    Args:
        scene_xml: Source scene XML path.

    Returns:
        Temporary XML path in the same directory as ``scene_xml``.
    """
    root = ET.fromstring(scene_xml.read_text(encoding="utf-8"))

    # Match MyoSuite floor appearance while keeping upstream floor physics.
    try:
        from myosuite.utils.asset_path_resolver import get_sim_asset_root

        myosuite_floor_texture = get_sim_asset_root("myo_sim") / "scene" / "floor0.png"
    except FileNotFoundError:
        myosuite_floor_texture = Path()
    use_myosuite_floor_texture = myosuite_floor_texture.is_file()

    # Remove MuscleMimic sky branding/colors and force a neutral skybox.
    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    for elem in list(asset):
        if elem.tag == "texture" and (elem.get("type") or "") == "skybox":
            asset.remove(elem)
            continue
        if (
            use_myosuite_floor_texture
            and elem.tag == "texture"
            and (elem.get("name") or "") == "texfloor"
        ):
            asset.remove(elem)
            continue
        if (
            use_myosuite_floor_texture
            and elem.tag == "material"
            and (elem.get("name") or "") == "matfloor"
        ):
            asset.remove(elem)
            continue
    ET.SubElement(
        asset,
        "texture",
        {
            "name": "sky",
            "type": "skybox",
            "builtin": "gradient",
            "rgb1": "0 0 0",
            "rgb2": "0 0 0",
            "width": "100",
            "height": "100",
        },
    )
    if use_myosuite_floor_texture:
        ET.SubElement(
            asset,
            "texture",
            {
                "name": "texfloor",
                "type": "2d",
                "height": "1",
                "width": "1",
                "file": myosuite_floor_texture.as_posix(),
            },
        )
        ET.SubElement(
            asset,
            "material",
            {
                "name": "matfloor",
                "reflectance": "0.01",
                "texture": "texfloor",
                "texrepeat": "1 1",
                "texuniform": "true",
            },
        )

    visual = root.find("visual")
    if visual is None:
        visual = ET.SubElement(root, "visual")
    rgba = visual.find("rgba")
    if rgba is None:
        rgba = ET.SubElement(visual, "rgba")
    rgba.set("haze", "0 0 0 0")

    worldbody = root.find("worldbody")
    if worldbody is not None:
        for child in list(worldbody):
            if child.tag != "geom":
                worldbody.remove(child)
                continue
            geom_name = (child.get("name") or "").lower()
            geom_type = (child.get("type") or "").lower()
            is_floor = geom_name == "floor" or geom_type == "plane"
            if not is_floor:
                worldbody.remove(child)
                continue
            if use_myosuite_floor_texture:
                child.set("material", "matfloor")

    scene_payload = ET.tostring(root, encoding="unicode")
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            dir=scene_xml.parent,
            suffix=".xml",
            delete=False,
            encoding="utf-8",
        ) as tmp:
            tmp.write(scene_payload)
            return Path(tmp.name)
    except OSError:
        from myosuite.utils.asset_path_resolver import _anchor_to_model_dir

        _anchor_to_model_dir(root, scene_xml.parent)
        with tempfile.NamedTemporaryFile(
            "w",
            suffix=".xml",
            delete=False,
            encoding="utf-8",
        ) as tmp:
            tmp.write(ET.tostring(root, encoding="unicode"))
            return Path(tmp.name)


def _load_spec_with_floor_only_upstream_scene(xml_path: str) -> mujoco.MjSpec:
    """Load XML replacing upstream scene include with floor-only variant.

    Args:
        xml_path: Source model XML path.

    Returns:
        MuJoCo spec with the scene include rewritten to floor-only variant.
    """
    src = Path(xml_path)
    scene_temp_path: Path | None = None
    temp_model_path: Path | None = None
    try:
        model_root = ET.fromstring(src.read_text(encoding="utf-8"))
        include_rewritten = False
        for include_elem in model_root.findall("include"):
            include_file = include_elem.get("file")
            if include_file is None or "scene" not in include_file.lower():
                continue
            include_path = (src.parent / include_file).resolve()
            scene_temp_path = _prepare_scene_xml_keep_only_floor(include_path)
            include_elem.set("file", scene_temp_path.as_posix())
            include_rewritten = True
            break

        if not include_rewritten:
            return mujoco.MjSpec.from_file(src.as_posix())

        try:
            with tempfile.NamedTemporaryFile(
                "w",
                dir=src.parent,
                suffix=".xml",
                delete=False,
                encoding="utf-8",
            ) as tmp:
                temp_model_path = Path(tmp.name)
                tmp.write(ET.tostring(model_root, encoding="unicode"))
        except OSError:
            from myosuite.utils.asset_path_resolver import _anchor_to_model_dir

            _anchor_to_model_dir(model_root, src.parent)
            with tempfile.NamedTemporaryFile(
                "w",
                suffix=".xml",
                delete=False,
                encoding="utf-8",
            ) as tmp:
                temp_model_path = Path(tmp.name)
                tmp.write(ET.tostring(model_root, encoding="unicode"))
        return mujoco.MjSpec.from_file(temp_model_path.as_posix())
    finally:
        if temp_model_path is not None and temp_model_path.exists():
            temp_model_path.unlink()
        if scene_temp_path is not None and scene_temp_path.exists():
            scene_temp_path.unlink()


# Kept from the first load: the edited full body is small (~6 MiB) and an mjlab
# env construction loads it several times.
@cached_spec(min_uses=1)
def _mimic_fullbody_spec(xml_path: str, disable_fingers: bool) -> mujoco.MjSpec:
    """Edited full-body spec of *xml_path* (absolute), loaded once per process."""
    # Keep only ground from the upstream MuscleMimic scene, preserving floor
    # physics/height from that source scene.
    spec = _load_spec_with_floor_only_upstream_scene(xml_path)
    apply_mimic_bimanual_spec_edits(
        spec,
        config_dict.create(disable_fingers=disable_fingers),
        body2sites=FULLBODY.body2sites,
        muscle_ctrlrange=FULLBODY.muscle_ctrlrange,
    )
    return spec


def build_mimic_fullbody_spec(
    config: config_dict.ConfigDict,
) -> tuple[mujoco.MjSpec, str]:
    """Build edited :class:`mujoco.MjSpec` for Mimic full-body (pre-compile).

    Uses the same MJCF as ``musclemimic_models`` when it's installed (or an
    explicit ``config.model_path``); falls back to a myo_sim-native full-body
    spec with the same edits applied (mimic sites, finger removal, muscle
    ctrlrange) when it isn't. The native fallback is NOT bit-exact parity
    with the external MuscleMimic codebase's model — see
    :func:`build_native_mimic_fullbody_spec` — but is usable without the
    optional dependency. The MJCF is loaded and edited once per path and
    ``disable_fingers`` in a process; every call returns a private copy.

    Args:
        config: At least ``disable_fingers`` and ``sim_dt`` (see
            :func:`default_mimic_fullbody_config`).

    Returns:
        Tuple of ``MjSpec`` after edits and resolved source XML path string
        (or ``"myo_sim:myofullbody"`` when using the native fallback).
    """
    return build_mimic_spec(FULLBODY, config, stacklevel=3)


def _load_fullbody(config: config_dict.ConfigDict) -> tuple[mujoco.MjSpec, str]:
    xml_path = resolve_mimic_fullbody_xml(config)
    spec = _mimic_fullbody_spec(
        Path(xml_path).absolute().as_posix(), bool(config.disable_fingers)
    )
    return spec, xml_path


@cached_spec(min_uses=1)
def _native_fullbody_spec(
    disable_fingers: bool, model_name: str = NATIVE_FULLBODY_MODEL
) -> mujoco.MjSpec:
    """Native full-body spec, built once per ``disable_fingers`` and myo_sim model."""
    return build_native_mimic_spec(FULLBODY, disable_fingers, model_name)


def build_native_mimic_fullbody_spec(config: config_dict.ConfigDict) -> mujoco.MjSpec:
    """Build a myo_sim-native Mimic-compatible full-body MjSpec.

    See :func:`build_native_mimic_spec`. The spec is built once per
    ``disable_fingers`` and model in a process; every call returns a private copy
    once it is kept (see :func:`~myosuite.core.model_builder.cached_spec`).

    Args:
        config: At least ``disable_fingers`` (see
            :func:`default_mimic_fullbody_config`); optionally ``model_name``, the
            myo_sim model to load (default :data:`NATIVE_FULLBODY_MODEL`).

    Returns:
        Edited, uncompiled MjSpec.
    """
    return _native_fullbody_spec(
        bool(config.disable_fingers),
        str(config.get("model_name", NATIVE_FULLBODY_MODEL)),
    )


FULLBODY = MimicVariant(
    load_packaged=_load_fullbody,
    load_native=build_native_mimic_fullbody_spec,
    native_model=NATIVE_FULLBODY_MODEL,
    native_parts="myofullbody composition",
    body2sites=FULLBODY_BODY2SITES_FOR_MIMIC,
    muscle_ctrlrange=(-1.0, 1.0),
    config={
        "arena_memory": MIMIC_FULLBODY_ARENA_BYTES,
        "nconmax": 4096,
        "target_site_range": {"low": (-0.50, -0.50, 0.20), "high": (0.50, 0.50, 1.90)},
    },
)


def compile_mimic_fullbody_mjmodel(
    config: config_dict.ConfigDict,
) -> tuple[mujoco.MjModel, mujoco.MjSpec, str]:
    """Compile a CPU :class:`mujoco.MjModel` matching ``MyoFullBody`` (no MJX).

    The returned spec carries an explicit arena size (``config.arena_memory``,
    default :data:`MIMIC_FULLBODY_ARENA_BYTES`; ``None`` keeps the MJCF's
    legacy sizing). ``nconmax``/``njmax`` stay on the model: the MJX Warp path
    reads ``njmax``, and mjlab sizes its Warp buffers from ``SimulationCfg``.

    Args:
        config: At least ``disable_fingers`` and ``sim_dt`` (see
            :func:`default_mimic_fullbody_config`).

    Returns:
        Compiled model, ``MjSpec`` after edits, and resolved XML path.
    """
    spec, xml_path = build_mimic_fullbody_spec(config)
    arena = getattr(config, "arena_memory", MIMIC_FULLBODY_ARENA_BYTES)
    if arena is not None:
        spec.memory = int(arena)

    # Match MuscleMimic ``MyoFullBody`` (CPU): LocoEnv only applies
    # ``timestep`` via ``model_option_conf``, not solver iterations /
    # disableflags (those are MJX tuning). Set on the spec, so it compiles alike.
    spec.option.timestep = float(config.sim_dt)
    mj_model = spec.compile()
    return mj_model, spec, xml_path


def default_mimic_fullbody_config() -> config_dict.ConfigDict:
    """Defaults aligned with MuscleMimic ``MyoFullBody`` (CPU compile path).

    :func:`compile_mimic_fullbody_mjmodel` only applies ``sim_dt`` as the
    MuJoCo timestep on the host model (Loco-style CPU). Solver iterations and
    ``disableflags`` are applied when building the MJX env
    (
    :class:`~myosuite.envs.myo.backends.mjx.musclemimic_fullbody_env.MjxMuscleMimicFullbodyEnv`
    ). Extra keys (observation toggles, ``target_site_range``, ``nconmax``)
    are for that MJX task wrapper. ``arena_memory`` is the per-``MjData``
    arena in bytes (see :data:`MIMIC_FULLBODY_ARENA_BYTES`). ``model_version``
    selects the ``musclemimic_models`` release the model is built as (``None``:
    see :func:`~myosuite.integrations.musclemimic.model_versions.resolve_models_version`).
    """
    return default_mimic_config(FULLBODY)


# Backward-compatible aliases.
resolve_musclemimic_fullbody_xml = resolve_mimic_fullbody_xml
compile_musclemimic_fullbody_mjmodel = compile_mimic_fullbody_mjmodel
default_musclemimic_fullbody_config = default_mimic_fullbody_config


__all__ = [
    "FULLBODY_BODY2SITES_FOR_MIMIC",
    "MIMIC_FULLBODY_ARENA_BYTES",
    "build_mimic_fullbody_spec",
    "build_terrain_fullbody_spec",
    "resolve_mimic_fullbody_xml",
    "compile_mimic_fullbody_mjmodel",
    "default_mimic_fullbody_config",
    "resolve_musclemimic_fullbody_xml",
    "compile_musclemimic_fullbody_mjmodel",
    "default_musclemimic_fullbody_config",
]


TERRA_MODELS_VERSION = "1.0.5"
# Terrain geoms (and the floor) are in this group: the heightmap rays see only it.
TERRAIN_GROUP = 2
_BICLONG_SIDESITE_Y = 0.020
_GASLAT_WRAP_RADIUS = 0.052


def apply_terrain_model_fixes(spec: mujoco.MjSpec) -> mujoco.MjSpec:
    """TERRA's wrap corrections (``apply_myofullbody_model_fixes``), in place."""
    for name in (
        "BIClong_ellipsoid_BIClong_2_sidesite",
        "BIClong_ellipsoid_BIClong_2_sidesite_left",
    ):
        site = spec.site(name)
        if site is not None:
            site.pos[1] = _BICLONG_SIDESITE_Y
    for name in ("GasLat_at_shank_r_wrap", "GasLat_at_shank_l_wrap"):
        geom = spec.geom(name)
        if geom is not None:
            geom.size[0] = _GASLAT_WRAP_RADIUS
    return spec


def build_terrain_fullbody_spec(
    scene_fn: Callable[[mujoco.MjSpec], object] | None = None,
    *,
    disabled_contact_pairs: tuple[tuple[str, str], ...] = (
        ("humerus_l_coll", "thorax_coll1"),
    ),
) -> mujoco.MjSpec:
    """Edited TERRA actor spec, plus an optional scene edit (terrain in :data:`TERRAIN_GROUP`).

    Raises:
        ImportError: Without ``musclemimic_models`` (the native fallback model is
            not the actor TERRA was trained on).
    """
    try:
        import musclemimic_models  # noqa: F401, PLC0415
    except ImportError as err:
        raise ImportError(
            "TERRA needs the musclemimic_models MyoFullBody: pip install 'myosuite[musclemimic]'"
        ) from err
    cfg = default_mimic_fullbody_config()
    cfg.model_version = TERRA_MODELS_VERSION
    spec, _ = build_mimic_fullbody_spec(cfg)
    apply_terrain_model_fixes(spec)
    disabled = {frozenset(pair) for pair in disabled_contact_pairs}
    for pair in list(spec.pairs):
        if frozenset((pair.geomname1, pair.geomname2)) in disabled:
            spec.delete(pair)
    spec.option.timestep = float(cfg.sim_dt)
    spec.option.iterations = 4
    spec.option.ls_iterations = 8
    spec.option.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_EULERDAMP)
    if scene_fn is not None:
        scene_fn(spec)
    return spec
