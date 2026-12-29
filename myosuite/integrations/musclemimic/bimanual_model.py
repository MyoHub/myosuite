# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""CPU MuJoCo model builder for MuscleMimic-compatible bimanual tasks.

This module is importable **without** MJX or ``mujoco_playground`` so CPU tests
and parity tooling can compile the same :class:`mujoco.MjModel` as
https://github.com/amathislab/musclemimic ``MjxMyoBimanualArm``.

The MJX task wrapper lives at
:mod:`myosuite.envs.myo.backends.mjx.musclemimic_env`.
"""

from __future__ import annotations

import os
import tempfile
import warnings
import xml.etree.ElementTree as ET
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mujoco
from ml_collections import config_dict

from myosuite.core.model_builder import cached_spec
from myosuite.integrations.musclemimic.model_versions import (
    apply_models_version,
    resolve_models_version,
)
from myosuite.terms.mimic_reward import MimicTrackingConfig

BODY2SITES_FOR_MIMIC = {
    "thorax": "upper_body_mimic",
    "humerus_l": "left_shoulder_mimic",
    "ulna_l": "left_elbow_mimic",
    "lunate_l": "left_hand_mimic",
    "humerus_r": "right_shoulder_mimic",
    "ulna_r": "right_elbow_mimic",
    "lunate_r": "right_hand_mimic",
}

FINGER_JOINT_TOKENS = (
    "cmc_flexion_r",
    "cmc_abduction_r",
    "mp_flexion_r",
    "ip_flexion_r",
    "mcp2_flexion_r",
    "mcp2_abduction_r",
    "mcp3_flexion_r",
    "mcp3_abduction_r",
    "mcp4_flexion_r",
    "mcp4_abduction_r",
    "mcp5_flexion_r",
    "mcp5_abduction_r",
    "md2_flexion_r",
    "md3_flexion_r",
    "md4_flexion_r",
    "md5_flexion_r",
    "pm2_flexion_r",
    "pm3_flexion_r",
    "pm4_flexion_r",
    "pm5_flexion_r",
    "cmc_flexion_l",
    "cmc_abduction_l",
    "mp_flexion_l",
    "ip_flexion_l",
    "mcp2_flexion_l",
    "mcp2_abduction_l",
    "mcp3_flexion_l",
    "mcp3_abduction_l",
    "mcp4_flexion_l",
    "mcp4_abduction_l",
    "mcp5_flexion_l",
    "mcp5_abduction_l",
    "md2_flexion_l",
    "md3_flexion_l",
    "md4_flexion_l",
    "md5_flexion_l",
    "pm2_flexion_l",
    "pm3_flexion_l",
    "pm4_flexion_l",
    "pm5_flexion_l",
)

FINGER_MUSCLE_TOKENS = (
    "FDS2",
    "FDS3",
    "FDS4",
    "FDS5",
    "FDP2",
    "FDP3",
    "FDP4",
    "FDP5",
    "EDC2",
    "EDC3",
    "EDC4",
    "EDC5",
    "EDM",
    "EIP",
    "EPL",
    "EPB",
    "FPL",
    "APL",
    "OP",
    "RI2",
    "RI3",
    "RI4",
    "RI5",
    "LU_RB2",
    "LU_RB3",
    "LU_RB4",
    "LU_RB5",
    "UI_UB2",
    "UI_UB3",
    "UI_UB4",
    "UI_UB5",
    "FDS2_left",
    "FDS3_left",
    "FDS4_left",
    "FDS5_left",
    "FDP2_left",
    "FDP3_left",
    "FDP4_left",
    "FDP5_left",
    "EDC2_left",
    "EDC3_left",
    "EDC4_left",
    "EDC5_left",
    "EDM_left",
    "EIP_left",
    "EPL_left",
    "EPB_left",
    "FPL_left",
    "APL_left",
    "OP_left",
    "RI2_left",
    "RI3_left",
    "RI4_left",
    "RI5_left",
    "LU_RB2_left",
    "LU_RB3_left",
    "LU_RB4_left",
    "LU_RB5_left",
    "UI_UB2_left",
    "UI_UB3_left",
    "UI_UB4_left",
    "UI_UB5_left",
)


def _resolve_musclemimic_xml(
    config: config_dict.ConfigDict, entry: str, needs: str
) -> str:
    """Return ``config.model_path`` or the ``musclemimic_models`` entry MJCF *entry*.

    Args:
        config: Task configuration with optional ``model_path``.
        entry: ``musclemimic_models.get_xml_path`` key (``"bimanual"``, ``"myofullbody"``).
        needs: Start of the error message naming what requires the asset.

    Returns:
        Path string for :func:`mujoco.MjSpec.from_file`.

    Raises:
        ImportError: If the default asset is requested but
            ``musclemimic_models`` is not installed.
    """
    mp = getattr(config, "model_path", None)
    if mp is not None:
        return mp.as_posix() if hasattr(mp, "as_posix") else str(mp)
    try:
        from musclemimic_models import get_xml_path
    except ImportError as err:
        raise ImportError(
            f"{needs} "
            "https://github.com/amathislab/musclemimic (package "
            "`musclemimic_models`). Install with: pip install "
            "'musclemimic_models==1.0.6' or pip install "
            "'myosuite[musclemimic]'."
        ) from err
    return get_xml_path(entry).as_posix()


def _apply_mimic_solver_options(
    spec: mujoco.MjSpec, config: config_dict.ConfigDict
) -> None:
    """Set the MuscleMimic timestep and solver options of *config* on *spec*."""
    spec.option.timestep = float(config.sim_dt)
    spec.option.iterations = int(config.model_iterations)
    spec.option.ls_iterations = int(config.model_ls_iterations)
    spec.option.disableflags = int(config.model_disableflags)


def resolve_mimic_bimanual_xml(config: config_dict.ConfigDict) -> str:
    """Return absolute path to the MuscleMimic bimanual MJCF.

    When ``config.model_path`` is set, it is used (for tests or custom
    assets). Otherwise the same entry MJCF as
    ``amathislab/musclemimic`` is loaded via the ``musclemimic_models``
    distribution package.

    Args:
        config: Task configuration.

    Returns:
        Filesystem path suitable for :func:`mujoco.MjSpec.from_file`.

    Raises:
        ImportError: If the default upstream MJCF is requested but
            ``musclemimic_models`` is not installed.
    """
    return _resolve_musclemimic_xml(
        config, "bimanual", "MjxMimicBimanual-v0 needs the same bimanual MJCF as"
    )


def _translate_finger_token(name: str, pool: frozenset[str]) -> str:
    """Translate a musclemimic_models finger joint/muscle name to myo_sim's convention.

    myo_sim leaves the right side unmarked (``cmc_flexion``) where
    musclemimic_models suffixes it (``cmc_flexion_r``), and uses ``_l`` where
    musclemimic_models uses ``_left`` (``FDS2_l`` vs. ``FDS2_left``).

    Raises:
        KeyError: If no variant of *name* resolves in *pool*, so a naming
            drift between myo_sim releases surfaces immediately instead of
            silently leaving a finger joint/muscle un-disabled.
    """
    if name in pool:
        return name
    if name.endswith("_r") and name[:-2] in pool:
        return name[:-2]
    if name.endswith("_left") and (name[:-5] + "_l") in pool:
        return name[:-5] + "_l"
    raise KeyError(
        f"Could not translate finger token {name!r} to myo_sim's naming convention"
    )


def _finger_tokens_to_remove(
    spec: mujoco.MjSpec, disable_fingers: bool
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Resolve the joint and muscle names to remove from a native spec."""
    if not disable_fingers:
        return (), ()

    # Compiling before deletion leaves stale sizes for attached keyframes.
    joints = frozenset(joint.name for joint in spec.joints)
    actuators = frozenset(actuator.name for actuator in spec.actuators)
    return (
        tuple(_translate_finger_token(t, joints) for t in FINGER_JOINT_TOKENS),
        tuple(_translate_finger_token(t, actuators) for t in FINGER_MUSCLE_TOKENS),
    )


def apply_mimic_bimanual_spec_edits(
    spec: mujoco.MjSpec,
    config: config_dict.ConfigDict,
    body2sites: Mapping[str, str] | None = None,
    finger_joint_tokens: tuple[str, ...] | None = None,
    finger_muscle_tokens: tuple[str, ...] | None = None,
    muscle_ctrlrange: tuple[float, float] | None = None,
) -> None:
    """Apply the MuscleMimic post-load edits (finger strip, mimic sites, ctrlrange).

    Mutates *spec* in place. Shared by every :class:`MimicVariant`.

    Args:
        spec: Loaded, uncompiled ``MjSpec`` of a variant's host.
        config: Same shape as :func:`default_mimic_config`.
        body2sites: Body name -> mimic site name mapping. Defaults to
            :data:`BODY2SITES_FOR_MIMIC`; override when *spec* uses a
            different naming convention (e.g. myo_sim's native composition,
            which has no ``"thorax"`` body).
        finger_joint_tokens: Full joint names (``ip_flexion_r`` is a substring of
            ``hip_flexion_r``). Defaults to :data:`FINGER_JOINT_TOKENS`.
        finger_muscle_tokens: Full muscle names; a tendon goes if its name contains
            one. Defaults to :data:`FINGER_MUSCLE_TOKENS`.
        muscle_ctrlrange: Control range set on every muscle; ``None`` keeps it.
    """
    body2sites = BODY2SITES_FOR_MIMIC if body2sites is None else body2sites
    finger_joint_tokens = (
        FINGER_JOINT_TOKENS if finger_joint_tokens is None else finger_joint_tokens
    )
    finger_muscle_tokens = (
        FINGER_MUSCLE_TOKENS if finger_muscle_tokens is None else finger_muscle_tokens
    )

    if config.disable_fingers:
        joints_to_remove = []
        for joint in spec.joints:
            if joint.name in finger_joint_tokens:
                joints_to_remove.append(joint)
        for joint in joints_to_remove:
            spec.delete(joint)

        actuators_to_remove = []
        for actuator in spec.actuators:
            if actuator.name in finger_muscle_tokens:
                actuators_to_remove.append(actuator)
        for actuator in actuators_to_remove:
            spec.delete(actuator)

        tendons_to_remove = []
        for tendon in spec.tendons:
            if any(token in tendon.name for token in finger_muscle_tokens):
                tendons_to_remove.append(tendon)
        for tendon in tendons_to_remove:
            spec.delete(tendon)

    for body_name, site_name in body2sites.items():
        body = spec.body(body_name)
        body.add_site(
            name=site_name,
            group=4,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[0.075, 0.05, 0.025],
            rgba=[1.0, 0.0, 0.0, 0.5],
            pos=[0.0, 0.0, 0.0],
        )

    if muscle_ctrlrange is not None:
        for actuator in spec.actuators:
            if actuator.dyntype == mujoco.mjtDyn.mjDYN_MUSCLE:
                actuator.ctrlrange = muscle_ctrlrange
                actuator.ctrllimited = True


@dataclass(frozen=True, eq=False)
class MimicVariant:
    """One MuscleMimic host model, as :func:`build_mimic_spec` builds it.

    Every variant removes the same finger joints and muscles.

    Attributes:
        load_packaged: Edited ``musclemimic_models`` host for a config, and its source.
        load_native: Edited myo_sim host for a config, used without that package.
        native_model: myo_sim model that *load_native* builds.
        native_parts: What *native_model* composes, for the fallback warning.
        body2sites: Body name -> mimic site name.
        edit_native_host: Edit of the myo_sim host before the shared edits.
        muscle_ctrlrange: Control range set on every muscle; ``None`` keeps it.
        reads_model_path: *load_packaged* reads ``config.model_path``.
        config: Overrides of the :func:`default_mimic_config` values.
    """

    load_packaged: Callable[[config_dict.ConfigDict], tuple[mujoco.MjSpec, str]]
    load_native: Callable[[config_dict.ConfigDict], mujoco.MjSpec]
    native_model: str
    native_parts: str
    body2sites: Mapping[str, str]
    edit_native_host: Callable[[mujoco.MjSpec], None] | None = None
    muscle_ctrlrange: tuple[float, float] | None = None
    reads_model_path: bool = True
    config: Mapping[str, Any] = field(default_factory=dict)


NATIVE_FALLBACK_WARNING = (
    "musclemimic_models is not installed; using myo_sim's own {} "
    "with the same mimic "
    "sites/finger removal/ctrlrange edits applied instead. This is NOT "
    "bit-exact parity with the external MuscleMimic codebase's model "
    "(github.com/amathislab/musclemimic) - checkpoints trained against the "
    "real musclemimic_models MJCF are not guaranteed to transfer. Install "
    "'musclemimic_models==1.0.6' or 'myosuite[musclemimic]' for exact parity."
)


@cached_spec()
def _native_bimanual_spec(disable_fingers: bool) -> mujoco.MjSpec:
    """Native bimanual spec, built once per ``disable_fingers`` (the only config input)."""
    return build_native_mimic_spec(BIMANUAL, disable_fingers)


def build_native_mimic_bimanual_spec(config: config_dict.ConfigDict) -> mujoco.MjSpec:
    """Build a myo_sim-native Mimic-compatible bimanual-arms MjSpec.

    See :func:`build_native_mimic_spec`. The spec is built once per
    ``disable_fingers`` in a process; every call returns a private copy once it
    is kept (see :func:`~myosuite.core.model_builder.cached_spec`).

    Args:
        config: Same shape as :func:`default_mimic_config`.

    Returns:
        Edited, uncompiled MjSpec.
    """
    return _native_bimanual_spec(bool(config.disable_fingers))


def build_native_mimic_spec(
    variant: MimicVariant, disable_fingers: bool, model_name: str | None = None
) -> mujoco.MjSpec:
    """Build the myo_sim-native Mimic-compatible MjSpec of *variant*.

    Uses myo_sim's own composition (full anatomy including the bi-articular
    pectoralis/lat wrap sites that live on the real torso) instead of the
    musclemimic_models MJCF, whose arm package invents a synthetic "thorax" stub
    to provide those same wrap sites for a standalone arm.

    This is NOT bit-exact parity with the external MuscleMimic codebase's
    model (different muscle/mesh calibration) - checkpoints trained against
    the real ``musclemimic_models`` MJCF are not guaranteed to transfer.

    Args:
        variant: The host model and its edits.
        disable_fingers: Remove the finger joints, muscles and tendons.
        model_name: myo_sim model to load instead of ``variant.native_model``.

    Returns:
        Edited, uncompiled MjSpec.
    """
    import myo_sim

    spec = myo_sim.load_spec(model_name or variant.native_model)
    if variant.edit_native_host is not None:
        variant.edit_native_host(spec)

    joint_tokens, muscle_tokens = _finger_tokens_to_remove(spec, disable_fingers)
    apply_mimic_bimanual_spec_edits(
        spec,
        config_dict.create(disable_fingers=disable_fingers),
        # The stub's equivalent on myo_sim's connected torso is "torso".
        body2sites={
            ("torso" if body_name == "thorax" else body_name): site_name
            for body_name, site_name in variant.body2sites.items()
        },
        finger_joint_tokens=joint_tokens,
        finger_muscle_tokens=muscle_tokens,
        muscle_ctrlrange=variant.muscle_ctrlrange,
    )
    return spec


@cached_spec()
def _mimic_bimanual_spec(
    xml_path: str, strict_scene: bool, disable_fingers: bool
) -> mujoco.MjSpec:
    """Edited bimanual spec of *xml_path* (absolute).

    *strict_scene* mirrors ``MYOSUITE_MIMIC_STRICT_UPSTREAM_SCENE``, which
    :func:`_load_spec_with_default_scene` reads, so a changed variable gets its
    own entry.
    """
    spec = _load_spec_with_default_scene(xml_path)
    apply_mimic_bimanual_spec_edits(
        spec,
        config_dict.create(disable_fingers=disable_fingers),
        body2sites=BIMANUAL.body2sites,
        muscle_ctrlrange=BIMANUAL.muscle_ctrlrange,
    )
    return spec


def build_mimic_spec(
    variant: MimicVariant, config: config_dict.ConfigDict, *, stacklevel: int = 2
) -> tuple[mujoco.MjSpec, str]:
    """Build the edited, uncompiled ``MjSpec`` of *variant* and name its source.

    Without ``musclemimic_models`` (and without an explicit ``config.model_path``)
    it warns and uses the myo_sim host.

    Args:
        variant: The host model and its edits.
        config: Same shape as :func:`default_mimic_config`.
        stacklevel: Frame that the fallback warning names; 2 is the caller.

    Returns:
        Tuple of ``MjSpec`` after edits and its source: the one that
        ``variant.load_packaged`` returns, or ``"myo_sim:<model>"``.
    """
    mp = getattr(config, "model_path", None)
    if mp is None:
        try:
            import musclemimic_models  # noqa: F401
        except ImportError:
            message = NATIVE_FALLBACK_WARNING.format(variant.native_parts)
            warnings.warn(message, UserWarning, stacklevel=stacklevel)
            return variant.load_native(config), f"myo_sim:{variant.native_model}"

    spec, source = variant.load_packaged(config)
    if mp is None or not variant.reads_model_path:
        apply_models_version(spec, resolve_models_version(config))
    return spec, source


def build_mimic_bimanual_spec(
    config: config_dict.ConfigDict,
) -> tuple[mujoco.MjSpec, str]:
    """Build edited :class:`mujoco.MjSpec` for Mimic bimanual (pre-compile).

    Uses the same MJCF as ``musclemimic_models`` when it's installed (or an
    explicit ``config.model_path``); falls back to a myo_sim-native spec
    (see :func:`build_native_mimic_bimanual_spec`) when it isn't.

    Used by mjlab ``EntityCfg(spec_fn=...)`` and by
    :func:`compile_mimic_bimanual_mjmodel`.

    Args:
        config: Same shape as :func:`default_mimic_config`.

    Returns:
        Tuple of ``MjSpec`` after edits and resolved source XML path string,
        or ``"myo_sim:myoarms"`` when using the native fallback.
    """
    return build_mimic_spec(BIMANUAL, config, stacklevel=3)


def _load_bimanual(config: config_dict.ConfigDict) -> tuple[mujoco.MjSpec, str]:
    xml_path = resolve_mimic_bimanual_xml(config)
    spec = _mimic_bimanual_spec(
        Path(xml_path).absolute().as_posix(),
        os.environ.get("MYOSUITE_MIMIC_STRICT_UPSTREAM_SCENE", "0") == "1",
        bool(config.disable_fingers),
    )
    return spec, xml_path


BIMANUAL = MimicVariant(
    load_packaged=_load_bimanual,
    load_native=build_native_mimic_bimanual_spec,
    native_model="myoarms",
    native_parts="myoarms composition (passive torso scaffold + both arms)",
    body2sites=BODY2SITES_FOR_MIMIC,
)


def compile_mimic_bimanual_mjmodel(
    config: config_dict.ConfigDict,
) -> tuple[mujoco.MjModel, mujoco.MjSpec, str]:
    """Build the CPU :class:`mujoco.MjModel` for MuscleMimic bimanual parity.

    Applies the same ``MjSpec`` edits as
    :class:`~myosuite.envs.myo.backends.mjx.musclemimic_env.MjxMuscleMimicIOEnv`
    (finger pruning, mimic sites, solver options). Does not require MJX or
    mujoco_playground; safe for unit tests and parity checks.

    Args:
        config: Same shape as :func:`default_mimic_config`.

    Returns:
        Tuple of compiled model, the post-edit spec, and resolved XML path.
    """
    spec, xml_path = build_mimic_bimanual_spec(config)
    _apply_mimic_solver_options(spec, config)
    mj_model = spec.compile()
    return mj_model, spec, xml_path


def _default_myosuite_scene_xml() -> Path:
    """Resolve the canonical MyoSuite scene include path (pip or submodule)."""
    from myosuite.utils.asset_path_resolver import get_sim_asset_root

    return get_sim_asset_root("myo_sim") / "scene" / "myosuite_scene.xml"


def _prepare_scene_xml_for_include(scene_xml: Path) -> Path:
    """Materialize a scene XML with normalized local mesh/texture paths.

    The bundled MyoSuite scene XML can contain paths like
    ``../myo_sim/scene/myosuite_logo.msh``. When the scene itself already lives
    under ``.../myo_sim/scene/``, these expand to a non-existent duplicated
    segment (``.../myo_sim/myo_sim/scene``). Normalize to local filenames.
    """
    root = ET.fromstring(scene_xml.read_text(encoding="utf-8"))

    # Determine effective mesh/texture base dirs from the scene compiler element
    # (MuJoCo resolves asset file= paths relative to meshdir/texturedir, which
    # may be set to ".." or another relative path within the scene XML).
    scene_dir = scene_xml.parent
    mesh_base = scene_dir
    tex_base = scene_dir
    for compiler_elem in root.iter("compiler"):
        for attr, store in (("meshdir", "mesh_base"), ("texturedir", "tex_base")):
            v = compiler_elem.get(attr)
            if v:
                p = Path(v)
                resolved = p if p.is_absolute() else (scene_dir / p).resolve()
                if attr == "meshdir":
                    mesh_base = resolved
                else:
                    tex_base = resolved

    # Absolutize all relative file= paths so the temp copy (written to the
    # same directory) resolves them regardless of sub-directory prefixes.
    for elem in root.findall(".//*[@file]"):
        file_attr = elem.get("file")
        if not file_attr or Path(file_attr).is_absolute():
            continue
        base = (
            mesh_base
            if elem.tag in ("mesh",)
            else tex_base
            if elem.tag in ("texture",)
            else scene_dir
        )
        candidate = (base / file_attr).resolve()
        if candidate.exists():
            elem.set("file", str(candidate))

    # Keep only the floor geom from the default scene worldbody.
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

    with tempfile.NamedTemporaryFile(
        "w",
        dir=scene_xml.parent,
        suffix=".xml",
        delete=False,
        encoding="utf-8",
    ) as tmp:
        tmp.write(ET.tostring(root, encoding="unicode"))
        return Path(tmp.name)


def _load_spec_with_default_scene(xml_path: str) -> mujoco.MjSpec:
    """Load XML while replacing custom scene include with MyoSuite default."""
    if os.environ.get("MYOSUITE_MIMIC_STRICT_UPSTREAM_SCENE", "0") == "1":
        # Match upstream MuscleMimic scene includes exactly.
        return mujoco.MjSpec.from_file(Path(xml_path).as_posix())
    src = Path(xml_path)
    scene_xml = _prepare_scene_xml_for_include(_default_myosuite_scene_xml())
    replaced = False
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            dir=src.parent,
            suffix=".xml",
            delete=False,
        ) as tmp:
            temp_path = Path(tmp.name)
            for line in src.read_text().splitlines():
                lowered = line.lower()
                if "<include" in lowered and "scene" in lowered:
                    if not replaced:
                        include_line = f'<include file="{scene_xml.as_posix()}"/>\n'
                        tmp.write(include_line)
                        replaced = True
                    continue
                tmp.write(f"{line}\n")
        target = temp_path if replaced else src
        return mujoco.MjSpec.from_file(target.as_posix())
    finally:
        if replaced and temp_path is not None and temp_path.exists():
            temp_path.unlink()
        if scene_xml.name != _default_myosuite_scene_xml().name and scene_xml.exists():
            scene_xml.unlink()


def default_mimic_config(
    variant: MimicVariant | None = None,
) -> config_dict.ConfigDict:
    """Config aligned with the musclemimic defaults of *variant*.

    Args:
        variant: ``None`` selects the bimanual arms (``MjxMyoBimanualArm``).
    """
    variant = variant or BIMANUAL
    tracking = MimicTrackingConfig()

    config = config_dict.create(
        ctrl_dt=0.01,
        sim_dt=0.002,
        num_envs=1,
        mjx_impl=None,
        norm_actions=False,
        max_episode_steps=1000,
        model_iterations=4,
        model_ls_iterations=8,
        model_disableflags=int(mujoco.mjtDisableBit.mjDSBL_EULERDAMP),
        # None: load upstream MuscleMimic MJCF via musclemimic_models (see
        # :func:`resolve_mimic_bimanual_xml`).
        model_path=None,
        # musclemimic_models release to build (None: see resolve_models_version).
        model_version=None,
        disable_fingers=True,
        enable_joint_pos_observations=True,
        enable_joint_vel_observations=True,
        enable_muscle_length_observations=False,
        enable_muscle_velocity_observations=False,
        enable_muscle_force_observations=False,
        enable_muscle_excitation_observations=False,
        enable_muscle_activation_observations=False,
        mimic_site_names=tuple(variant.body2sites.values()),
        target_site_range=config_dict.create(
            low=(-0.30, -0.85, 0.95),
            high=(0.30, -0.25, 1.45),
        ),
        tracking_reward_scale=tracking.reward_scale,
        tracking_success_threshold=tracking.success_threshold,
    )
    config.update(variant.config)
    return config


# Backward-compatible aliases.
resolve_musclemimic_bimanual_xml = resolve_mimic_bimanual_xml
compile_musclemimic_bimanual_mjmodel = compile_mimic_bimanual_mjmodel
default_musclemimic_config = default_mimic_config


__all__ = [
    "BODY2SITES_FOR_MIMIC",
    "FINGER_JOINT_TOKENS",
    "FINGER_MUSCLE_TOKENS",
    "apply_mimic_bimanual_spec_edits",
    "build_mimic_bimanual_spec",
    "resolve_mimic_bimanual_xml",
    "compile_mimic_bimanual_mjmodel",
    "default_mimic_config",
    "resolve_musclemimic_bimanual_xml",
    "compile_musclemimic_bimanual_mjmodel",
    "default_musclemimic_config",
]
