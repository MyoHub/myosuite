# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.

"""
Composable MJCF model builder using MuJoCo 3's MjSpec API.

.. warning::
    **Experimental API — subject to change.**
    ModelBuilder is under active development and does **not** yet replicate all
    features of the official MyoChallenge environment XML files.  For production
    training or evaluation against a challenge benchmark, load the environment
    directly via its registered Gymnasium ID (e.g. ``make_env("myoChallengeBaodingP2-v1")``)
    or instantiate the environment class directly.

ModelBuilder is a lazy recipe — it records fragment attachments, prop bodies,
and MjSpec transforms without compiling until :meth:`build` is called.

Current limitations
-------------------
The following scene features are **not** supported natively and require an
:meth:`apply_transform` escape hatch (or direct XML loading):

* Tendons and spatial constraints (e.g. Baoding tracking tendons)
* Sites (tracking markers, sensor attachment points)
* Mocap bodies (static goal bins, opponent dummy, goal posts)
* Non-freejoint object kinematics (slide/hinge joints on manipulated objects)
* Multi-geom composite bodies (e.g. 12-capsule + 3-box die)
* Cube-map / grid-layout textures (e.g. soccer ball, die faces)
* Aerodynamic fluid coefficients (``fluidcoef`` on ping-pong ball)
* Mirrored body assembly (left arm in TableTennis)
* Heightfield terrain (RunTrack, ChaseTag)
* Contact filtering / exclusion pairs
* Keyframes (initial pose snapshots)
* Sensors (force, touch, accelerometer, …)

Alternatives
------------
* **Direct XML loading** — the recommended approach for full challenge parity::

      import mujoco
      model = mujoco.MjModel.from_xml_path("path/to/scene.xml")

* **Gymnasium entry points** — load a fully-configured challenge env::

      from myosuite import make_env
      env = make_env("myoChallengeBaodingP2-v1")

* **apply_transform escape hatch** — extend ModelBuilder scenes with any
  MjSpec feature not covered above::

      def add_tendons(spec: mujoco.MjSpec) -> mujoco.MjSpec:
          # ... direct spec manipulation ...
          return spec

      model, spec = ModelBuilder().attach_fragment("hand").apply_transform(add_tendons).build()
"""

from __future__ import annotations

import contextlib
import functools
import logging
import os
import warnings
from collections import OrderedDict
from collections.abc import Callable, Hashable, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple, TypeAlias

import numpy as np
import mujoco

from myosuite.core.model_sources import (
    DEFAULT_MODEL_SOURCE,
    active_model_source,
    load_body_spec,
    use_model_source,
)

logger = logging.getLogger(__name__)

_EMPTY_PREFIX_ATTACH_WARNING = (
    r"^Attaching a spec with an empty prefix may prevent the model from being "
    r"saved correctly\.$"
)


@contextlib.contextmanager
def suppress_empty_prefix_attach_warning() -> Iterator[None]:
    """Suppress MuJoCo's expected empty-prefix ``MjSpec.attach`` warning."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=_EMPTY_PREFIX_ATTACH_WARNING,
            category=UserWarning,
        )
        yield


# Registry of named model recipes (populated by @model_recipe decorator)
_RECIPES: dict[str, Callable] = {}
_SPEC_RECIPES: dict[str, Callable[[], mujoco.MjSpec]] = {}

_IDENTITY_QUAT: np.ndarray = np.array([1.0, 0.0, 0.0, 0.0])
_ZERO_POS: np.ndarray = np.zeros(3)

# Sequence-like inputs accepted by ModelBuilder placement helpers (tuple defaults).
_FloatVec3: TypeAlias = list[float] | tuple[float, float, float] | np.ndarray
_FloatVec4: TypeAlias = list[float] | tuple[float, float, float, float] | np.ndarray


@dataclass
class _FragmentSpec:
    """Internal record of a fragment attachment."""

    name: str
    parent: str = "worldbody"
    pos: np.ndarray = field(default_factory=lambda: np.zeros(3))
    quat: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0]))
    spec: mujoco.MjSpec | None = field(default=None, compare=False)


@dataclass
class _FreeBodySpec:
    """Internal record of a free (floating) object body."""

    name: str
    geom_type: int  # mujoco.mjtGeom value
    geom_size: np.ndarray
    rgba: np.ndarray
    pos: np.ndarray
    quat: np.ndarray
    mass: float | None  # None → MuJoCo default (inferred from density)
    condim: int  # contact dimensionality (1, 3, 4, or 6)


@dataclass
class _MeshBodySpec:
    """Internal record of a free-floating body with a mesh geom and optional texture."""

    name: str
    mesh_file: Path
    pos: np.ndarray
    quat: np.ndarray
    scale: np.ndarray
    texture_file: Path | None
    rgba: np.ndarray
    material_shininess: float
    material_specular: float


def model_recipe(name: str) -> Callable:
    """Decorator to register a named model recipe.

    Args:
        name: Recipe identifier used in TaskConfig.model.

    Example:
        >>> @model_recipe("elbow_standard")
        ... def _elbow(b):
        ...     return b.attach_fragment("elbow")
    """

    def decorator(fn: Callable) -> Callable:
        _RECIPES[name] = fn
        return fn

    return decorator


def register_spec_recipe(name: str, spec_fn: Callable[[], mujoco.MjSpec]) -> None:
    """Let recipe *name* build its ``MjSpec`` with *spec_fn* instead of a ``ModelBuilder``.

    For models compiled outside the builder (MuscleMimic full body); the name must be
    registered with :func:`model_recipe` too, so it is listed. Replacing *spec_fn*
    takes effect on the next build, including when the old spec was cached.
    """
    _SPEC_RECIPES[name] = spec_fn


def get_recipe(name: str) -> Callable:
    """Return a registered recipe function by name.

    Args:
        name: Recipe name registered via @model_recipe, or ``"<source>:<recipe>"``.

    Raises:
        KeyError: If the recipe name is not registered.
    """
    name = name.rpartition(":")[2]
    if name not in _RECIPES:
        raise KeyError(f"Unknown model recipe: {name!r}. Available: {list(_RECIPES)}")
    return _RECIPES[name]


def _resolve_fragment_path(name: str) -> Path:
    """Resolve a fragment name to an absolute XML path.

    Supports three naming conventions:

    1. **Plain name** (e.g. ``"elbow"``) — resolved via the legacy
       ``_FALLBACK_PATHS`` map or ``myo_sim.FragmentRegistry``.
    2. **Scoped name** (e.g. ``"kinematics/elbow"``, ``"parts/elbow"``) —
       used by :meth:`ModelBuilder.attach_kinematics` and
       :meth:`ModelBuilder.attach_part` to target the myo_sim Issue #75
       directory layout (``kinematics/<name>/body.xml``,
       ``parts/<name>/muscles.xml``).  Falls back to the plain fragment
       name when the new structure is not yet present in the submodule.
    3. **FragmentRegistry** (new myo_sim API) — tried first for all names.

    Args:
        name: Fragment name, optionally prefixed with ``"kinematics/"`` or
              ``"parts/"`` (Issue #75 scoped convention).

    Returns:
        Absolute path to the fragment XML file.

    Raises:
        FileNotFoundError: If the fragment cannot be resolved.
    """
    registry_names = (name, "myohand_r") if name == "hand" else (name,)

    # Try new myo_sim package with FragmentRegistry
    try:
        import myo_sim  # type: ignore[import-untyped]

        if hasattr(myo_sim, "FragmentRegistry"):
            for registry_name in registry_names:
                try:
                    info = myo_sim.FragmentRegistry.get(registry_name)
                    return Path(info.path)
                except KeyError:
                    # myo_sim is installed but this fragment is not registered
                    # there; try aliases before falling through to the
                    # bundled/legacy sim-asset fallback.
                    pass
    except ImportError:
        pass

    # Issue #75 scoped convention: "kinematics/<name>" or "parts/<name>".
    if "/" in name:
        name = name.split("/", 1)[1]

    # Pip-package fallback: resolve plain fragment name via the legacy path map.
    _FALLBACK_PATHS: dict[str, str] = {
        "elbow": "elbow/myoelbow_2dof6muscles.xml",
        "hand": "hand/myohand_r.xml",
        "finger": "finger/myofinger_v0.xml",
        "shoulder": "arm/myoarm.xml",
        "arm": "arm/myoarm.xml",
        "arm_left": "arm/myoarmL_body.xml",
        "arms": "arm/myoarms.xml",
        "leg": "leg/myolegs.xml",
        "osl": "osl/myolegs_osl.xml",
        "body": "body/myobody.xml",
        "torso": "torso/myotorso.xml",
    }
    if name in _FALLBACK_PATHS:
        from myosuite.utils.asset_path_resolver import get_sim_asset_root

        try:
            candidate = get_sim_asset_root("myo_sim") / _FALLBACK_PATHS[name]
            if candidate.exists():
                return candidate
        except FileNotFoundError:
            pass

    # myo_sim pip's restructure dropped some monolithic host XMLs (e.g.
    # arm/myoarm.xml, torso/myotorso.xml) in favor of fragment-only assets;
    # myosuite bundles compatibility copies under envs/myo/assets/<family>/.
    _BUNDLED_FALLBACK_RESOLVERS = {
        "shoulder": ("resolve_arm_xml", "myoarm.xml"),
        "arm": ("resolve_arm_xml", "myoarm.xml"),
        "torso": ("resolve_torso_xml", "myotorso.xml"),
        "leg": ("resolve_leg_xml", "myolegs_with_torso.xml"),
    }
    if name in _BUNDLED_FALLBACK_RESOLVERS:
        from myosuite.envs.myo.assets import _resolve

        resolver_name, filename = _BUNDLED_FALLBACK_RESOLVERS[name]
        candidate = getattr(_resolve, resolver_name)(filename)
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        f"Cannot resolve fragment {name!r}. "
        "Install the myo-sim pip package (`pip install myo-sim`)."
    )


def _try_myo_sim_compose(name: str) -> mujoco.MjSpec | None:
    """Return a fragment-only MjSpec from myo_sim's compose pipeline, or None.

    Consults ``myo_sim.FRAGMENT_SPEC_BUILDERS`` so that names like ``"hand"``
    are transparently routed through the build-system compose path instead of
    falling back to a static bundled XML.  Small models without fragments
    (``"elbow"``) come from ``load_spec``.  Returns None if myo_sim is not
    installed, is too old to have the registry, or the name is not a composed
    fragment.  A builder that cannot run in this install (missing optional
    module or source file) is logged and also returns None; any other compose
    error is raised, because the fallback is a different model.
    """
    try:
        import myo_sim  # type: ignore[import-untyped]
    except ImportError:
        return None

    builders = getattr(myo_sim, "FRAGMENT_SPEC_BUILDERS", {})
    aliases = {"leg": "myolegs", "legs": "myolegs"}
    builder = builders.get(name) or builders.get(aliases.get(name, ""), None)
    if builder is None:
        static = name in getattr(myo_sim, "REGISTRY", {})
        return myo_sim.load_spec(name) if static else None
    try:
        return builder()
    except (ImportError, FileNotFoundError) as exc:
        logger.warning(
            "myo_sim compose for fragment %r is unavailable (%s: %s); "
            "falling back to the static fragment XML.",
            name,
            type(exc).__name__,
            exc,
        )
        return None


def _get_parent_body(spec: mujoco.MjSpec, parent: str) -> mujoco.MjsBody:
    """Return the MjsBody for *parent*, raising clearly if not found.

    Args:
        spec: The spec to search.
        parent: Body name, or ``"worldbody"`` for the root.

    Returns:
        The matching MjsBody.

    Raises:
        KeyError: If *parent* is not ``"worldbody"`` and cannot be found.
    """
    if parent == "worldbody":
        return spec.worldbody
    try:
        body = spec.body(parent)
    except Exception as exc:
        raise KeyError(
            f"Parent body {parent!r} not found in spec. "
            "Attach the parent fragment first, or use parent='worldbody'."
        ) from exc
    if body is None:
        # MjSpec.body() returns None (rather than raising) for unknown names.
        raise KeyError(
            f"Parent body {parent!r} not found in spec. "
            "Attach the parent fragment first, or use parent='worldbody'."
        )
    return body


def _add_mesh_body_to_spec(spec: mujoco.MjSpec, mb: _MeshBodySpec) -> None:
    """Add a mesh body with optional texture/material to *spec* in-place.

    Args:
        spec: The target MjSpec to modify.
        mb: Mesh body descriptor.
    """
    # Register mesh asset
    mesh = spec.add_mesh()
    mesh.name = f"{mb.name}_mesh"
    mesh.file = str(mb.mesh_file)
    mesh.scale = mb.scale

    # Register material (with or without texture)
    mat = spec.add_material()
    mat.name = f"{mb.name}_mat"
    mat.rgba = mb.rgba
    mat.shininess = mb.material_shininess
    mat.specular = mb.material_specular

    if mb.texture_file is not None:
        tex = spec.add_texture()
        tex.name = f"{mb.name}_tex"
        tex.type = mujoco.mjtTexture.mjTEXTURE_2D
        tex.file = str(mb.texture_file)
        # Index 0 is the diffuse texture slot in MjSpec's MjStringVec
        mat.textures[0] = tex.name

    # Create the body with a freejoint and mesh geom
    body = spec.worldbody.add_body(name=mb.name)
    body.pos = mb.pos
    body.quat = mb.quat
    body.add_freejoint(name=f"{mb.name}_free")
    geom = body.add_geom(
        name=f"{mb.name}_geom",
        type=mujoco.mjtGeom.mjGEOM_MESH,
    )
    geom.meshname = f"{mb.name}_mesh"
    geom.material = f"{mb.name}_mat"


def _delete_unused_assets(spec: mujoco.MjSpec) -> None:
    """Delete meshes, height fields, materials and textures nothing refers to."""

    def prune(assets: Iterable[Any], used: set[str]) -> None:
        for asset in list(assets):
            if asset.name not in used:
                spec.delete(asset)

    prune(spec.meshes, {geom.meshname for geom in spec.geoms})
    prune(spec.hfields, {geom.hfieldname for geom in spec.geoms})
    users = (*spec.geoms, *spec.sites, *spec.tendons)
    prune(spec.materials, {user.material for user in users})
    prune(spec.textures, {t for mat in spec.materials for t in mat.textures})


def myo_sim_body(
    name: str, root: str | None = None, **load_kwargs: Any
) -> mujoco.MjSpec:
    """Return a musculoskeletal body composed by ``myo_sim.load_spec``.

    In the recipe of an env on another model source
    (:mod:`~myosuite.core.model_sources`), that package composes it.

    This is the only way a registered env gets its muscles
    (``test_env_bodies_from_myo_sim.py``). myo_sim's XML files are its building blocks:
    what the composer adds to them is missing when a file is loaded directly.

    Args:
        name: Model name, see ``myo_sim.load_spec``.
        root: Keep only this body with everything below it and the muscles, tendons
            and equalities between those bodies. Its pose becomes relative to the world.
        **load_kwargs: Passed to ``myo_sim.load_spec``.

    Returns:
        A new, uncompiled spec.
    """
    spec = load_body_spec(name, **load_kwargs)
    if root is None:
        return spec
    for key in list(spec.keys):  # poses of the whole model
        spec.delete(key)
    part = mujoco.MjSpec()
    with suppress_empty_prefix_attach_warning():
        part.worldbody.add_frame().attach_body(spec.body(root), "", "")
    _delete_unused_assets(part)
    return part


class ModelBuilder:
    """Composable MJCF model builder.

    .. warning::
        **Experimental.**  See module docstring for the full list of unsupported
        scene features and recommended alternatives for production use.

    Records fragment attachments and transform functions lazily.  Every
    call to :meth:`build_spec` composes a fresh spec, which :meth:`build`
    compiles (nothing is cached here, since callers mutate the returned model
    and spec), and never modifies the seed or attached specs, so a builder can
    be built repeatedly.

    Positioning
    -----------
    Use :meth:`place_fragment` to attach a body-part at an explicit position
    and orientation in the scene.  Use :meth:`add_free_body` to add a
    free-floating prop (sphere, box, cylinder, …) at a given pose.
    Use :meth:`add_mesh_body` to add a free-floating body with a mesh and
    optional texture.  For anything else, :meth:`apply_transform` gives direct
    access to the compiled :class:`mujoco.MjSpec`.

    Examples:

        >>> # Attach elbow at origin (default)
        >>> model, spec = ModelBuilder().attach_fragment("elbow").build()

        >>> # Place hand 0.5 m above the origin, rotated 90° around Z
        >>> import numpy as np
        >>> model, spec = (
        ...     ModelBuilder()
        ...     .place_fragment("hand", pos=[0, 0, 0.5], quat=[0.707, 0, 0, 0.707])
        ...     .build()
        ... )

        >>> # Add a red sphere prop at (0.3, 0, 0.1)
        >>> model, spec = (
        ...     ModelBuilder()
        ...     .attach_fragment("hand")
        ...     .add_free_body("target_ball", pos=[0.3, 0, 0.1],
        ...                    geom_type=mujoco.mjtGeom.mjGEOM_SPHERE,
        ...                    geom_size=[0.02, 0, 0], rgba=[1, 0, 0, 1])
        ...     .build()
        ... )

        >>> # Add a mesh object with texture
        >>> model, spec = (
        ...     ModelBuilder()
        ...     .attach_fragment("hand")
        ...     .add_mesh_body("ball", mesh_file="/path/to/ball.obj",
        ...                    pos=[0.3, 0, 0.1], texture_file="/path/to/ball.png")
        ...     .build()
        ... )
    """

    def __init__(self) -> None:
        self._fragments: list[_FragmentSpec] = []
        self._free_bodies: list[_FreeBodySpec] = []
        self._mesh_bodies: list[_MeshBodySpec] = []
        self._transforms: list[Callable[[mujoco.MjSpec], mujoco.MjSpec]] = []
        self._timestep: float | None = None
        self._disable_contacts: bool = False
        self._xml_path: Path | None = None  # set by from_xml_file()
        self._xml_string: str | None = None
        self._xml_include: dict[str, bytes] | None = None
        self._seed_spec: mujoco.MjSpec | None = None

    @classmethod
    def from_xml_file(cls, path: str | Path) -> ModelBuilder:
        """Create a builder seeded from an existing MJCF XML file.

        Use this when the model cannot be expressed as a composition of
        registered fragments — e.g. when loading a complete monolithic XML
        and then applying surgical spec mutations via :meth:`apply_transform`.

        Chaining example::

            model, spec = (
                ModelBuilder.from_xml_file("myoarm.xml")
                .apply_transform(edit_fn_arm_reaching)
                .build()
            )

        Args:
            path: Absolute or relative path to the MJCF XML file.

        Returns:
            A new :class:`ModelBuilder` instance with *path* as its seed.
        """
        from myosuite.utils.asset_path_resolver import resolve_model_xml_path

        builder = cls()
        builder._xml_path = resolve_model_xml_path(Path(path))
        return builder

    @classmethod
    def from_myo_sim(cls, name: str, root: str | None = None) -> ModelBuilder:
        """Create a builder seeded from a body of ``myo_sim`` (:func:`myo_sim_body`)."""
        return cls.from_spec(myo_sim_body(name, root))

    @classmethod
    def from_xml_string(
        cls,
        xml: str,
        *,
        include: dict[str, bytes] | None = None,
    ) -> ModelBuilder:
        """Create a builder seeded from an in-memory MJCF string.

        Args:
            xml: MJCF document text.
            include: Optional virtual-filesystem map of ``include`` paths to
                raw XML bytes (MuJoCo ``MjSpec.from_string`` contract).

        Returns:
            A new :class:`ModelBuilder` instance with the string as its seed.
        """
        builder = cls()
        builder._xml_string = xml
        builder._xml_include = dict(include) if include else None
        return builder

    @classmethod
    def from_spec(cls, spec: mujoco.MjSpec) -> ModelBuilder:
        """Create a builder seeded from a pre-built ``MjSpec``.

        Args:
            spec: Fully constructed MuJoCo model specification.

        Returns:
            A new :class:`ModelBuilder` instance with *spec* as its seed.
        """
        builder = cls()
        builder._seed_spec = spec
        return builder

    def attach_fragment(self, name: str, parent: str = "worldbody") -> ModelBuilder:
        """Append a body-part XML fragment at the parent body's origin.

        To control placement, use :meth:`place_fragment` instead.

        Args:
            name: Fragment identifier (resolved via myo_sim.FragmentRegistry
                  or the bundled/legacy sim-asset fallback).
            parent: Name of the parent body to attach to.

        Returns:
            Self, for method chaining.
        """
        self._fragments.append(_FragmentSpec(name=name, parent=parent))
        return self

    def attach_spec(
        self,
        spec: mujoco.MjSpec,
        name: str = "<inline>",
        parent: str = "worldbody",
    ) -> ModelBuilder:
        """Attach a pre-built MjSpec fragment directly, bypassing file resolution.

        Use this when the fragment is composed programmatically rather than
        loaded from a static XML file — for example, a hand pruned from the
        full arm via ``myo_sim.build.compose.build_right_hand_from_arm_spec()``.

        Args:
            spec: A fully-constructed ``mujoco.MjSpec`` to attach.
            name: Label used in error messages and cache keys (not a file path).
            parent: Name of the parent body to attach to.

        Returns:
            Self, for method chaining.

        Example:
            >>> from myo_sim.build.compose import build_right_hand_from_arm_spec
            >>> model, spec = ModelBuilder().attach_spec(
            ...     build_right_hand_from_arm_spec(), name="hand"
            ... ).build()
        """
        self._fragments.append(_FragmentSpec(name=name, parent=parent, spec=spec))
        return self

    def attach_kinematics(self, name: str, parent: str = "worldbody") -> ModelBuilder:
        """Attach the kinematics-only component of a body part (Issue #75 API).

        Resolves to ``kinematics/<name>/body.xml`` in the myo_sim Issue #75
        directory layout (bodies, joints, and global sites only — no muscles or
        tendons).  Falls back transparently to the full ``<name>`` fragment when
        the new structure is not yet present in the submodule.

        Args:
            name: Body-part name (e.g. ``"elbow"``, ``"arm"``).
            parent: Name of the parent body to attach to.

        Returns:
            Self, for method chaining.
        """
        self._fragments.append(_FragmentSpec(name=f"kinematics/{name}", parent=parent))
        return self

    def attach_part(self, name: str, parent: str = "worldbody") -> ModelBuilder:
        """Attach the actuation component of a body part (Issue #75 API).

        Resolves to ``parts/<name>/muscles.xml`` in the myo_sim Issue #75
        directory layout (muscles, tendons, wrapping surfaces, and local sites).
        Falls back transparently to the full ``<name>`` fragment when the new
        structure is not yet present in the submodule.

        Args:
            name: Body-part name (e.g. ``"elbow"``, ``"arm"``).
            parent: Name of the parent body to attach to.

        Returns:
            Self, for method chaining.
        """
        self._fragments.append(_FragmentSpec(name=f"parts/{name}", parent=parent))
        return self

    def place_fragment(
        self,
        name: str,
        pos: _FloatVec3 = (0.0, 0.0, 0.0),
        quat: _FloatVec4 = (1.0, 0.0, 0.0, 0.0),
        parent: str = "worldbody",
    ) -> ModelBuilder:
        """Attach a fragment at an explicit position and orientation.

        The position and quaternion are relative to the *parent* body frame.
        The quaternion is in MJCF convention: ``[w, x, y, z]``.

        Args:
            name: Fragment identifier (same as :meth:`attach_fragment`).
            pos: 3-vector ``[x, y, z]`` offset from the parent origin (metres).
            quat: 4-vector ``[w, x, y, z]`` orientation quaternion.
            parent: Name of the parent body to attach to.

        Returns:
            Self, for method chaining.

        Example:
            >>> import numpy as np
            >>> builder = (
            ...     ModelBuilder()
            ...     .place_fragment("elbow", pos=[0, 0, 0])
            ...     .place_fragment("hand", pos=[0, 0, -0.35], parent="elbow_distal")
            ... )
        """
        self._fragments.append(
            _FragmentSpec(
                name=name,
                parent=parent,
                pos=np.asarray(pos, dtype=float),
                quat=np.asarray(quat, dtype=float),
            )
        )
        return self

    def add_free_body(
        self,
        name: str,
        pos: _FloatVec3 = (0.0, 0.0, 0.0),
        quat: _FloatVec4 = (1.0, 0.0, 0.0, 0.0),
        geom_type: int = mujoco.mjtGeom.mjGEOM_SPHERE,
        geom_size: _FloatVec3 = (0.02, 0.0, 0.0),
        rgba: _FloatVec4 = (0.8, 0.8, 0.2, 1.0),
        mass: float | None = None,
        condim: int = 3,
    ) -> ModelBuilder:
        """Add a free-floating prop body (sphere, box, cylinder, …) to the scene.

        The body gets a freejoint so it is fully unconstrained at episode start.
        Set its initial position at runtime via ``data.qpos[joint_addr:joint_addr+7]``.

        Args:
            name: Unique body name (also used as geom name and freejoint name).
            pos: Initial world-frame position ``[x, y, z]`` (metres).
            quat: Initial orientation quaternion ``[w, x, y, z]``.
            geom_type: MuJoCo geom type constant (default: sphere).
                       Use ``mujoco.mjtGeom.mjGEOM_BOX``,
                       ``mujoco.mjtGeom.mjGEOM_CYLINDER``, etc.
            geom_size: Geom size parameters — meaning depends on *geom_type*:
                       sphere ``[radius, 0, 0]``;
                       box ``[half-x, half-y, half-z]``;
                       cylinder ``[radius, half-height, 0]``.
            rgba: Colour and opacity ``[r, g, b, a]``.
            mass: Body mass in kg.  ``None`` lets MuJoCo infer from density.
            condim: Contact dimensionality (1, 3, 4, or 6).  Use 4 for
                    objects that require torsional friction (e.g. rolling balls).

        Returns:
            Self, for method chaining.

        Example:
            >>> import mujoco
            >>> builder = (
            ...     ModelBuilder()
            ...     .attach_fragment("hand")
            ...     .add_free_body("red_ball",   pos=[0.3, 0.0, 0.1],
            ...                    geom_type=mujoco.mjtGeom.mjGEOM_SPHERE,
            ...                    geom_size=[0.02, 0, 0], rgba=[1, 0, 0, 1],
            ...                    mass=0.0027, condim=4)
            ...     .add_free_body("blue_box",   pos=[0.0, 0.2, 0.05],
            ...                    geom_type=mujoco.mjtGeom.mjGEOM_BOX,
            ...                    geom_size=[0.03, 0.03, 0.03], rgba=[0, 0, 1, 1])
            ... )
        """
        self._free_bodies.append(
            _FreeBodySpec(
                name=name,
                geom_type=geom_type,
                geom_size=np.asarray(geom_size, dtype=float),
                rgba=np.asarray(rgba, dtype=float),
                pos=np.asarray(pos, dtype=float),
                quat=np.asarray(quat, dtype=float),
                mass=mass,
                condim=condim,
            )
        )
        return self

    def add_mesh_body(
        self,
        name: str,
        mesh_file: str | Path,
        pos: _FloatVec3 = (0.0, 0.0, 0.0),
        quat: _FloatVec4 = (1.0, 0.0, 0.0, 0.0),
        scale: _FloatVec3 = (1.0, 1.0, 1.0),
        texture_file: str | Path | None = None,
        rgba: _FloatVec4 = (0.8, 0.8, 0.8, 1.0),
        material_shininess: float = 0.5,
        material_specular: float = 0.3,
    ) -> ModelBuilder:
        """Add a free-floating body with a mesh geom and optional texture.

        The mesh file is loaded from disk at build time.  If *texture_file* is
        provided, a texture + material are created and applied to the geom;
        otherwise *rgba* is used as a flat colour.

        Args:
            name: Unique body name (also used as a prefix for the mesh, texture,
                  material, and freejoint names).
            mesh_file: Path to the ``.obj`` (or other MuJoCo-supported) mesh file.
            pos: Initial world-frame position ``[x, y, z]`` (metres).
            quat: Initial orientation quaternion ``[w, x, y, z]``.
            scale: Mesh scale factors ``[sx, sy, sz]`` applied at load time.
            texture_file: Optional path to a texture image (PNG, JPG, …).
                          When ``None``, the geom is rendered with *rgba* only.
            rgba: Flat colour and opacity ``[r, g, b, a]``.  Used as the geom
                  colour when no texture is provided, or as the material base
                  colour when a texture is provided.
            material_shininess: Shininess of the generated material (0–1).
            material_specular: Specular intensity of the generated material (0–1).

        Returns:
            Self, for method chaining.

        Raises:
            FileNotFoundError: If *mesh_file* or *texture_file* does not exist.

        Example:
            >>> builder = (
            ...     ModelBuilder()
            ...     .attach_fragment("hand")
            ...     .add_mesh_body(
            ...         "ping_pong_ball",
            ...         mesh_file="/path/to/ball.obj",
            ...         pos=[0.3, 0.0, 0.1],
            ...         texture_file="/path/to/ball.png",
            ...     )
            ... )
        """
        mesh_path = Path(mesh_file)
        if not mesh_path.exists():
            raise FileNotFoundError(f"Mesh file not found: {mesh_path}")

        tex_path: Path | None = None
        if texture_file is not None:
            tex_path = Path(texture_file)
            if not tex_path.exists():
                raise FileNotFoundError(f"Texture file not found: {tex_path}")

        self._mesh_bodies.append(
            _MeshBodySpec(
                name=name,
                mesh_file=mesh_path,
                pos=np.asarray(pos, dtype=float),
                quat=np.asarray(quat, dtype=float),
                scale=np.asarray(scale, dtype=float),
                texture_file=tex_path,
                rgba=np.asarray(rgba, dtype=float),
                material_shininess=float(material_shininess),
                material_specular=float(material_specular),
            )
        )
        return self

    def apply_transform(
        self, fn: Callable[[mujoco.MjSpec], mujoco.MjSpec]
    ) -> ModelBuilder:
        """Register an arbitrary MjSpec transform.

        Args:
            fn: Callable that receives and returns a MjSpec.

        Returns:
            Self, for method chaining.
        """
        self._transforms.append(fn)
        return self

    def set_timestep(self, dt: float) -> ModelBuilder:
        """Set the simulation timestep.

        Applied after all transforms, so it overrides the seed XML's
        ``<option timestep>``.

        Args:
            dt: Simulation timestep in seconds.

        Returns:
            Self, for method chaining.
        """
        self._timestep = dt
        return self

    def disable_cylinder_contacts(self) -> ModelBuilder:
        """Disable contacts on cylindrical geoms (reduces simulation stiffness).

        Applied after all transforms: every cylinder geom of the built model
        gets ``contype = conaffinity = 0``.

        Returns:
            Self, for method chaining.
        """
        self._disable_contacts = True
        return self

    def apply_sarcopenia(self, force_scale: float = 0.5) -> ModelBuilder:
        """Scale muscle peak forces to simulate sarcopenia.

        Args:
            force_scale: Fraction of original peak force to retain (0–1).

        Returns:
            Self, for method chaining.
        """
        from myosuite.core.muscle_conditions import apply_sarcopenia_to_spec

        def _sarco(spec: mujoco.MjSpec) -> mujoco.MjSpec:
            return apply_sarcopenia_to_spec(spec, force_scale=force_scale)

        return self.apply_transform(_sarco)

    def build(self) -> tuple[mujoco.MjModel, mujoco.MjSpec]:
        """Compose a fresh spec (see :meth:`build_spec`) and compile it into a MjModel.

        Returns:
            Tuple of (MjModel, MjSpec).  The spec is new on every call (a copy
            for :meth:`from_spec` seeds).

        Raises:
            FileNotFoundError: If a fragment XML cannot be resolved.
            KeyError: If a named parent body does not exist in the spec.
        """
        spec = self.build_spec()
        with suppress_empty_prefix_attach_warning():
            return spec.compile(), spec

    def build_spec(self) -> mujoco.MjSpec:
        """Compose a fresh spec from the seed, fragments, props, transforms and options.

        Returns:
            The uncompiled MjSpec, new on every call.

        Raises:
            FileNotFoundError: If a fragment XML cannot be resolved.
            KeyError: If a named parent body does not exist in the spec.
        """
        if self._seed_spec is not None:
            # Copy: the composition below must not mutate the caller's spec.
            spec = self._seed_spec.copy()
        elif self._xml_string is not None:
            spec = mujoco.MjSpec.from_string(
                self._xml_string,
                include=self._xml_include,
            )
        elif self._xml_path is not None:
            if not self._xml_path.exists():
                raise FileNotFoundError(f"XML not found: {self._xml_path}")
            spec = mujoco.MjSpec.from_file(str(self._xml_path))
        else:
            spec = mujoco.MjSpec()

        for frag in self._fragments:
            if frag.spec is not None:
                # Copy: attaching the same spec again (next build) adds nothing.
                frag_spec = frag.spec.copy()
            elif active_model_source() != DEFAULT_MODEL_SOURCE:
                raise ValueError(
                    f"Fragment {frag.name!r} comes from {DEFAULT_MODEL_SOURCE}, not "
                    f"from {active_model_source()}; use ModelBuilder.from_myo_sim."
                )
            else:
                composed = _try_myo_sim_compose(frag.name)
                if composed is not None:
                    frag_spec = composed
                else:
                    from myosuite.utils.asset_path_resolver import (
                        resolve_model_xml_path,
                    )

                    path = resolve_model_xml_path(_resolve_fragment_path(frag.name))
                    frag_spec = mujoco.MjSpec.from_file(str(path))
            parent_body = _get_parent_body(spec, frag.parent)
            frame = parent_body.add_frame()
            frame.pos = frag.pos
            frame.quat = frag.quat
            if frag_spec.nuserdata > 0:
                spec.nuserdata += frag_spec.nuserdata
                frag_spec.nuserdata = spec.nuserdata
            spec.attach(frag_spec, prefix="", suffix="", frame=frame)

        for fb in self._free_bodies:
            body = spec.worldbody.add_body(name=fb.name)
            body.pos = fb.pos
            body.quat = fb.quat
            geom = body.add_geom(
                name=fb.name,
                type=fb.geom_type,
                size=fb.geom_size,
                rgba=fb.rgba,
            )
            geom.condim = fb.condim
            if fb.mass is not None:
                geom.mass = fb.mass
            body.add_freejoint(name=fb.name + "_free")

        for mb in self._mesh_bodies:
            _add_mesh_body_to_spec(spec, mb)

        with suppress_empty_prefix_attach_warning():
            for transform in self._transforms:
                spec = transform(spec)

        if self._timestep is not None:
            spec.option.timestep = self._timestep
        if self._disable_contacts:
            for geom in spec.geoms:
                if geom.type == mujoco.mjtGeom.mjGEOM_CYLINDER:
                    geom.contype = 0
                    geom.conaffinity = 0

        return spec


def list_recipes() -> list[str]:
    """Return the names of all registered model recipes.

    Returns:
        Sorted list of recipe name strings.

    Example:
        >>> from myosuite.core.model_builder import list_recipes
        >>> "elbow_standard" in list_recipes()
        True
    """
    return sorted(_RECIPES)


# cache_clear of every cached_spec builder, for clear_spec_caches().
_SPEC_CACHE_CLEARS: list[Callable[[], None]] = []


class SpecCacheInfo(NamedTuple):
    """Statistics of a :func:`cached_spec` builder (``currsize``: specs kept)."""

    hits: int
    misses: int
    maxsize: int | None
    currsize: int


def _trim(entries: OrderedDict, maxsize: int | None) -> None:
    """Evict the least recently used entries beyond *maxsize*."""
    while maxsize is not None and len(entries) > maxsize:
        entries.popitem(last=False)


def cached_spec(
    maxsize: int | None = 32,
    min_uses: int = 2,
) -> Callable[[Callable[..., mujoco.MjSpec]], Callable[..., mujoco.MjSpec]]:
    """Memoize a deterministic ``MjSpec`` builder.

    The builder's arguments must capture every input that changes the spec it
    builds. A spec is kept from the *min_uses*-th build of its arguments on, so
    with the default of 2 a process that builds a model once (e.g. a vector-env
    worker making one env) keeps nothing, and one that builds it repeatedly
    (tests, in-process vector envs, train and eval envs) builds it twice. Every
    call returns a private spec that callers may edit and compile freely: the
    fresh build until the spec is kept, a :meth:`mujoco.MjSpec.copy` after.
    The cache is process-local; calls with unhashable arguments build without
    it, and setting the environment variable ``MYOSUITE_SPEC_CACHE=0`` disables
    it.

    Args:
        maxsize: Most specs kept, least recently used evicted first; ``None``
            keeps all.
        min_uses: Builds of an argument set before its spec is kept; 1 keeps
            the first build (small specs that a process rebuilds anyway).

    Returns:
        Decorator; the wrapped builder exposes ``cache_info`` and ``cache_clear``.

    Example:
        >>> @cached_spec()
        ... def _scene(path: str) -> mujoco.MjSpec:
        ...     return mujoco.MjSpec.from_file(path)
    """

    def decorator(
        build: Callable[..., mujoco.MjSpec],
    ) -> Callable[..., mujoco.MjSpec]:
        specs: OrderedDict[Hashable, mujoco.MjSpec] = OrderedDict()
        builds: OrderedDict[Hashable, int] = OrderedDict()  # keys not kept yet
        stats = {"hits": 0, "misses": 0}

        def cache_clear() -> None:
            specs.clear()
            builds.clear()
            stats.update(hits=0, misses=0)

        def cache_info() -> SpecCacheInfo:
            return SpecCacheInfo(stats["hits"], stats["misses"], maxsize, len(specs))

        _SPEC_CACHE_CLEARS.append(cache_clear)

        @functools.wraps(build)
        def wrapper(*args: Any, **kwargs: Any) -> mujoco.MjSpec:
            if os.environ.get("MYOSUITE_SPEC_CACHE") == "0":
                return build(*args, **kwargs)
            # Typed, as functools.lru_cache(typed=True): 1 and 1.0 differ.
            key = (
                args,
                tuple(kwargs.items()),
                tuple(map(type, args)),
                tuple(map(type, kwargs.values())),
            )
            try:
                hash(key)
            except TypeError:
                return build(*args, **kwargs)
            if key in specs:
                specs.move_to_end(key)
                stats["hits"] += 1
                return specs[key].copy()
            stats["misses"] += 1
            spec = build(*args, **kwargs)
            uses = builds.pop(key, 0) + 1
            if uses < min_uses:
                builds[key] = uses
                _trim(builds, maxsize)
                return spec
            specs[key] = spec
            _trim(specs, maxsize)
            return spec.copy()

        wrapper.cache_info = cache_info  # type: ignore[attr-defined]
        wrapper.cache_clear = cache_clear  # type: ignore[attr-defined]
        return wrapper

    return decorator


def clear_spec_caches() -> None:
    """Drop the specs of every :func:`cached_spec` builder, freeing their memory."""
    for clear in _SPEC_CACHE_CLEARS:
        clear()


@dataclass(frozen=True)
class _PartialEdit:
    """A ``functools.partial`` edit with equality by content, for the cache key.

    ``gymnasium.make`` deep-copies its kwargs, which copies a partial into a new
    object that compares unequal, so a partial ``edit_fn`` never hit the cache.
    """

    func: Callable[..., None]
    args: tuple[Any, ...]
    keywords: tuple[tuple[str, Any], ...]

    def __call__(self, spec: mujoco.MjSpec) -> None:
        self.func(*self.args, spec, **dict(self.keywords))


def _cache_edit_fn(
    edit_fn: Callable[[mujoco.MjSpec], None] | None,
) -> Callable[[mujoco.MjSpec], None] | None:
    """*edit_fn*, with a partial replaced by an equal-by-content :class:`_PartialEdit`."""
    if isinstance(edit_fn, functools.partial):
        edit = _PartialEdit(
            edit_fn.func, edit_fn.args, tuple(sorted(edit_fn.keywords.items()))
        )
        try:
            hash(edit)
        except TypeError:
            return edit_fn
        return edit
    return edit_fn


def _cwd() -> Path | None:
    """Working directory, or ``None`` if it no longer exists."""
    try:
        return Path.cwd()
    except FileNotFoundError:
        return None


@cached_spec()
def _recipe_spec(
    name: str,
    recipe_fn: Callable[[ModelBuilder], ModelBuilder],
    spec_fn: Callable[[], mujoco.MjSpec] | None,
    cwd: Path | None,
    edit_fn: Callable[[mujoco.MjSpec], None] | None,
    params: tuple[tuple[str, Any], ...],
) -> mujoco.MjSpec:
    """Uncompiled spec of recipe *name*, edited in place by *edit_fn*.

    *recipe_fn* and *spec_fn* tell re-registered recipes apart, *cwd* the relative asset
    paths a recipe may write (the TableTennis furniture meshes), *params* the
    reserved recipe kwargs.
    """
    source = name.rpartition(":")[0] or DEFAULT_MODEL_SOURCE
    with suppress_empty_prefix_attach_warning(), use_model_source(source) as bodies:
        spec = (
            spec_fn() if spec_fn is not None else recipe_fn(ModelBuilder()).build_spec()
        )
        if source != DEFAULT_MODEL_SOURCE and not bodies:
            raise ValueError(
                f"Recipe {name!r} takes no body from {source!r} "
                "(ModelBuilder.from_myo_sim), so it would run on the default models."
            )
        if edit_fn is not None:
            edit_fn(spec)
    return spec


def build_from_recipe(
    name: str,
    edit_fn: Callable[[mujoco.MjSpec], None] | None = None,
    **kwargs: Any,
) -> tuple[mujoco.MjModel, mujoco.MjSpec]:
    """Build a model from a named recipe.

    From its second build in a process (same recipe, edit, working directory
    and kwargs), the spec is kept and every call compiles a private copy of it
    (see :func:`cached_spec`). Files a recipe reads are not part of the key:
    after editing a model file in the running process, call
    :func:`clear_spec_caches` (or set ``MYOSUITE_SPEC_CACHE=0``).

    Args:
        name: Recipe name registered via @model_recipe, or ``"<source>:<recipe>"`` to
            build it with the bodies of another model source.
        edit_fn: In-place edit of the recipe spec, e.g. the ``edit_fn``
            kwarg of an env; built and cached with the recipe.
        **kwargs: Unused; reserved for future recipe parameterisation.

    Returns:
        Tuple of (MjModel, MjSpec).

    Example:
        >>> model, spec = build_from_recipe("elbow_standard")
    """
    spec = _recipe_spec(
        name,
        get_recipe(name),
        _SPEC_RECIPES.get(name.rpartition(":")[2]),
        _cwd(),
        _cache_edit_fn(edit_fn),
        tuple(sorted(kwargs.items())),
    )
    with suppress_empty_prefix_attach_warning():
        return spec.compile(), spec
