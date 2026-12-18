# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Registered envs take their muscles from ``myo_sim.load_spec``, not from XML files.

myo_sim's composer can add to a body what its XML files do not contain, such as a
muscle model of its own. An env that reads a file would miss that without any error.
"""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

pytestmark = pytest.mark.tier2

# Body of the musclemimic_models package, which only has XML files.
MUSCLEMIMIC = (
    "myoFullBodyDirectional-v0",
    "myoFullBodyWaypoint-v0",
    "myoMimicBimanual-v0",
    "myoMimicFullbody-v0",
    "myoMuscleMimicBimanual-v0",
    "myoMuscleMimicFullbody-v0",
)

# The other envs that still read a file with muscles, by reason. Only remove entries: new envs use
# ModelBuilder.from_myo_sim or a recipe built on it.
EXCEPTIONS: dict[str, tuple[str, ...]] = {
    "hand of the published policies, with another joint order and other names": (
        "myoChallengeBaodingP1-v1",
        "myoChallengeBaodingP2-v1",
        "myoChallengeBimanual-v0",
        "myoChallengeDieReorientDemo-v0",
        "myoChallengeDieReorientP1-v0",
        "myoChallengeDieReorientP2-v0",
        "myoHandKeyTurnFixed-v0",
        "myoHandKeyTurnRandom-v0",
        "myoHandObjHoldFixed-v0",
        "myoHandObjHoldRandom-v0",
        "myoHandPenTwirlFixed-v0",
        "myoHandPenTwirlRandom-v0",
    ),
    "torso in one piece, 0.25 kg heavier than load_spec('myolegs')": (
        "myoChallengeChaseTagP1-v0",
        "myoChallengeChaseTagP2-v0",
        "myoChallengeChaseTagP2eval-v0",
        "myoLegDirectionalBackward-v0",
        "myoLegDirectionalForward-v0",
        "myoLegDirectionalRandom-v0",
        "myoLegHillyTerrainWalk-v0",
        "myoLegRoughTerrainWalk-v0",
        "myoLegStairTerrainWalk-v0",
        "myoLegStandRandom-v0",
        "myoLegWalk-v0",
    ),
    "arm on hand-written muscle origins": (
        "myoChallengeRelocateP1-v0",
        "myoChallengeRelocateP2-v0",
        "myoChallengeRelocateP2eval-v0",
    ),
}

_SCRIPT = """
import json, sys
import mujoco
import myo_sim

loading = 0
read = []
load_spec = myo_sim.load_spec


def traced_load_spec(*args, **kwargs):
    global loading
    loading += 1
    try:
        return load_spec(*args, **kwargs)
    finally:
        loading -= 1


def watch(cls, name):
    original = getattr(cls, name)

    def wrapper(*args, **kwargs):
        out = original(*args, **kwargs)
        if cls is mujoco.MjSpec:
            types = [actuator.dyntype for actuator in out.actuators]
        else:
            types = list(out.actuator_dyntype)
        if not loading and mujoco.mjtDyn.mjDYN_MUSCLE in types:
            read.append(name)
        return out

    setattr(cls, name, staticmethod(wrapper))


def clear_caches():
    for name, module in list(sys.modules.items()):
        if name.startswith("myosuite"):
            for value in list(vars(module).values()):
                if hasattr(value, "cache_clear"):
                    value.cache_clear()


myo_sim.load_spec = traced_load_spec
for name in ("from_file", "from_string"):
    watch(mujoco.MjSpec, name)
for name in ("from_xml_path", "from_xml_string"):
    watch(mujoco.MjModel, name)

import myosuite
from myosuite import make_env
from myosuite.core import registry
from myosuite.core.model_builder import clear_spec_caches

result = {}
if sys.argv[1] == "cpu":
    ids = list(registry._ENV_REGISTRY)
else:
    import myosuite.envs.myo.backends.mjlab
    from mjlab.tasks.registry import list_tasks, load_env_cfg

    ids = [i for i in list_tasks() if i.startswith("myo")]
variants = ("myoSarc", "myoFati", "myoReaf")  # the same bodies
for env_id in sorted(i for i in ids if not i.startswith(variants)):
    clear_spec_caches()
    clear_caches()
    read.clear()
    if sys.argv[1] == "cpu":
        make_env(env_id).close()
    else:
        for entity in load_env_cfg(env_id).scene.entities.values():
            entity.spec_fn()
    result[env_id] = bool(read)
print("RESULT" + json.dumps(result))
"""


def _reads_muscles_from_files(backend: str) -> dict[str, bool]:
    """For every env: whether building it reads muscles outside ``load_spec``."""
    out = subprocess.run(
        [sys.executable, "-c", _SCRIPT, backend],
        capture_output=True,
        text=True,
        check=False,
    )
    lines = [line for line in out.stdout.splitlines() if line.startswith("RESULT")]
    assert lines, out.stderr[-3000:]
    return json.loads(lines[0].removeprefix("RESULT"))


def _check(reads: dict[str, bool]) -> None:
    known = {env_id for env_ids in EXCEPTIONS.values() for env_id in env_ids}
    allowed = known.union(MUSCLEMIMIC)
    new = sorted(i for i, from_file in reads.items() if from_file and i not in allowed)
    assert not new, f"read muscles from a file, use ModelBuilder.from_myo_sim: {new}"
    done = sorted(i for i in known if reads.get(i) is False)
    assert not done, f"no longer read a file, remove them from EXCEPTIONS: {done}"


def test_cpu_envs_take_their_muscles_from_load_spec() -> None:
    _check(_reads_muscles_from_files("cpu"))


def test_mjlab_envs_take_their_muscles_from_load_spec() -> None:
    pytest.importorskip("mjlab")
    _check(_reads_muscles_from_files("mjlab"))
