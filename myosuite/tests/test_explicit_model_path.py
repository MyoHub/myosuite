"""An explicit ``model_path`` replaces the registered default model recipe."""

import pytest

from myosuite import make_env
from myosuite.envs.myo.assets._resolve import resolve_elbow_xml

pytestmark = pytest.mark.tier1

_ENV_IDS = (
    "myoElbowPose1D6MRandom-v0",
    "myoFingerReachFixed-v0",
    "myoChallengeSoccerP1-v0",
    "myoChallengeRelocateP1-v0",
)


def test_custom_model_path_is_used(tmp_path):
    src = resolve_elbow_xml()
    text = src.read_text().replace(
        "</mujoco>", '<option timestep="0.004321"/></mujoco>'
    )
    edited = tmp_path / "elbow.xml"
    edited.write_text(text)
    env = make_env("myoElbowPose1D6MRandom-v0", model_path=str(edited))
    assert env.unwrapped.model.opt.timestep == pytest.approx(0.004321)


@pytest.mark.parametrize("env_id", _ENV_IDS)
def test_missing_model_path_raises(env_id):
    with pytest.raises(FileNotFoundError):
        make_env(env_id, model_path="deliberately_invalid_model_path.xml")
