# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Unit tests for RSL-RL v3/v4/v5 checkpoint loading."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")
pytest.importorskip("rsl_rl")

from myosuite.utils.rslrl_policy import (  # noqa: E402
    MLP,
    EmpiricalNormalization,
    extract_actor_state_dict,
    load_rslrl_policy,
)

pytestmark = pytest.mark.tier1


def test_extract_actor_state_dict_supports_v3_and_v5() -> None:
    v5_raw = {
        "actor_state_dict": {
            "mlp.0.weight": torch.ones(8, 4),
            "mlp.0.bias": torch.zeros(8),
            "distribution.std_param": torch.full((3,), 0.25),
        }
    }
    assert set(extract_actor_state_dict(v5_raw)) == set(v5_raw["actor_state_dict"])

    v3_raw = {
        "model_state_dict": {
            "actor.0.weight": torch.ones(8, 4),
            "actor.0.bias": torch.zeros(8),
            "actor_obs_normalizer._mean": torch.zeros(1, 4),
            "actor_obs_normalizer._std": torch.ones(1, 4),
            "std": torch.full((3,), 0.4),
            "critic.0.weight": torch.ones(8, 4),
        }
    }
    v3_out = extract_actor_state_dict(v3_raw)
    assert "mlp.0.weight" in v3_out
    assert "obs_normalizer._mean" in v3_out
    assert "distribution.std_param" in v3_out
    assert all(not k.startswith("critic.") for k in v3_out)

    v3_ac = {
        "actor_critic_state_dict": {
            "actor.0.weight": torch.ones(3, 4),
            "log_std": torch.zeros(3),
        }
    }
    ac_out = extract_actor_state_dict(v3_ac)
    assert "mlp.0.weight" in ac_out
    assert "distribution.log_std_param" in ac_out

    with pytest.raises(ValueError, match="neither 'actor_state_dict' nor"):
        extract_actor_state_dict({"optimizer_state_dict": {}})

    with pytest.raises(ValueError, match="Could not locate actor weights"):
        extract_actor_state_dict(
            {"model_state_dict": {"critic.0.weight": torch.ones(2, 2)}}
        )


def test_v3_mlp_checkpoint_loads_and_matches_forward(tmp_path: Path) -> None:
    torch.manual_seed(7)
    obs_dim, act_dim = 12, 5
    mlp = MLP(obs_dim, act_dim, [16, 16], "swish").eval()
    norm = EmpiricalNormalization(obs_dim).eval()
    norm._mean.copy_(torch.linspace(-0.2, 0.2, obs_dim).unsqueeze(0))
    norm._var.copy_(torch.linspace(0.64, 1.44, obs_dim).unsqueeze(0))
    norm._std.copy_(norm._var.sqrt())

    v3_state: dict[str, torch.Tensor] = {
        f"actor.{k}": v for k, v in mlp.state_dict().items()
    }
    v3_state |= {f"actor_obs_normalizer.{k}": v for k, v in norm.state_dict().items()}
    v3_state["log_std"] = torch.full((act_dim,), -0.5)

    run_dir = tmp_path / "run_v3"
    (run_dir / "params").mkdir(parents=True)
    (run_dir / "params" / "agent.yaml").write_text(
        yaml.safe_dump({"policy": {"activation": "swish"}}), encoding="utf-8"
    )
    ckpt = run_dir / "model_50.pt"
    torch.save({"model_state_dict": v3_state}, ckpt)

    loaded = load_rslrl_policy(ckpt, act_dim)
    sample = torch.randn(4, obs_dim)
    with torch.no_grad():
        torch.testing.assert_close(
            loaded(sample), mlp(norm(sample)), atol=1e-6, rtol=1e-6
        )
    torch.testing.assert_close(loaded.std, torch.full((act_dim,), -0.5).exp())

    del v3_state["actor_obs_normalizer._std"]
    torch.save({"model_state_dict": v3_state}, ckpt)
    with pytest.raises(RuntimeError, match="_std"):
        load_rslrl_policy(ckpt, act_dim)
    v3_state["memory_a.rnn.weight_ih_l0"] = torch.ones(2, 2)
    torch.save({"model_state_dict": v3_state}, ckpt)
    with pytest.raises(ValueError, match="recurrent"):
        load_rslrl_policy(ckpt, act_dim)


def test_weights_the_loader_cannot_use_are_refused(tmp_path: Path) -> None:
    ckpt = tmp_path / "model_1.pt"
    layer = {"0.weight": torch.ones(3, 4), "0.bias": torch.zeros(3)}
    v2 = {
        "model_state_dict": {f"actor.{k}": v for k, v in layer.items()},
        "obs_norm_state_dict": {"_mean": torch.zeros(1, 4)},
    }
    v5 = {f"mlp.{k}": v for k, v in layer.items()} | {"rnn.weight": torch.ones(1)}
    v3 = {f"actor.{k}": v for k, v in layer.items()}
    v3 = {"model_state_dict": v3 | {"actor_cnns.camera.0.weight": torch.ones(1)}}
    for state, match in (
        (v2, "obs_norm_state_dict"),
        (v3, "actor_cnns"),
        ({"actor_state_dict": v5}, "rnn"),
    ):
        torch.save(state, ckpt)
        with pytest.raises(ValueError, match=match):
            load_rslrl_policy(ckpt, 3)


@pytest.mark.parametrize(
    ("key", "value"),
    [("std", 0.4), ("log_std", float(np.log(0.4))), ("distribution.std_param", 0.4)],
)
def test_v4_and_v5_action_std(tmp_path: Path, key: str, value: float) -> None:
    ckpt = tmp_path / "model_1.pt"
    mlp = MLP(4, 3, [8], "elu").eval()
    actor = {f"mlp.{k}": v for k, v in mlp.state_dict().items()}
    torch.save({"actor_state_dict": actor | {key: torch.full((3,), value)}}, ckpt)
    policy = load_rslrl_policy(ckpt, 3)
    torch.testing.assert_close(policy.std, torch.full((3,), 0.4))
    torch.testing.assert_close(policy(torch.ones(1, 4)), mlp(torch.ones(1, 4)))
