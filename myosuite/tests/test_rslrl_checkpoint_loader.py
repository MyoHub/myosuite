# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Unit tests for RSL-RL v3/v4/v5 checkpoint extraction and custom trunk builder hooks."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from myosuite.utils import rslrl_policy  # noqa: E402
from myosuite.utils.export_onnx import export_rslrl_to_onnx  # noqa: E402
from myosuite.utils.rslrl_policy import (  # noqa: E402
    _build_mlp,
    _build_normalizer,
    extract_actor_state_dict,
    load_rslrl_policy,
    register_actor_trunk_builder,
    unregister_actor_trunk_builder,
)

pytestmark = pytest.mark.tier1


class _ToyLayerNormTrunk(nn.Module):
    """Minimal non-MLP trunk whose first parameter is 1-D (LayerNorm weight)."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.proj = nn.Linear(in_dim, hidden_dim)
        self.head = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(torch.tanh(self.proj(self.norm(x))))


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


@pytest.fixture(params=[True, False], ids=["rsl_rl", "without_rsl_rl"])
def rsl_rl_installed(request: Any, monkeypatch: pytest.MonkeyPatch) -> bool:
    if not request.param:
        monkeypatch.setattr(rslrl_policy, "_RslMLP", None)
        monkeypatch.setattr(rslrl_policy, "_RslEmpiricalNormalization", None)
    elif rslrl_policy._RslMLP is None:
        pytest.skip("rsl-rl-lib is not installed")
    return request.param


@pytest.mark.parametrize("activation", ["elu", "swish", "mish", "crelu", "softplus"])
def test_fallback_modules_match_rsl_rl(activation: str) -> None:
    modules = pytest.importorskip("rsl_rl.modules")
    if not hasattr(modules, "MLP"):  # RSL-RL 3.x
        modules = pytest.importorskip("rsl_rl.networks")
    x = torch.randn(4, 6)
    mlp = modules.MLP(6, 3, [8, 8], activation)
    own_mlp = rslrl_policy._FallbackMLP(6, 3, [8, 8], activation)
    own_mlp.load_state_dict(mlp.state_dict())
    norm = modules.EmpiricalNormalization(6)
    norm.update(5 * torch.randn(32, 6) + 1)
    own_norm = rslrl_policy._FallbackEmpiricalNormalization(6)
    own_norm.load_state_dict(norm.state_dict())
    torch.testing.assert_close(own_mlp(own_norm(x)), mlp(norm(x)))


def test_v3_mlp_checkpoint_loads_and_matches_forward(
    tmp_path: Path, rsl_rl_installed: bool
) -> None:
    torch.manual_seed(7)
    obs_dim, act_dim = 12, 5
    mlp = _build_mlp(obs_dim, act_dim, [16, 16], "swish").eval()
    norm = _build_normalizer(obs_dim).eval()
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


def test_registered_actor_trunk_builder_loads_and_exports_onnx(tmp_path: Path) -> None:
    torch.manual_seed(11)
    obs_dim, hidden_dim, act_dim = 10, 20, 4
    trunk = _ToyLayerNormTrunk(obs_dim, hidden_dim, act_dim).eval()
    norm = _build_normalizer(obs_dim).eval()
    norm._mean.copy_(torch.randn(1, obs_dim))
    norm._var.copy_(torch.rand(1, obs_dim) + 0.25)
    norm._std.copy_(norm._var.sqrt())

    state: dict[str, torch.Tensor] = {
        f"mlp.{k}": v for k, v in trunk.state_dict().items()
    }
    for k, v in norm.state_dict().items():
        state[f"obs_normalizer.{k}"] = v
    state["distribution.std_param"] = torch.full((act_dim,), 0.2)

    run_dir = tmp_path / "custom_run"
    (run_dir / "params").mkdir(parents=True)
    (run_dir / "params" / "agent.yaml").write_text(
        yaml.safe_dump({"actor": {"class_name": "pkg.custom:ToyModel"}}),
        encoding="utf-8",
    )
    ckpt = run_dir / "model_100.pt"
    torch.save({"actor_state_dict": state}, ckpt)

    # Without the builder registered, loading reports a clear ValueError naming class_name.
    with pytest.raises(ValueError, match="pkg.custom:ToyModel"):
        load_rslrl_policy(ckpt, act_dim)

    def _toy_builder(
        mlp_state: dict[str, torch.Tensor], actor_cfg: dict[str, Any]
    ) -> tuple[nn.Module, int, int] | None:
        if "proj.weight" not in mlp_state or "head.weight" not in mlp_state:
            return None
        in_d = int(mlp_state["proj.weight"].shape[1])
        hid_d = int(mlp_state["proj.weight"].shape[0])
        out_d = int(mlp_state["head.weight"].shape[0])
        mod = _ToyLayerNormTrunk(in_d, hid_d, out_d)
        mod.load_state_dict(mlp_state)
        return mod, in_d, out_d

    with pytest.raises(ValueError, match="non-empty"):
        register_actor_trunk_builder("", _toy_builder)

    register_actor_trunk_builder("test.toy", _toy_builder)
    try:
        loaded = load_rslrl_policy(ckpt, act_dim)
        assert loaded.obs_dim == obs_dim
        sample = torch.randn(5, obs_dim)
        with torch.no_grad():
            expected = trunk(norm(sample))
            torch.testing.assert_close(loaded(sample), expected, atol=1e-6, rtol=1e-6)

        if (
            importlib.util.find_spec("onnx") is not None
            and importlib.util.find_spec("onnxruntime") is not None
        ):
            import onnxruntime as ort

            onnx_path = tmp_path / "toy_policy.onnx"
            export_rslrl_to_onnx(ckpt, onnx_path, obs_dim, act_dim)
            sess = ort.InferenceSession(
                str(onnx_path), providers=["CPUExecutionProvider"]
            )
            actual = sess.run(["action"], {"obs": sample.numpy()})[0]
            np.testing.assert_allclose(actual, expected.numpy(), atol=1e-5, rtol=1e-5)
    finally:
        unregister_actor_trunk_builder("test.toy")

    with pytest.raises(ValueError, match="No mlp.<index>.weight layers"):
        load_rslrl_policy(ckpt, act_dim)


@pytest.mark.parametrize(
    ("key", "value"),
    [("std", 0.4), ("log_std", float(np.log(0.4))), ("distribution.std_param", 0.4)],
)
def test_v4_and_v5_action_std(tmp_path: Path, key: str, value: float) -> None:
    ckpt = tmp_path / "model_1.pt"
    mlp = _build_mlp(4, 3, [8], "elu").eval()
    actor = {f"mlp.{k}": v for k, v in mlp.state_dict().items()}
    torch.save({"actor_state_dict": actor | {key: torch.full((3,), value)}}, ckpt)
    policy = load_rslrl_policy(ckpt, 3)
    torch.testing.assert_close(policy.std, torch.full((3,), 0.4))
    torch.testing.assert_close(policy(torch.ones(1, 4)), mlp(torch.ones(1, 4)))
