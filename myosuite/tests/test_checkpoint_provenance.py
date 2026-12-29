"""Checkpoint load guards and legacy manifest compatibility."""

from __future__ import annotations

import copy
import json
import warnings
from pathlib import Path
from typing import Any

import pytest

import myosuite
from myosuite import make_env
from myosuite.integrations.musclemimic.model_versions import resolve_models_version
from myosuite.utils import checkpoint_manifest as cm
from myosuite.utils.deployment_manifest import (
    env_deployment_manifest,
    model_identity,
    validate_policy_manifest,
    write_deployment_manifest,
)

pytestmark = pytest.mark.tier1


def test_new_checkpoint_guard_precedes_deserialization_and_legacy_stays_readable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from myosuite.utils import checkpoint_utils

    checkpoint = tmp_path / "policy.zip"
    checkpoint.write_bytes(b"test fixture")
    with make_env("myoElbowPose1D6MFixed-v0") as env:
        # Schema 1 remains usable without new metadata.
        (tmp_path / cm.MANIFEST_NAME).write_text(
            json.dumps({"schema": 1, "contract": {}})
        )
        assert validate_policy_manifest(checkpoint, env) == []
        manifest = env_deployment_manifest(env, artifacts={checkpoint.name: checkpoint})
        write_deployment_manifest(checkpoint, manifest)
        assert validate_policy_manifest(checkpoint, env) == []
        called = []
        monkeypatch.setattr(
            checkpoint_utils, "load_sb3_model", lambda *a: called.append(a)
        )
        checkpoint.write_bytes(b"different checkpoint with same shape")
        with pytest.raises(ValueError, match="artifact policy.zip"):
            checkpoint_utils.load_policy(env, checkpoint)
        assert not called
        checkpoint.write_bytes(b"test fixture")
        env.unwrapped.model.body_mass[1] *= 2
        with pytest.raises(ValueError, match="model"):
            validate_policy_manifest(checkpoint, env)


def test_a_policy_of_another_build_is_compared_with_a_new_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_id = "myoElbowPose1D6MFixed-v0"
    checkpoint = tmp_path / "model_1.pt"
    checkpoint.write_bytes(b"fixture")
    with make_env(env_id) as env:
        path = cm.write_manifest(tmp_path, env_id, env=env)
        manifest = json.loads(path.read_text())
        deployment = manifest["deployment"]
        model, runtime = deployment["model"], deployment["runtime"]
        system = runtime["platform"].split("-")[0]
        processor = "x86_64" if "aarch64" in runtime["platform"] else "aarch64"

        def accepted(**kwargs: Any) -> None:
            path.write_text(json.dumps(manifest))
            with pytest.warns(UserWarning, match=f"with a new {env_id}"):
                assert validate_policy_manifest(checkpoint, env, **kwargs) == []

        def refused(match: str = "recorded with MuJoCo .* now MuJoCo") -> None:
            path.write_text(json.dumps(manifest))
            with pytest.raises(ValueError, match=match):
                validate_policy_manifest(checkpoint, env)

        with monkeypatch.context() as patch, warnings.catch_warnings():
            patch.setitem(runtime, "platform", "Other-1.0")
            path.write_text(json.dumps(manifest))
            warnings.simplefilter("error")  # The same hash needs no new env.
            assert validate_policy_manifest(checkpoint, env) == []
        model["physical_sha256"] = "0" * 64
        refused("mismatch: model[.]")  # The same build, but another model.
        for record, key, value in (
            (model, "mujoco_version", "1.0"),
            (runtime, "platform", "Other-1.0"),
            (runtime, "platform", f"{system}-1.0-{processor}"),
        ):
            with monkeypatch.context() as patch:
                patch.setitem(record, key, value)
                accepted()
        runtime["platform"] = "Other-1.0"
        accepted(current=env_deployment_manifest(env))
        assert manifest["model_from_env_id"]
        release = ".".join(myosuite.__version__.split(".")[:2])
        for key, value in (
            ("myosuite_version", f"{release}.99"),  # Another patch release.
            ("musclemimic_models_version", resolve_models_version()),
        ):
            with monkeypatch.context() as patch:
                patch.setitem(manifest, key, value)
                accepted()
        for field in ("interface", "timing", "physics_options"):
            with monkeypatch.context() as patch:
                patch.setitem(deployment, field, {})
                refused(f"mismatch: {field}")  # The new env replaces only the model.
        with monkeypatch.context() as patch:
            patch.delitem(manifest, "model_from_env_id")  # As for 3.2.0.
            accepted()
            patch.setitem(manifest, "subject", {"total_mass": 60.0})
            refused()
        for record, key, value in (
            (manifest, "env_id", "notRegistered-v0"),
            (manifest, "model_from_env_id", False),
            (manifest, "myosuite_version", "1.0.0"),
            (manifest, "musclemimic_models_version", "0.0.1"),
            (runtime["dependencies"], "myo_sim", "0.0.1"),
            (model, "kinematic_fingerprint", "0" * 64),
        ):
            with monkeypatch.context() as patch:
                patch.setitem(record, key, value)
                refused()
        with monkeypatch.context() as patch:
            patch.setattr(myosuite, "myosuite_env_suite", [])  # A task of the user.
            refused()
        with monkeypatch.context() as patch:
            patch.delattr(cm, "_env_digest")  # The new env cannot be built.
            with pytest.warns(UserWarning, match=f"Cannot build {env_id}"):
                refused()
                cm.write_manifest(tmp_path, env_id, env=env)
        assert not cm.read_manifest(tmp_path)["model_from_env_id"]
        sidecar = write_deployment_manifest(
            checkpoint, {**deployment, "checkpoint": {}}
        )
        refused()  # It names no env.
        sidecar.unlink()
        env.unwrapped.model.body_mass[1] *= 1.01
        refused()


def test_writer_records_actual_configured_model_and_control_step(
    tmp_path: Path,
) -> None:
    from myosuite.core.config import EnvConfig

    (tmp_path / "model_1.pt").write_bytes(b"fixture")
    config = tmp_path / "params" / "agent.yaml"
    config.parent.mkdir()
    config.write_text("actor:\n  activation: elu\n")
    with make_env(EnvConfig("myoElbowPose1D6MFixed-v0", ctrl_dt=0.01)) as env:
        env.unwrapped.model.body_mass[1] *= 2
        with pytest.warns(UserWarning, match="does not have the recorded model"):
            cm.write_manifest(tmp_path, "myoElbowPose1D6MFixed-v0", env=env)
        manifest = cm.read_manifest(tmp_path)
        assert manifest["schema"] == 2
        assert manifest["contract"]["ctrl_dt"] == 0.01
        assert manifest["deployment"]["model"] == model_identity(env.unwrapped.model)
        assert not manifest["model_from_env_id"]
        assert validate_policy_manifest(tmp_path / "model_1.pt", env) == []
        config.write_text("actor:\n  activation: relu\n")
        with pytest.raises(ValueError, match="artifact params/agent.yaml"):
            validate_policy_manifest(tmp_path / "model_1.pt", env)


def test_a_scaled_env_needs_a_checkpoint_of_its_body(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from myosuite.utils import checkpoint_utils

    env_id = "myoLegWalk-v0"
    checkpoint = tmp_path / "policy.zip"
    checkpoint.write_bytes(b"test fixture")
    with make_env(env_id) as nominal, make_env(env_id, scales={"femur_r": 1.1}) as env:
        monkeypatch.setattr(checkpoint_utils, "load_sb3_model", lambda *a: nominal)
        copied = copy.deepcopy(env)  # has no spec, so its nominal body is unknown
        with pytest.raises(ValueError, match="cannot be compared"):
            checkpoint_utils.load_policy(copied, checkpoint, strict=True)
        with pytest.warns(UserWarning, match="cannot be compared"):
            checkpoint_utils.load_policy(copied, checkpoint)
        for manifest in (None, {"schema": 1, "contract": {}}):  # neither names a body
            if manifest is not None:
                (tmp_path / cm.MANIFEST_NAME).write_text(json.dumps(manifest))
            with warnings.catch_warnings():
                warnings.simplefilter("error")  # a nominal env reads it as before
                checkpoint_utils.load_policy(nominal, checkpoint, strict=True)
            with pytest.raises(ValueError, match="bodies differ"):
                checkpoint_utils.load_policy(env, checkpoint, strict=True)
            with pytest.warns(UserWarning, match="bodies differ"):
                checkpoint_utils.load_policy(env, checkpoint)
            with pytest.warns(UserWarning, match="bodies differ"):  # a transfer test
                checkpoint_utils.load_policy(
                    env, checkpoint, strict=True, allow_provenance_mismatch=True
                )
        record = env_deployment_manifest(env, artifacts={checkpoint.name: checkpoint})
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # recorded on this body
            cm.write_manifest(tmp_path, env_id, env=env, deployment=record)
            for scaled in (env, copied):
                checkpoint_utils.load_policy(scaled, checkpoint, strict=True)
            (tmp_path / cm.MANIFEST_NAME).unlink()
            write_deployment_manifest(checkpoint, record)
            checkpoint_utils.load_policy(env, checkpoint, strict=True)
