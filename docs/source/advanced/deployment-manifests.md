# Deployment Manifests

`manifest.json` schema 2 keeps the schema-1 contract fields and can add a versioned `deployment` section, which records
the compiled model. `write_manifest` adds this section unless you pass `contract` without `env`, `scales`, `total_mass`
or `deployment`. Old manifests remain readable.

## Write a manifest

1. Save the policy first, as `model_*.pt` or `*.zip`. `write_manifest` hashes these files, the statistics of a `.zip`
   policy (see below) and `params/**/*.yaml`. It ignores other files, and `load_policy` refuses a policy whose hash is
   missing.
2. Build one new env (no `VecEnv`) with the configuration of the training env: its scaling, strength, mass, wrappers
   and timing. Do not reset it. In many envs, a reset changes the model, for example the terrain, the target site or
   the size of an object. No new env has such a model.
3. Pass this env to `write_manifest`. Without `env` and `contract`, `write_manifest` builds the registered env itself,
   with `scales` and `total_mass` if you pass them.
4. Publish `manifest.json` together with every file that it records under `artifacts`.

```python
from pathlib import Path

from myosuite import make_env
from myosuite.utils.checkpoint_manifest import write_manifest
from myosuite.utils.checkpoint_utils import load_policy

env_id, folder = "myoElbowPose1D6MFixed-v0", Path("checkpoints/elbow")  # with policy.zip
with make_env(env_id) as env:
    write_manifest(folder, env_id, env=env)

with make_env(env_id) as env:
    policy = load_policy(env, folder / "policy.zip", strict=True)
    obs, _ = env.reset(seed=0)
    action = policy(obs)
```

In Stable-Baselines3, `model.save()` does not save the `VecNormalize` statistics. Save them next to the policy, for
`policy.zip` with `vec_env.save(folder / "policy_vecnormalize.pkl")`. `write_manifest` and `load_policy` also find the
names `vecnormalize.pkl` and `vec_normalize.pkl`. They find the files of `CheckpointCallback(save_vecnormalize=True)` if
you keep both names. Without statistics under one of these names, `load_policy` runs the policy on raw observations and
does not warn.

Backfilling a manifest describes today's deployment target; weights alone cannot prove which physical model was
used during training. For reproducibility, write the manifest when saving the checkpoint and retain that original
record instead of regenerating it against a later model release. A published baseline that records its compiled model
gets a new manifest if a release changes `major.minor`, the `myo_sim` version or this model (see
`docs/baseline_checkpoints.md`). The old manifest stays at its tag.

## Fields

The deployment section contains:

| Field | Meaning |
|---|---|
| `model.physical_sha256` | Exact compiled model arrays, options, names and embedded assets, excluding machine-local source paths |
| `model.kinematic_fingerprint` | Existing rounded body/joint/coupling compatibility hash, with no landmark/sole targets; cannot establish physical identity |
| `artifacts` | Bundle-relative file paths, byte SHA-256 and sizes; no model weights are embedded in JSON. If a recorded file changes or is missing, `load_policy` refuses every policy that uses this manifest |
| `checkpoint` | Source checkpoint byte identity; provenance only, need not ship with ONNX |
| `references` | Named motion/calibration input hashes; pinned HF provenance can accompany each record |
| `interface` | Ordered observations/actions, shapes, units, history and action/command semantics supplied by the caller |
| `normalization` | Frozen normalization and whether it is embedded; absent details remain `unknown` |
| `timing` | Physics timestep, control timestep and exact integer decimation |
| `physics_options` | Native solver, contact and other MuJoCo option values |
| `runtime` | Backend, build-time Python/platform/packages plus explicit target runtime versions, without importing optional training libraries |

The physical hash algorithm is versioned and tied to the recorded MuJoCo version and platform. Native versions may
produce different compiled representations for equivalent XML. The Windows and Linux builds of one version also give
most envs different hashes, because the last digits of some values and the order of mesh polygons differ. For some hand
envs and scaled bodies, the last digits also depend on the type of CPU.
The hash covers the values that the model holds when the manifest is written. It does not describe a
domain-randomization distribution, arbitrary Python code or `MjData`. Record wrapper/command/randomization
configuration in the explicit interface metadata.
For source-byte provenance, also hash the source XML and assets; compiled identity cannot recover discarded comments
or the original file format. These hashes detect differences; they are not signatures or evidence of policy quality.

## Browser and ONNX deployments

For a browser or custom deployment, use the compiled deployment model and explicit metadata:

```python
from myosuite.utils.deployment_manifest import (
    artifact_record, build_deployment_manifest,
    validate_deployment_manifest, write_deployment_manifest,
)

manifest = build_deployment_manifest(
    model,
    interface={
        "observations": [{"name": "joint_angle", "shape": [1], "units": "rad"}],
        "actions": [{"name": "muscle", "shape": [6], "units": "excitation"}],
        "history": {"length": 1, "order": "term-major"},
        "action_mapping": "sigmoid before actuator write",
    },
    control_dt=0.02,
    artifacts={"policy.onnx": "export/policy.onnx"},
    checkpoint=artifact_record("checkpoints/model_200.pt"),
    references={"motion": artifact_record("clips/walk.npz", source={
        "repo_id": "owner/repository", "filename": "clips/walk.npz",
        "revision": "<pinned tag or full commit>",
    })},
    normalization={"kind": "embedded", "input": "raw"},
    backend="browser",
    runtime={"mjswan": "<tested version>", "mujoco_wasm": "<tested version>"},
)
write_deployment_manifest("export/policy.onnx", manifest)
# At playback construct current from the actual runtime configuration/references:
validate_deployment_manifest(manifest, current=current, artifact_root="export")
```

Observation/action lists are ordered: changing their order must fail even if the width stays the same. The CPU
env helper records spaces, ordered obs keys and actuator names automatically. Units, history and action mapping
remain null because a generic env cannot safely infer them. Supply complete metadata before treating a manifest as
a reproducible deployment. `artifact_record` rejects default HF branches; use a pinned tag/commit and, when known,
`resolved_commit`. It performs no download. Keep checkpoints on Hugging Face, never commit them to git.

The ONNX CLI can attach a sidecar without changing existing export calls:

```bash
python -m myosuite.utils.export_onnx export --framework rslrl \
  --checkpoint model_200.pt --obs-dim 9 --act-dim 6 --output export/policy.onnx \
  --env myoElbowPose1D6MFixed-v0
python -m myosuite.utils.export_onnx verify --onnx export/policy.onnx \
  --env myoElbowPose1D6MFixed-v0
```

Use `--deployment-metadata metadata.json` with `interface`, `normalization`, `references` and optional
`checkpoint_source` and `runtime` fields to record details the env cannot infer. Reference entries are `artifact_record` outputs.
For HF checkpoints download at a pinned revision first and export the local path; provenance mode rejects `hf://`
resolution through an unpinned default. Directory checkpoints get a sorted per-file content digest.

## Load a policy

`load_policy` and ONNX CPU verification validate new manifests before deserializing/inferencing. Automatic validation
authenticates frozen normalization through the bytes of the policy and of the SB3 statistics file; custom references/I/O
require `current_deployment` built from the real configuration. Runtime backend and optional dependency differences are
recorded but are not themselves incompatibilities: CPU, GPU and browser differ. Override only reviewed differences with
`allow_provenance_mismatch=True` (`verify --allow-provenance-mismatch`); every difference produces a warning.

Without a recorded `deployment`, there is nothing to validate, with one exception: `load_policy` compares the body of a
scaled env with the `subject` in `manifest.json`. A policy without this record counts as trained on the nominal body. If
the bodies differ or cannot be compared, `load_policy` warns, and with `strict=True` it raises an error.
`allow_provenance_mismatch=True` turns this error into a warning.

### Model check

`load_policy` compares the exact model hash of your env with the recorded one. Load the policy into a new env, before
its first `env.reset()`, because a reset can change the model.

With another MuJoCo version or platform, the same model usually has another hash. `load_policy` then builds a new env of
the recorded `env_id` and compares your env with it. If the two models agree, it accepts the model with a warning. If
they differ, it raises an error. The other recorded fields and files must agree as well.

In the following cases, the env id may name another model. `load_policy` then builds no new env, and it accepts only the
recorded MuJoCo version and hash:

- The MyoSuite release (`major.minor`), the `myo_sim` version or the `musclemimic_models` release that MyoSuite builds
  is not the recorded one. `manifest.json` names the versions of the recording.
- `manifest.json` has `model_from_env_id: false`. `write_manifest` records `false` if a new env of that id has another
  model. Possible reasons are a reset, a wrapper, a task argument, an edit or a `deployment` that another installation
  recorded. After a reset or with such a `deployment`, write the manifest again from a new env. `write_manifest` also
  records `false` for every scaled body and for every task that is registered outside MyoSuite. It warns in all these
  cases except for scaled bodies. A manifest without this field counts as `true` if it has no `subject` (the record of a
  scaled body).
- The policy has a sidecar, for example `policy.onnx.manifest.json` from the ONNX export. A sidecar names no env id.

If `load_policy` refuses a policy in one of these cases, a new env does not help. Review the difference and pass
`allow_provenance_mismatch=True`. The same applies to the following cases:

- The policy was recorded in a hand env with your MuJoCo version and platform, but on another type of CPU.
- The policy was recorded in another env, for example in `myoLegWalk-v0`, and your env is its sarcopenia variant
  `myoSarcLegWalk-v0`.
- The env draws its terrain when it is built (`myoChallengeChaseTagP2-v0`), so each new env has another model.
- The policy was recorded with MuJoCo 3, and you use MuJoCo 4.1 or newer, which has two more physics options.
