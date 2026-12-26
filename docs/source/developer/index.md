# Developer Guide

Technical reference for building tasks, observation/reward/action terms, GPU backends, deployment bundles, and external training packages in MyoSuite.

> **Source-of-truth priority:** Code and tests → [AGENTS.md](https://github.com/MyoHub/myosuite/blob/dev/AGENTS.md) → this guide.

---

## 1. Onboarding, Architecture & Standards

| Page | Scope |
| :--- | :--- |
| [Getting Started](getting-started.md) | **New to the codebase — start here:** local environment setup, test suite, and contribution loop |
| [Repository Map](repository-map.md) | Package layout, subpackage boundaries, and where each class of change belongs |
| [Engineering Standards](engineering-standards.md) | Architectural invariants, quality gates, parity baselines, and new-environment checklist |
| [Library Usage](library-usage.md) | Approved runtime primitives and helpers — check before writing any wrapper or utility |
| [Canonical Model Scaling](scaling-migration.md) | Subject geometry and mass scaling with `myo_sim.scaling` (`make_env(..., scales=...)`) |

---

## 2. Environments, Terms & Cross-Backend Deployment

| Page | Scope |
| :--- | :--- |
| [Adding a New Task](adding-a-new-task.md) | Step-by-step worked example for registering a new task across CPU and GPU backends |
| [Writing Term Functions](writing-term-functions.md) | Authoring composable observation, reward, action, and termination term functions |
| [mjlab Design Guide](mjlab-design-guide.md) | Designing and verifying `mjlab` (`mujoco-warp`) GPU environment twins |
| [Cross-Backend Contract](cross-backend-contract.md) | Observation, action, reset, and ONNX parity contract across CPU, `mjlab`, MJX, and browser runtimes |
| [Deployment Manifests](deployment-manifests.md) | Recording physical model SHA-256, ordered I/O contracts, and pinned checkpoint provenance (`manifest.json` v2) |
| [Distribution-Matching Reward](distribution-matching-reward.md) | Reward for matching a movement-feature distribution across CPU and `mjlab` |

---

## 3. Training, Evaluation & Contributor Workflow

| Page | Scope |
| :--- | :--- |
| [Training Guidelines](training-guidelines.md) | Isolating `training/<method>/` packages, dependency boundaries, licensing, and the 4-task PPO benchmark |
| [myoSuperMimic Guide](https://github.com/MyoHub/myosuite/blob/dev/training/supermimic/README.md) | Training, evaluating, and fine-tuning full-body imitation policies with `myoSuperMimic` |
| [Agent Workflow](agent-workflow.md) | Step-by-step contributor and coding-agent workflow |
| [Maintenance Log](log.md) | Chronological log of architectural additions and contract changes on `dev` |

## Measuring installation and CPU performance

Build from a clean checkout. Use the same interpreter, machine and uv cache
state for comparisons. Record the commit SHA alongside the JSON because
development builds can share a version with a published release.

```bash
uv build --wheel --out-dir dist
python scripts/benchmark_install.py dist/myosuite-*.whl > baseline.json
uv run --extra dev pytest -m slow myosuite/tests/benchmarks/ --benchmark-only --benchmark-save=local
```

Use one wheel in `dist`. The script times one fresh installation including
dependency resolution, excluding wheel build and virtual environment creation.
It checks dependencies, reports wheel and unpacked test sizes in bytes, then
starts five Python processes. Each measures import, first construction plus
reset, and 2,000 CPU steps after 100 warm-up steps on
`myoElbowPose1D6MFixed-v0` with zero actions and episode resets. Use the
medians for comparisons and keep the raw samples. Use the pytest benchmarks
for backend comparisons. GPU runs require the matching extras and
`MYOSUITE_GPU_TESTS=1`.
