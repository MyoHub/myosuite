# Shared training infrastructure (`training/common`, `myosuite-training`)

Small, independently installable package with the code that several training methods
would otherwise copy: the vector-environment adapter, the replay buffer, seeded CPU
evaluation, ONNX/manifest export and the PPO reference arm of the benchmark. It follows
the scope proposed in [#953](https://github.com/MyoHub/myosuite/issues/953): no base
trainer, no plugin registry and no compulsory training loop. Methods keep their own
losses, networks, CLIs and dependencies.

Dependencies point one way: `training/<method>` → `myosuite-training` → `myosuite`.
MyoSuite never imports this package, and this package never imports a method.

| Module | Contents | Needs |
| :--- | :--- | :--- |
| `adapters.py` | `VecEnvAdapter`: `(num_envs, num_obs)` tensors over `myosuite.make_env` for `backend="cpu"` (sync or async) and `"mjlab"`; pre-reset `terminal_obs` (a separate tensor whenever an environment was reset), `time_outs = truncated & ~terminated`, `[-1, 1]` policy actions mapped onto each env's action bounds | `torch` |
| `buffer.py` | `SimpleReplayBuffer` (per-env circular, n-step returns that stop at terminations and bootstrap time-outs from the true final observation), `bootstrap_discount` for their critic targets, and `EmpiricalNormalization` | `torch` |
| `evaluation.py` | `evaluate_policy_cpu`, on top of `myosuite.utils.policy_utils.score_policy` (also used by `scripts/train_sb3.py`): seeded deterministic CPU episodes, final-step and any-step success, `myoMimic-v0` clip tracking | — |
| `artifacts.py` | `DeterministicPolicy`, `export_onnx_bundle` (normalizer and action bounds folded in, native checkpoint embedded, parity-checked), `write_run_manifests` | `torch`, `onnx` for export |
| `training_state.py` | `optimizer_step` (gradient clipping, AMP scaler) and `save_training_state` / `load_training_state` for `--resume`, which refuses changed learning settings (`resume_settings`); the replay buffer is not saved | `torch` |
| `overlap.py` | `OverlappedUpdates`: runs the updates in a second thread, on a second CUDA stream, while the environments step (`--overlap` of the TD3 and SAC trainers); `use_overlap` says when that applies | `torch`, CUDA |
| `benchmark.py` | `run_ppo_baseline` (CPU: SB3 PPO as `scripts/train_sb3.py --algo ppo`; GPU: RSL-RL through `scripts/train_mjlab.py` with the registered runner), `run_method_arm` (the same command line and budget for a method's own runs), `results_table`, `FOUR_BENCHMARK_TASKS` | `rl` / `mjlab` extras; `run_method_arm`: `tyro` |

`import myosuite_training` loads no torch; submodules are imported on first use.

The adapter copies `terminal_obs` before resetting finished `mjlab` environments and
requires mjlab>=1.6, and `artifacts.py` takes any deterministic actor module.
Evaluation seeds every episode, and a seeded reset fully determines it (also for the
adaptive starts of `myoMimic-v0`), so starts don't depend on the evaluated policy.

## Attribution

`SimpleReplayBuffer` and `EmpiricalNormalization` in `buffer.py` are adapted from
FastTD3 (Younggyo Seo, Carmelo Sferrazza, Haoran Geng, Michal Nauman, Zhao-Heng Yin,
Pieter Abbeel, *FastTD3: Simple, Fast, and Capable Reinforcement Learning for Humanoid
Control*, 2025, [arXiv:2505.22642](https://arxiv.org/abs/2505.22642),
[younggyoseo/FastTD3](https://github.com/younggyoseo/FastTD3)) and
[LeanRL](https://github.com/pytorch-labs/LeanRL), both MIT. The file also keeps the
FastDSAC copyright line (Xue, Wang et al., *FastDSAC*,
2026, [arXiv:2603.12612](https://arxiv.org/abs/2603.12612),
[EIT-EAST-Lab/FastDSAC_official](https://github.com/EIT-EAST-Lab/FastDSAC_official),
MIT). The full notices are in [`LICENSE`](LICENSE); everything else is MyoSuite code
(Apache-2.0).

## Installation

`myosuite-training` is not on PyPI yet. In a checkout, install MyoSuite first, then
this package, then a method, all from the same commit:

```bash
pip install -e .                                   # MyoSuite checkout
pip install -e "training/common[torch,onnx,test]"
pip install -e "training/<method>[onnx]"           # a method that depends on it

# PPO reference arm of the benchmark
pip install -e "training/common[rl]"               # CPU (Stable-Baselines3)
pip install -e "training/common[mjlab]"            # GPU (mjlab / RSL-RL)
```

Without a checkout, install MyoSuite from PyPI and both packages from the tag of the same
release:

```bash
pip install "myosuite==3.2.0"
pip install "myosuite-training[torch] @ git+https://github.com/MyoHub/myosuite.git@v3.2.0#subdirectory=training/common"
pip install "myosuite-<method> @ git+https://github.com/MyoHub/myosuite.git@v3.2.0#subdirectory=training/<method>"
```

A development version needs MyoSuite from the same commit, because it can use APIs that no
release has: install `myosuite @ git+https://github.com/MyoHub/myosuite.git@<commit>` and
use the same `<commit>` in place of `v3.2.0`. `require_myosuite_apis()` checks the APIs before
a run starts.

`benchmark.py` loads `scripts/train_sb3.py` and `scripts/train_mjlab.py` from a MyoSuite
checkout: an editable install is found automatically; otherwise pass `--myosuite-root`
or set `MYOSUITE_ROOT`.

## Benchmark helpers

```bash
# PPO reference arm for one task, backend and seed
# (--backend cpu: --env-steps must be a multiple of PPO's 2048-step rollout)
myosuite-training-bench ppo --backend cpu --env-id myoElbowPose1D6MRandom-v0 \
    --seed 1 --env-steps 102400 --eval-every-steps 20480 --out-dir logs/bench
# Markdown table over <out-dir>/<backend>/<env-id>/<method>_s<seed>/summary.json
myosuite-training-bench table logs/bench
```

## Tests

```bash
pytest training/common/tests -m "not mjlab"   # CPU
pytest training/common/tests -m mjlab         # needs mjlab (GPU optional)
```
