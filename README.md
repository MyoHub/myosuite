<!-- =================================================
# Copyright (c) MyoSuite Authors
================================================= -->
<img src="https://raw.githubusercontent.com/MyoHub/myosuite/main/docs/source/images/Full%20Color%20Horizontal%20wider.png" width=800>

[![Support Ukraine](https://img.shields.io/badge/Support-Ukraine-FFD500?style=flat&labelColor=005BBB)](https://opensource.facebook.com/support-ukraine)
[![PyPI](https://img.shields.io/pypi/v/myosuite)](https://pypi.org/project/MyoSuite/)
[![Documentation Status](https://img.shields.io/readthedocs/myosuite/latest)](https://myosuite.readthedocs.io/en/latest/)
![PyPI - License](https://img.shields.io/pypi/l/myosuite)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/myohub/myosuite/blob/main/docs/CONTRIBUTING.md)
[![Downloads](https://static.pepy.tech/badge/myosuite)](https://pepy.tech/project/myosuite)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MyoHub/myosuite/blob/main/tutorials/1.1_Get_Started.ipynb)
[![Slack](https://img.shields.io/badge/Slack-4A154B?style=for-the-badge&logo=slack&logoColor=white)](https://join.slack.com/t/myosuite/shared_invite/zt-1zkpw2zzk-NhVhVlSDxhoMHbzROD8gMA)
[![Twitter Follow](https://img.shields.io/twitter/follow/MyoSuite?style=social)](https://twitter.com/MyoSuite)

**MyoSuite** is a collection of musculoskeletal environments and tasks simulated with the [MuJoCo](http://www.mujoco.org/) physics engine. It serves researchers and practitioners across biomechanics, neuroscience, machine learning, sports medicine, and physical rehabilitation.

[Documentation](https://myosuite.readthedocs.io/en/latest/) · [Tutorials](https://github.com/MyoHub/myosuite/tree/dev/tutorials) · [Task list](https://myosuite.readthedocs.io/en/latest/environments.html)

<img width="1240" alt="MyoSuite tasks" src="https://raw.githubusercontent.com/MyoHub/myosuite/main/docs/source/images/MyoSuiteHeader.png">


## Run your first simulation

Install the published release with Python 3.11 or 3.12. This example needs no GPU or display.

```bash
python -m pip install myosuite "mjviser<0.0.17"
```

For MyoSuite 3.1.0, use a fresh environment. The `mjviser` limit keeps MuJoCo 4 from overwriting the MuJoCo 3 installation. The development branch already includes this constraint.

Take one step with a six-muscle elbow model and print the observation shape and reward.

```python
from myosuite import make_env

env = make_env("myoElbowPose1D6MRandom-v0")
try:
    obs, info = env.reset(seed=0)
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    print("Observation shape", obs.shape, "Reward", reward)
finally:
    env.close()
```

`info["obs_dict"]` and `info["rwd_dict"]` break down the observation and reward every step.

## Start here

| I am a…                    | Start here                                                   |
| --------------------------- | ------------------------------------------------------------ |
| **ML / RL**           | [ML guide](docs/source/quickstart_ml.rst)                     |
| **Biomechanics**      | [Biomechanics guide](docs/source/quickstart_biomechanics.rst) |
| **Neuroscience**      | [Neuroscience guide](docs/source/quickstart_neuroscience.rst) |
| **Rehab / sports**    | [Rehab guide](docs/source/quickstart_rehabilitation.rst)      |
| **Changing the code** | [Developer getting started](docs/source/developer/getting-started.md)     |


## Environments

Explore tasks from single-joint control to full-body competition. Each example below is a starting point. Fixed and random targets, competition phases and muscle conditions can have separate environment IDs.

| What to explore | Tasks | Try this ID |
| --- | --- | --- |
| [Finger and elbow control](https://myosuite.readthedocs.io/en/latest/environments.html#myofinger-4-dof-56-muscles) | Reach a target, match a pose, compare muscle and motor control | `myoFingerReachRandom-v0` |
| [Assistive devices](https://myosuite.readthedocs.io/en/latest/environments.html#myoelbow-1-dof-6-muscles) | Control the elbow or torso with an exoskeleton | `myoElbowPose1D6MExoRandom-v0` |
| [Hand dexterity](https://myosuite.readthedocs.io/en/latest/environments.html#myohand-23-dof-39-muscles) | Turn a key, twirl a pen, hold or reorient an object | `myoHandKeyTurnRandom-v0` |
| [Arm and bimanual manipulation](docs/source/environments.rst) | Reach, relocate an object, coordinate two hands | `myoChallengeBimanual-v0` |
| [Locomotion](https://myosuite.readthedocs.io/en/latest/environments.html#myoleg-14-joints-plus-the-6-dof-free-root-20-dof-80-muscles) | Stand, walk over rough terrain, run with a prosthesis | `myoChallengeOslRunRandom-v0` |
| [MyoChallenge](docs/source/challenge-doc.rst) | Rotate Baoding balls, reorient a die, play Chase Tag, soccer or table tennis | `myoChallengeChaseTagP2-v0` |
| [Full-body control](https://myosuite.readthedocs.io/en/latest/environments.html#full-body-and-musclemimic) | Follow a direction or navigate between waypoints | `myoFullBodyWaypoint-v0` |
| [Motion imitation](docs/source/tutorials.rst) | Track full-body and bimanual reference motions | `myoMimicFullbody-v0` |
| [Muscle conditions](docs/source/quickstart_neuroscience.rst) | Compare fatigue, sarcopenia and reafferentation with a baseline | `myoFatiElbowPose1D6MRandom-v0` |

**Browse your installation.** Print the number of registered IDs per suite and search for a task. Replace `"hand"` with `"walk"`, `"challenge"` or an empty string to list every ID.

```python
from myosuite import register_all_envs

suites = register_all_envs()
for name, ids in suites.items():
    print(name, len(ids))

query = "hand"
print(*sorted(i for i in suites["all"] if query in i.lower()), sep="\n")
```

[Environment reference](https://myosuite.readthedocs.io/en/latest/environments.html) · [GPU coverage](https://myosuite.readthedocs.io/en/latest/environments.html#gpu-mjlab-coverage) · [Tutorials](https://github.com/MyoHub/myosuite/tree/dev/tutorials)

## Install from source

Python 3.11+ is recommended (Python 3.10–3.14 is supported; the GPU `[mjlab]` extra needs Python ≤3.13). macOS requires Apple Silicon and a native ARM64 Python interpreter.

Use the development branch for the scripts and examples below.

```bash
git clone --branch dev https://github.com/MyoHub/myosuite.git
cd myosuite
pip install -e ".[rl]"          # CPU training (Stable-Baselines3)
# uv pip install -e ".[mjlab]" --torch-backend=auto   # GPU (NVIDIA, Linux or Windows), picks the torch
                                 # build for your driver; with pip see docs/source/install.rst
```

Or: `uv sync -p 3.11 --extra rl`, then activate `.venv` or prefix commands with `uv run`.

Verify (replace "onscreen" with "offscreen" when running on a remote, headless machine):

```bash
python -c "import myosuite; print(len(myosuite.myosuite_env_suite), 'envs')"
python -m myosuite.utils.examine_env --env_name myoElbowPose1D6MRandom-v0 --render onscreen
# macOS viewer: mjpython -m myosuite.utils.examine_env --env_name myoElbowPose1D6MRandom-v0 --render onscreen
```

Run these from a directory that does not directly contain a folder named `myosuite` (for example not the parent of your clone); otherwise Python imports that folder as a namespace package and fails with `cannot import name ... from 'myosuite' (unknown location)`.


## Train a policy

Train on CPU with the `[rl]` extra installed from source:

```python
from stable_baselines3 import PPO
from myosuite import make_env

env = make_env("myoElbowPose1D6MRandom-v0")
model = PPO("MlpPolicy", env, device="cpu")
model.learn(total_timesteps=100_000)
env.close()
```

Or use the ready-made script (PPO, SAC or TD3; saves the model and scores the policy at the end):

```bash
python scripts/train_sb3.py myoElbowPose1D6MRandom-v0 --timesteps 500000
```

Train on GPU with `[mjlab]` (same `env_id`, mjlab / RSL-RL):

```bash
python scripts/train_mjlab.py myoElbowPose1D6MRandom-v0 --env.scene.num-envs 1024
```

No step count is needed: it runs the task's default number of PPO iterations (`--agent.max-iterations`, 1000 unless the task sets another) and stops early once the deterministic policy reaches 95% success (`--stop-on-success False` turns that off).

The same call builds either backend, and an `EnvConfig` overrides the registered defaults (episode length, control step,
muscle-command features such as motor noise and fatigue) for both:

```python
from myosuite import make_env
from myosuite.core.config import EnvConfig
from myosuite.envs.wrappers import FatigueWrapper, MotorNoiseWrapper

env_cpu = make_env("myoElbowPose1D6MRandom-v0")                               # CPU, registered defaults
env_gpu = make_env("myoElbowPose1D6MRandom-v0", backend="mjlab", num_envs=1024)  # GPU twin (needs the mjlab extra)

cfg = EnvConfig(
    "myoElbowPose1D6MRandom-v0",
    max_episode_steps=300,
    features=((MotorNoiseWrapper, {"motor_noise": {"constant_std": 0.05}}), FatigueWrapper),
)
env_cpu = make_env(cfg)                               # CPU with noise and fatigue
env_gpu = make_env(cfg, backend="mjlab", num_envs=1024)  # the same on the GPU
```

Muscle-condition variants of an env are separate ids with a prefix: `myoSarcElbowPose1D6MRandom-v0` (sarcopenia), `myoFatiElbowPose1D6MRandom-v0` (fatigue), `myoReafHandPoseRandom-v0` (reafferentation). Each is the base env registered with the matching wrapper; to use these features (noise, fatigue, ...) on any env, or to register your own variant, see the [neuroscience guide](docs/source/quickstart_neuroscience.rst) (examples) and the [cross-backend contract](docs/source/developer/cross-backend-contract.md#muscle-command-features-wrappers) (how features are registered and which envs and backends support them).



### Backends

| Backend | Use | Build an env in Python | Train |
| --- | --- | --- | --- |
| **CPU** (Gymnasium) | playback, debug, SB3 | `make_env(env_id)` | `scripts/train_sb3.py <env_id>` (PPO, SAC or TD3) |
| **mjlab** (MuJoCo Warp) | parallel GPU training | `make_env(env_id, backend="mjlab", num_envs=...)` | `scripts/train_mjlab.py <env_id>` |

The mjlab backend needs `pip install -e ".[mjlab]"`. `make_env` only builds the env (to step it, evaluate a policy or write your own training loop); `scripts/train_sb3.py` (CPU) and `scripts/train_mjlab.py` (GPU) are the ready-made training scripts.

A task’s CPU and mjlab halves share one `env_id` (see [cross-backend contract](docs/source/developer/cross-backend-contract.md)). `make_env(EnvConfig(env_id, backend=..., features=...))` builds either half with the same episode length, control step and muscle-command features. An MJX (JAX) path also exists; it is **experimental** and not the supported training route.


## Tutorials

All notebooks are listed, with what each needs, in the [tutorial index](tutorials/README.md).

Start with [1.1 Get Started](tutorials/1.1_Get_Started.ipynb), then [2.1 Train SB3 Policy](tutorials/2.1_Train_SB3_Policy.ipynb) (CPU).

GPU walk-through: [2.2 Train MjLab Policy](tutorials/2.2_Train_MjLab_Policy.ipynb).

Full-body MuscleMimic: [5.1 Load Policy](tutorials/5.1_Fullbody_Load_Policy.ipynb) (playback) and [5.3 Train with mjlab](tutorials/5.3_Fullbody_Train_MjLab_Policy.ipynb); background, data and checkpoints in the [MuscleMimic README](myosuite/integrations/musclemimic/README.md).


<details> <summary><strong><big>What's new in MyoSuite 3</big></strong></summary>
MyoSuite 3 brings the whole suite to fast, scalable training while keeping the simple interface you know:

- **Much faster learning.** Train with thousands of environments in parallel on a single GPU, then replay the policy on the CPU.
- **One task, several backends.** The same `env_id` runs on your **CPU** through the standard [Gymnasium](https://gymnasium.farama.org/) interface (to explore, debug and replay policies, or to train with libraries such as Stable-Baselines3), on **mjlab** for massively parallel GPU training, and on an **experimental MJX** (JAX) path.
- **Muscle conditions as features.** Motor noise, fatigue, sarcopenia and reafferentation are wrappers, not env arguments. `make_env(EnvConfig(env_id, features=...))` applies them identically on the CPU env and the GPU twin, together with the episode length and control step ([cross-backend contract](docs/source/developer/cross-backend-contract.md)).
- **MuscleMimic support.** Run, evaluate and train full-body and bimanual **MuscleMimic** policies, with ready-to-use checkpoints and motion datasets.
- **Updated musculoskeletal models.** `myo-sim` moved from a moving `dev` branch to a pinned PyPI release with some model updates, including a torso/pelvis frame fix for the leg models ([myo_sim#132](https://github.com/MyoHub/myo_sim/pull/132)).
- **The complete MyoChallenge suite** as Gymnasium environments: Baoding, Bimanual, Chase Tag, Die Reorient, OSL Run, Relocate, Soccer and Table Tennis.
- **New tasks in a few lines.** Describe a task with a compact spec and reuse the shared observation, reward and model-building blocks instead of writing an environment class.
- **Some existing environments changed.** Observations are no longer clipped and are read after a fresh forward step (55 env ids), the `motorFinger*` envs have stronger motors, the Random finger-reach tasks now sample only targets the fingertip can reach, and several reset and seed behaviours were corrected. Policies trained with MyoSuite 2.x or earlier snapshots may need retraining; see [`CHANGELOG.md`](CHANGELOG.md) for the full list.
- **Ready to use.** Default trained policies on [Hugging Face](https://huggingface.co/myohub/myosuite-3-baselines) (see [`docs/baseline_checkpoints.md`](docs/baseline_checkpoints.md) for the full list and success rates) with evaluation videos, plus updated tutorials from the first rollout to GPU training and MuscleMimic. See the [changelog](CHANGELOG.md) for everything that changed since v2.12.
</details>

## License

[Apache License](LICENSE).

## Citation

If you use MyoSuite, please cite the MyoSuite paper:

```bibtex
@misc{MyoSuite2026,
  title        = {{MyoSuite} 3.0 -- A multimodal platform for efficient and scalable musculoskeletal motor control},
  author       = {Caggiano, Vittorio and Hodossy, Balint and Fischer, Florian and Wang, Cheryl and {MyoSuite Team}},
  year         = {2026},
  howpublished = {\url{https://github.com/myohub/myosuite}},
}
```
and 
```bibtex
@inproceedings{Caggiano2022MyoSuite,
  title     = {{MyoSuite} -- A contact-rich simulation suite for musculoskeletal motor control},
  author    = {Caggiano, Vittorio and Wang, Huawei and Durandau, Guillaume and Sartori, Massimo and Kumar, Vikash},
  booktitle = {Learning for Dynamics and Control (L4DC)},
  year      = {2022},
  doi       = {10.48550/ARXIV.2205.13600},
  url       = {https://arxiv.org/abs/2205.13600},
}
```

If you use the full-body MuscleMimic models, checkpoints, retargeted motions or tutorials 5.1-5.5, also cite:

```bibtex
@article{Li2026MuscleMimic,
  title   = {Towards Embodied AI with {MuscleMimic}: Unlocking full-body musculoskeletal motor learning at scale},
  author  = {Li, Chengkun and Wang, Cheryl and Ziliotto, Bianca and Simos, Merkourios and Kovecses, Jozsef and Durandau, Guillaume and Mathis, Alexander},
  journal = {arXiv preprint arXiv:2603.25544},
  year    = {2026},
}
```

The motion data behind MuscleMimic comes from [AMASS](https://amass.is.tue.mpg.de) (Mahmood et al., ICCV 2019), whose
KIT subset (Mandery et al., 2015, 2016) provides the locomotion clips, retargeted with GMR (Araújo et al., 2025). The
retargeted datasets are for non-commercial research under the AMASS license and ask you to cite AMASS and MuscleMimic.

Further papers use or build on MyoSuite: MyoSim (ICRA 2022), MyoDex (ICML 2023), SAR (RSS 2023), MyoChallenge 2022,
DEP-RL (ICLR 2023), Lattice (NeurIPS 2023), MyoInteract (DIS 2026, a GUI framework for prototyping
biomechanical HCI tasks on top of MyoSuite) and the Virtual Gait Lab for testing prosthetics with simulated
users (IEEE T-MRB 2026). The sources behind the models, the muscle fatigue model, the
controllers and the motion data are collected in [`docs/source/references.rst`](docs/source/references.rst) (page
*References* of the documentation); `CITATION.cff` holds the machine-readable citation.
