# myosuite-ppo: MyoSuite's reference PPO trainers

The two trainers MyoSuite has always used, as a project of their own outside the `myosuite` package
(see [training-guidelines.md](../../docs/source/developer/training-guidelines.md)):

- `myosuite-ppo sb3 <env_id> ...` (`myosuite_ppo.sb3_train`): Stable-Baselines3 PPO, SAC or TD3 on the CPU env.
- `myosuite-ppo mjlab <env_id> ...` (`myosuite_ppo.mjlab_train`): RSL-RL PPO on the mjlab (MuJoCo Warp) twin, with
  the task's registered runner config (`myo_ppo_runner_cfg`) as defaults.

`scripts/train_sb3.py` and `scripts/train_mjlab.py` forward to these modules with the same arguments and defaults.
They are deprecated and stay until MyoSuite 4.0; in a source checkout they find `training/ppo` without installing it.

The SB3 helpers `OnnxCheckpointCallback` (`myosuite_ppo.sb3_callbacks`) and the all-env sweep helpers
(`myosuite_ppo.sb3_sweep`) are used from here. Until MyoSuite 4.0 they are defined once, in
`myosuite.utils.sb3_callbacks` and `myosuite.utils.sb3_sweep` (`myosuite` cannot import this project), and this
project re-exports the same objects; their names in `myosuite.utils` warn with a `DeprecationWarning`.

`mjlab_train` is adapted from `mjlab/scripts/train.py` of [mjlab](https://github.com/mujocolab/mjlab) (Apache-2.0):
the `TrainConfig` / `run_train` / `launch_training` structure, checkpoint resume and the torchrunx multi-GPU launch
come from it. MyoSuite added the MyoSuite twin registration, the `--feature` muscle-command flags, `--reward-scale`,
the deterministic success evaluation behind `--stop-on-success`, and the local-run lookup of
`myosuite.core.policies.checkpoint_utils.resume_checkpoint`.

## Install

From a MyoSuite checkout (this project imports `myosuite.core.policies`, so install MyoSuite from the same checkout
or branch first):

```bash
pip install -e ".[rl]"        # CPU / SB3; or ".[mjlab]" for the GPU trainer
pip install --no-deps -e training/ppo
```

Without a checkout:

```bash
pip install "myosuite[rl] @ git+https://github.com/MyoHub/myosuite.git@dev"
pip install --no-deps "git+https://github.com/MyoHub/myosuite.git@dev#subdirectory=training/ppo"
```

## Use

```bash
myosuite-ppo sb3 myoElbowPose1D6MRandom-v0 --timesteps 500000
myosuite-ppo sb3 myoLegWalk-v0 --algo sac --n-envs 4 --tensorboard logs/tb
myosuite-ppo mjlab myoElbowPose1D6MRandom-v0 --env.scene.num-envs 1024
myosuite-ppo mjlab myoElbowPose1D6MRandom-v0 --feature fatigue --agent.resume True

# The same, through the deprecated scripts
python scripts/train_sb3.py myoElbowPose1D6MRandom-v0 --timesteps 500000
python scripts/train_mjlab.py myoElbowPose1D6MRandom-v0 --env.scene.num-envs 1024
```

`myosuite-ppo sb3 --help` and `myosuite-ppo mjlab <env_id> --help` list the options.

## Tests

```bash
pytest training/ppo/tests
```

MyoSuite's CI runs these tests (Linux, Python 3.11, `cpu` group) on every push to `dev` and on pull requests that
change `training/`; such a pull request also runs the full MyoSuite suite, where
`myosuite/tests/test_train_sb3_script.py` and `test_train_mjlab.py` run the trainers through the scripts, and
`test_sb3_helpers_deprecation.py` checks that this project re-exports the SB3 helpers without a warning.
