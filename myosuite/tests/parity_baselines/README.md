# Frozen CPU rollouts

The ten files in this directory remain the historical references. MuJoCo 3.16.x and 3.17.x use separate recordings for four tasks. Patch releases replay the recording from the first release of their minor series. Each engine uses the historical files for the other six tasks. Other versions use the historical set. A missing recording for a selected engine fails the test.

MuJoCo 3.16 [corrected tendon wrapping](https://github.com/google-deepmind/mujoco/commit/3bc4b769a) and [removed double counting of height field margins](https://github.com/google-deepmind/mujoco/commit/8626d3c35eceb8b36dbc5182852b25ffde7a6465). MuJoCo 3.17 [changed contacts for positive margins](https://github.com/google-deepmind/mujoco/commit/e15ecd842). These changes affect the simulated trajectories and some episode endings.

| Environment | First difference outside the historical tolerances on 3.16.0 | First difference on 3.17.0 |
| --- | ---: | ---: |
| myoChallengeBaodingP2-v1 | 94 | 34 |
| myoChallengeRelocateP1-v0 | 4 | 4 |
| myoHandReorient8-v0 | 106 | 42 |
| myoLegRoughTerrainWalk-v0 | 1 | 1 |

Step indices start at zero. Both sets use 200 steps and seed 42 on [MyoSuite b624d6d](https://github.com/MyoHub/myosuite/commit/b624d6d923b60bb4200a0d6132667bf94eaa44e0) with myo-sim 0.2.5, NumPy 2.5.5 and CPython 3.12.13 on Windows x86_64. The actions and sequence of random states for the episodes match the original files. Each recording resets after its own termination or truncation. For example, rough terrain walking starts its second episode at step 30 on both newer engines. The historical recording starts it at step 29.

The [3.16.0 job](https://github.com/MyoHub/myosuite/actions/runs/49495382880/job/152371971455) and [3.17.0 job](https://github.com/MyoHub/myosuite/actions/runs/49495382880/job/152371971456) each passed all ten replays and eight input checks on Ubuntu. Both used CPython 3.12.16, myo-sim 0.2.5, Gymnasium 1.4.0, NumPy 2.5.5, SciPy 1.18.1 and pytest 9.2.0.

## Reproduction

Run these commands in a fresh environment from the repository root. Repeat with `mujoco==3.16.0`. Use a separate output directory for each engine when comparing files.

```sh
python -m pip install -e . "mujoco==3.17.0" pytest
python -m pytest -v myosuite/tests/test_parity.py
python scripts/generate_parity_baselines.py --env-id myoLegRoughTerrainWalk-v0 --output-dir replay-3.17.0
```

For an approved change to a specific task, omitting `--output-dir` writes to the path selected by the installed engine. Review changes to episode boundaries and the physical cause of any difference before replacing a reference.
