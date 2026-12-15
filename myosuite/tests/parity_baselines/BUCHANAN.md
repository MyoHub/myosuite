# CPU replay of Buchanan excitation

The two finger tasks and Baoding P2 retain their original actions, episode RNG states, termination and truncation flags from [dbfe9892](https://github.com/MyoHub/myosuite/commit/dbfe9892cdaad23be77c19096b4de59ec3a4c26f). Each supplemental archive records the controls, observations and rewards for the same 100 finger steps or 200 Baoding steps. The archive stores a SHA256 digest of the source pickle.

## Numerical differences

NumPy's float32 `expm1` yields different controls across CPU math libraries. The largest difference was 1.19e-7. The Linux scalar and vector implementations differed on 117 of 500 finger controls and 1888 of 7800 Baoding controls. With MuJoCo 3.11.0, the first finger observation outside tolerance occurred at step 12 for Linux scalar arithmetic and at step 71 for vector arithmetic. Baoding first exceeded tolerance at step 20 on Linux and at step 19 on Windows. The original Baoding reference passed with vector arithmetic.

MuJoCo 3.11.0 also changed the compiled finger actuator length ranges by up to 1.81e-12 compared with 3.10.0. With identical vector controls, substituting the older ranges in a diagnostic run reduced the maximum observation error from 0.37749 to 7.63e-5. The reverse substitution reproduced the step 71 failure. Tests use the installed engine's compiled model.

## Reference selection

The test evaluates the Buchanan equation with the frozen float32 actions and the documented shape parameter of −2. It compares the complete control array to the stored controls before constructing the environment. An exact match selects the corresponding observations and rewards. The test then checks every control applied by the environment for exact equality. All other combinations use the original replay. The original observation and reward tolerances apply throughout.

## Reproduction

Each recording uses the CPU environments from dbfe9892, myo-sim 0.2.5, seed 42 and the MuJoCo version in its directory. The two engines are 3.11.0 and 3.14.0. The `glibc` and `svml` recordings use Ubuntu 24.04, Python 3.11.18 and NumPy 2.4.6. The `ucrt` recordings use Windows x86_64, Python 3.12.13 and NumPy 2.5.5.

The `glibc` recordings use glibc 2.39. The `glibc243` recordings use the same Python and NumPy versions with Ubuntu's glibc 2.43. The scalar results differ on 70 of 500 finger controls and 897 of 7800 Baoding controls. With glibc 2.43, the historical replay first exceeded tolerance at step 12 for both finger tasks and step 21 for Baoding. Both scalar profiles require a NumPy build and CPU configuration that use the scalar implementation of `expm1`. Verify the complete control array when reproducing either recording.

The `darwin` recordings use macOS 26 on Apple Silicon, Python 3.11.9, NumPy 2.4.6 and MuJoCo 3.11.0. Two [independent runs of the historical code](https://github.com/MyoHub/myosuite/actions/runs/49642600509/attempts/2) produced identical files. The scalar controls differ from glibc 2.43 on one of 500 values for each finger task and 30 of 7800 for Baoding. The test identifies this profile from the control values alone.

The `svml` recordings used software emulation of NumPy's X86_V4 float32 `expm1`. The same control sequence reproduced all 400 historical observations exactly on Linux with MuJoCo 3.8.1, 3.9.0 and 3.10.0. [Native verification](https://github.com/MyoHub/myosuite/actions/runs/49651342128) on Intel Xeon 6975P-C and 6973P-C processors reproduced every field in all four finger archives exactly. Both processors reported X86_V4 support. All 16 tests passed with each MuJoCo version on both processors. Baoding used its original replay.

Place a checkout of dbfe9892 in `../capture` relative to the proposed checkout. Copy the updated `scripts/generate_parity_baselines.py` into the same location in that historical checkout. Run the commands below from the proposed checkout. The generator loads the historical environments and checks every action, episode RNG state and flag against the original pickle.

This example uses Linux scalar arithmetic and MuJoCo 3.11.0. Select the corresponding profile and engine for each recording.

```sh
python ../capture/scripts/generate_parity_baselines.py --env-id myoFingerPoseFixed-v0 --record-controls --output-dir replay
python - <<'PY'
from pathlib import Path
import numpy as np

name = "myoFingerPoseFixed-v0.npz"
reference = Path("myosuite/tests/parity_baselines/mujoco-3.11.0/glibc") / name
with np.load(Path("replay") / name) as actual, np.load(reference) as expected:
    assert set(actual.files) == set(expected.files)
    for key in expected.files:
        np.testing.assert_array_equal(actual[key], expected[key], err_msg=key)
PY
python -m pytest -q myosuite/tests/test_parity.py
```
