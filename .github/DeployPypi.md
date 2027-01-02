# Publish MyoSuite to PyPI

The [MyoSuite PyPI Release workflow](workflows/pipy_release.yml) publishes the version committed on `main`. Choose the version in a pull request before dispatching the workflow.

## Prepare the release on dev

Finish the entry in the [changelog](../CHANGELOG.md). It starts with a summary for users: what they can do now, and for each breaking change what to do about it (**Migration**). The full list of changes follows under `### Details`. The workflow publishes the summary as the text of the GitHub Release, so links in it need the full address. In place of a date, link to the GitHub Release (`https://github.com/MyoHub/myosuite/releases/tag/v<version>`), which the workflow creates and dates. Set the version in [myosuite/version.py](../myosuite/version.py). Packaging and Sphinx read that file. For a minor release, the following command updates the version on your working branch. Run it once, then review the diff.

```bash
python .github/release_utils.py --release-type minor --update-version
```

Use `patch` or `major` for the corresponding increment. The published policies that record their compiled model need new manifests if `major.minor`, the `myo-sim` version or one of their models changed. Write them after the version change, and upload and tag them before the release (see **Manifests and releases** in [baseline_checkpoints.md](../docs/baseline_checkpoints.md)). Merge the reviewed changes into `dev`, then promote `dev` to `main` through the release pull request.

## Check the release commit

From a clean checkout of the release commit, run these commands at the repository root.

```bash
git fetch origin main
git rev-parse HEAD origin/main
python .github/release_utils.py --release-type current
```

The two commit IDs must match. Confirm that the last command prints the intended version and tag. `dev` may already contain newer changes; they are not part of the release.

## Publish and verify

In GitHub Actions, select **MyoSuite PyPI Release**, choose **Run workflow** and select `main`. The workflow takes no version input. It builds the distributions, checks the wheel and rechecks that `main` has not moved. It creates the tag on the release commit or reuses a tag pointing to that commit. A tag pointing elsewhere stops the release.

The workflow creates the GitHub Release with the summary from the changelog before publishing to PyPI. Check the publish job and the installation tests for the exact version on Linux, macOS and Windows before announcing the release.

## Optional installation check

Use a disposable environment. If a Conda environment named `test_myosuite` already exists, stop before running these commands. Run direct Python imports outside the source checkout. Confirm that Python and pip use the disposable environment. Stop on any error or version mismatch. A successful installation of the latest package alone does not verify the intended release.

```bash
conda create --name test_myosuite python=3.11
conda activate test_myosuite
pip install myosuite
python3 -c "import myosuite; print(f'MyoSuite version: {myosuite.__version__}')"
pip install pytest
mkdir smoke_tests
cp /path/to/checkout/myosuite/tests/{__init__,test_envs,test_myo}.py smoke_tests/
python3 -m pytest -o addopts= smoke_tests/test_myo.py
conda deactivate
conda remove --name test_myosuite --all
```
