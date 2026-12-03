---
name: release-pyg-lib
description: Prepare, publish, or follow up on a pyg-lib release. Use for release readiness checks, finalizing the changelog, cutting a release branch from main, publishing on GitHub and data.pyg.org, or starting the next development cycle.
---

# Release pyg-lib

## Prepare the release

1. Fetch `origin/main` and tags. Compare the most recent published GitHub release with the commits around its tag and the current version in `setup.py`, `pyg_lib/__init__.py`, and `CMakeLists.txt`. The version is often set by the previous post-release PR. Align these files with the intended release version if needed.
1. Use [support-new-pytorch](../support-new-pytorch/SKILL.md) to check the latest stable PyTorch release against upstream wheels and pyg-lib's release matrices. Check CPU and all published CUDA variants across the platforms, architectures, and Python versions pyg-lib supports. Check patch aliases in both index generators for supported PyTorch versions. Resolve or report gaps and verify that any required Linux CUDA images exist in GHCR.
1. In [CHANGELOG.md](../../../CHANGELOG.md), replace `## [Unreleased]` with `## [X.Y.Z] - YYYY-MM-DD` using the planned release date. Keep the entries and PR links. Remove empty `###` sections from the new release entry. Confirm the date when publishing.
1. Put the preparation changes in a PR into `main` when a PR is requested. The 0.8.0 and 0.9.0 prep PRs are examples of changelog-only changes when version and wheel support are already in place. Verify the PR checks and find a passing full wheel run for the code going into the release. [0.8.0 prep](https://github.com/pyg-team/pyg-lib/pull/704) · [0.9.0 prep](https://github.com/pyg-team/pyg-lib/pull/721)

For prep-only requests, hand off the verified changes or prep PR. A draft GitHub release, a release branch, tags, and publication are separate actions to take when requested.

## Cut the release branch

After the preparation changes merge, fetch `origin/main` and create `release/X.Y` from the merged release commit. Use the existing branch for a patch release on that series. If the branch already exists, check its commit and tree against the intended release before proceeding. Record the exact commit that workflows and the GitHub release should use.

## Publish the release

1. Dispatch [Release Wheels](../../../.github/workflows/release.yml) from the release branch with `release-type` set to `final`. This workflow uploads wheels to `data.pyg.org` as jobs succeed. Wait for the full matrix to pass and confirm the run used the intended commit.
1. From the same release ref, dispatch [Upload Index](../../../.github/workflows/_upload_index.yml) with `release-type` set to `final`. The final wheel workflow requires this separate dispatch to expose the wheels in the public HTML indices. Verify the expected `torch-<version>+<variant>.html` pages list the new pyg-lib version for each matrix platform and check that supported patch aliases link to their base-version wheels.
1. Use the tag format `X.Y.Z` and the exact release commit for the GitHub release. Write the notes from the finalized changelog and the release branch's README support matrix. Include the installation command for the new version and verify the GitHub release and tag after publication. If the user requests a draft, save it with the target commit and leave publication and tag creation for the publish step.

## Start the next development cycle

After the release branch is cut, start any requested post-release chores from current `main` and open a separate PR into `main`. Add a fresh `Unreleased` entry above the dated release entry, with all six empty subsections in this order.

```markdown
## [Unreleased]

### Added

### Changed

### Deprecated

### Removed

### Fixed

### Security
```

For the next development version, update `__version__` in `setup.py` and `pyg_lib/__init__.py`, and `PYG_VERSION` in `CMakeLists.txt`. Recent post-release PRs advanced to the next minor version using plain `X.Y.0` in source. The nightly wheel workflows append `.devYYYYMMDD` during the build. Use the user's intended next version when specified. [After 0.7.0](https://github.com/pyg-team/pyg-lib/pull/677) · [After 0.8.0](https://github.com/pyg-team/pyg-lib/pull/705) · [After 0.9.0](https://github.com/pyg-team/pyg-lib/pull/722)
