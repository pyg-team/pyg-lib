---
name: release-pyg-lib
description: Prepare, publish, or follow up on a pyg-lib release. Use for release readiness checks, finalizing the changelog, cutting a release branch from main, publishing on GitHub and data.pyg.org, or starting the next development cycle.
---

# Release pyg-lib

## Prepare the release

1. Fetch the target branch and tags. Use `main` for a new release series and the existing `release/X.Y` branch for a patch on that series. Compare the previous release tag and nearby commits with the version in `setup.py`, `pyg_lib/__init__.py`, and `CMakeLists.txt`. Align these files with the intended release version if needed.
1. Use [support-new-pytorch](../support-new-pytorch/SKILL.md) to check upstream wheels against pyg-lib's release matrices. For a release from `main`, check the latest stable PyTorch release, including CPU and all published CUDA variants across the platforms, architectures, and Python versions pyg-lib supports. For a maintenance release, check the combinations intended for that series. Check patch aliases in both index generators for supported PyTorch versions. Resolve or report gaps and verify that any required Linux CUDA images exist in GHCR.
1. In [CHANGELOG.md](../../../CHANGELOG.md), replace `## [Unreleased]` with `## [X.Y.Z] - YYYY-MM-DD` using the planned release date. If the maintenance branch lacks an `Unreleased` entry, add the dated section using the changes since the previous tag in that series. Preserve entries and PR links and remove empty `###` sections from the new release entry.
1. Put the preparation changes in a PR into the target branch when a PR is requested. The 0.8.0 and 0.9.0 prep PRs into `main` are examples of changelog-only changes when version and wheel support are already in place. Verify the PR checks and find a passing full wheel run for the code going into the release. [0.8.0 prep](https://github.com/pyg-team/pyg-lib/pull/704) · [0.9.0 prep](https://github.com/pyg-team/pyg-lib/pull/721)

For prep-only requests, hand off the verified changes or prep PR. A draft GitHub release, a release branch, tags, and publication are separate actions to take when requested.

## Cut the release branch

For a new series, fetch `origin/main` after the prep PR merges and create `release/X.Y` from the merged release commit. For a patch, use the merged prep commit on `release/X.Y`. If an existing branch differs from the prepared release, fast-forward it when possible or sync it through the branch's PR process. Verify the resulting tree, confirm the changelog date, and record the exact release branch commit.

## Publish the release

1. Verify that the remote release ref points to the recorded commit. Dispatch [Release Wheels](../../../.github/workflows/release.yml) from that ref with `release-type` set to `final`. This workflow uploads wheels to `data.pyg.org` as jobs succeed. Wait for the full matrix to pass and confirm the run used the intended commit.
1. Dispatch [Upload Index](../../../.github/workflows/_upload_index.yml) with `release-type` set to `final` from `main` once it has the intended aliases. The workflow rebuilds the shared final index, so if another ref is needed, verify it has the current alias rules as well as the intended aliases. Verify the expected `torch-<version>+<variant>.html` pages list the new pyg-lib version for each matrix platform and architecture, and check that supported patch aliases link to their base-version wheels.
1. Use the tag format `X.Y.Z` and the exact release commit for the GitHub release. Write the notes from the finalized changelog and the release branch's README support matrix. Include the installation command for the new version and verify the GitHub release and tag after publication. If the user requests a draft, save it with the target commit and leave publication and tag creation for the publish step.

## Start the next development cycle

After cutting the branch for a new release series, start any requested development-cycle changes from current `main` and open a separate PR into `main`. If `Unreleased` is missing, add it above the dated release entry with all six empty subsections in this order.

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
