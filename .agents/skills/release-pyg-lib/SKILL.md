---
name: release-pyg-lib
description: Prepare, publish, or follow up on a pyg-lib release. Use for release readiness checks, finalizing the changelog, cutting a release branch from main, publishing on GitHub and data.pyg.org, or starting the next development cycle.
---

# Release pyg-lib

For an end-to-end release, carry the work through the post-release PR and obtain the maintainer's approval at the publication step. For a request limited to one stage, complete that stage and its verification.

## Prepare the release

1. Fetch the target branch and tags. Use `main` for a new release series and the existing `release/X.Y` branch for a patch on that series. Compare the previous release tag and nearby commits with the version in `setup.py`, `pyg_lib/__init__.py`, and `CMakeLists.txt`. Align these files with the intended release version if needed.
1. Use [support-new-pytorch](../support-new-pytorch/SKILL.md) to check upstream wheels against pyg-lib's release matrices. For a release from `main`, check the latest stable PyTorch release, including CPU and all published CUDA variants across the platforms, architectures, and Python versions pyg-lib supports. For a maintenance release, check the combinations intended for that series. Check patch aliases in both index generators for supported PyTorch versions. Resolve or report gaps and verify that any required Linux CUDA images exist in GHCR.
1. In [CHANGELOG.md](../../../CHANGELOG.md), replace `## [Unreleased]` with `## [X.Y.Z] - YYYY-MM-DD` using the planned release date. If the maintenance branch lacks an `Unreleased` entry, add the dated section using the changes since the previous tag in that series. Preserve entries and PR links and remove empty `###` sections from the new release entry.
1. Open or update a prep PR into the target branch, unless the maintainer requests local-only preparation. The 0.8.0 and 0.9.0 prep PRs into `main` are examples of changelog-only changes when version and wheel support are already in place. Verify the PR checks and find a passing full wheel run for the code going into the release. [0.8.0 prep](https://github.com/pyg-team/pyg-lib/pull/704) · [0.9.0 prep](https://github.com/pyg-team/pyg-lib/pull/721)

## Cut the release branch

For a new series, fetch `origin/main` after the prep PR merges and create `release/X.Y` from the merged release commit. For a patch, use the merged prep commit on `release/X.Y`. If an existing branch differs from the prepared release, fast-forward it when possible or sync it through the branch's PR process. Verify the resulting tree, confirm the changelog date, and record the exact release branch commit.

## Publish the release

1. Verify that the remote release ref points to the recorded commit. For a full release, create or verify tag `X.Y.Z` at that commit. Dispatch [Release Wheels](../../../.github/workflows/release.yml) from the release branch with `release-type` set to `final`. This workflow uploads wheels to `data.pyg.org` as jobs succeed. Wait for the full matrix to pass and confirm the run used the intended commit.
1. Prepare or reuse a GitHub release draft for the exact release commit. Follow the format of the previous published GitHub release. Use the finalized changelog and the release branch's README for the changes, installation command, and supported wheel combinations. Include the comparison with the previous tag.
1. Obtain explicit maintainer approval before updating the final index on `data.pyg.org` or publishing the GitHub Release. Ask for both actions together when both are planned. An explicit instruction approving an action for the current release counts as approval for that action.
1. With approval, dispatch [Upload Index](../../../.github/workflows/_upload_index.yml) with `release-type` set to `final` from `main` with the intended aliases. The workflow rebuilds the shared final index, so if another ref is needed, verify it has the current alias rules as well as the intended aliases. Verify the expected `torch-<version>+<variant>.html` pages list the new pyg-lib version for each matrix platform and architecture, and check that supported patch aliases link to their base-version wheels.
1. After verifying the public index, publish the approved GitHub Release and confirm it points to the tag and recorded commit. Include the post-release PR in an end-to-end release for a new series.

## Start the next development cycle

After publishing a new release series, open or update a separate post-release PR into `main` as part of an end-to-end release. A request for post-release chores can be handled once the release branch is cut. Start from current `main`. If `Unreleased` is missing, add it above the dated release entry with all six empty subsections in this order.

```markdown
## [Unreleased]

### Added

### Changed

### Deprecated

### Removed

### Fixed

### Security
```

Use the next minor version after the released series unless the maintainer specifies another version. Update `__version__` in `setup.py` and `pyg_lib/__init__.py`, and `PYG_VERSION` in `CMakeLists.txt`. Use plain `X.Y.Z` in source. The nightly wheel workflows append `.devYYYYMMDD` during the build. Verify all three versions agree and the dated changelog entries are preserved. [After 0.7.0](https://github.com/pyg-team/pyg-lib/pull/677) · [After 0.8.0](https://github.com/pyg-team/pyg-lib/pull/705) · [After 0.9.0](https://github.com/pyg-team/pyg-lib/pull/722)

pyg-lib maintains a six-version PyTorch window, covering roughly a year on PyTorch's two-month release cadence. After publishing a new minor pyg-lib release that ships six PyTorch minor versions, drop the oldest of those six from `main` in the post-release PR. This leaves room for the next PyTorch version. If that oldest version is already absent from `main`, the rotation is complete. Use the matrix, README, and changelog steps in [support-new-pytorch](../support-new-pytorch/SKILL.md#stage-5-drop-an-old-pytorch-version) and preserve the release branch, published wheels, and patch aliases.
