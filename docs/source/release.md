# Release process

This page is for CASTOR maintainers. A release is immutable from the package
index's perspective: validate the version and artifacts before publishing.

## One-time PyPI setup

Create a pending Trusted Publisher for project `castor-gw` on PyPI with:

- GitHub owner: `chayanchatterjee`
- repository: `castor`
- workflow: `release.yml`
- environment: `pypi`

Create a protected GitHub environment named `pypi`. Trusted publishing uses
GitHub OIDC and requires no stored PyPI password or API token.

## Prepare a release

1. Ensure `main` is clean and CI and Read the Docs are green.
2. Confirm the version agrees in `pyproject.toml`, `CITATION.cff`, and
   `CHANGELOG.md`.
3. Move release notes out of `Unreleased` and set the release date.
4. Build locally with `python -m build` and run `python -m twine check dist/*`.
5. Install the wheel in a clean environment appropriate for the target
   CPU/GPU platform and verify `castor-train --help` and `castor-eval --help`.

## Publish

On GitHub, draft a release with tag `v<version>` targeting `main`. Review the
generated notes and publish only after confirming the tag matches the package
version. Publishing triggers `.github/workflows/release.yml`, which:

1. validates the release tag against `pyproject.toml`;
2. builds and checks one wheel and one source distribution without installing
   runtime dependencies;
3. stores the exact distributions as a GitHub Actions artifact;
4. attaches them to the GitHub release;
5. publishes the same files to PyPI through the protected `pypi` environment
   and OIDC Trusted Publishing.

Pre-releases receive GitHub assets but are not uploaded to the production PyPI
index.

## Verify

After publishing, verify the GitHub release assets, PyPI metadata, and a clean
installation. Then check that Read the Docs built the tag and that the
`latest` documentation remains healthy.
