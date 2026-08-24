# Contributing to CASTOR

Thank you for your interest in contributing to CASTOR.

## Development setup

Create and activate a Python 3.10 or newer virtual environment, then install
the package in editable mode:

```bash
python -m pip install -e ".[dev]"
```

Install optional scientific workflows as needed:

```bash
python -m pip install -e ".[training,data,plotting,dev]"
```

## Checks

Run the test suite and linter before submitting a change:

```bash
pytest
ruff check src tests docs/source/conf.py
make -C docs html SPHINXOPTS="-W --keep-going"
```

Scientific changes should include regression tests demonstrating that they
preserve or intentionally update the documented behavior.

Documentation dependencies can be installed independently of the scientific
runtime with `python -m pip install -r docs/requirements.txt`. Maintainers
should follow the [release guide](https://castor.readthedocs.io/en/latest/release.html)
when preparing a tagged release.

## Data and generated artifacts

Do not commit datasets, checkpoints, inference caches, logs, virtual
environments, or other generated artifacts. Document how they were produced
and record their identities or checksums in the reproducibility material.

## Attribution

Preserve copyright, license, and modification notices in files derived from
upstream projects. See `NOTICE` for the current attribution summary.
