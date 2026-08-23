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
ruff check .
```

Scientific changes should include regression tests demonstrating that they
preserve or intentionally update the documented behavior.

## Data and generated artifacts

Do not commit datasets, checkpoints, inference caches, logs, virtual
environments, or other generated artifacts. Document how they were produced
and record their identities or checksums in the reproducibility material.

## Attribution

Preserve copyright, license, and modification notices in files derived from
upstream projects. See `NOTICE` for the current attribution summary.
