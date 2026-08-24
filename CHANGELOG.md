# Changelog

All notable changes to CASTOR will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project follows [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.0] - 2026-08-24

### Added

- Initial installable package scaffold.
- Packaged `castor-eval` continuous-data inference command.
- Evaluator source identity in cache and output provenance.
- Early detector-alignment, timing, sample-rate, and window validation.
- Corrected O3b SLURM evaluation template and evaluation tests.
- Added production MLGWSC-1 ds3/ds4 foreground and background SLURM templates.
- Added continuous integration for linting, tests, scientific extras, and builds.
- Added the Sphinx and Read the Docs documentation build framework.
- Added installation, training, evaluation, data-format, cluster,
  reproducibility, plotting, and release guides.
- Added isolated documentation CI and trusted PyPI publishing automation.
- Removed user-specific filesystem defaults from the SLURM templates.
- Apache-2.0 licensing and upstream attribution.
- Reproducibility, documentation, configuration, and cluster-script structure.

[Unreleased]: https://github.com/chayanchatterjee/castor/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/chayanchatterjee/castor/releases/tag/v0.1.0
