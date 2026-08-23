# CASTOR

CASTOR is a transformer-based pipeline for gravitational-wave detection,
training, inference, and sensitivity evaluation.

> The package is currently under development. The initial public release
> will reproduce the analysis described in the accompanying paper.

## Installation

```bash
pip install castor-gw
```

Development installation:

```bash
git clone <repository-url>
cd castor
python -m pip install -e .
```

Install PyCBC support for whitening and continuous-data evaluation with:

```bash
python -m pip install -e ".[evaluation]"
```

The installed commands are `castor-train` and `castor-eval`. Run
`castor-eval --help` for the continuous-data inference options.

## License

CASTOR is distributed under the Apache License 2.0.
