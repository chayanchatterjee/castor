# Installation

CASTOR supports Python 3.10 and 3.11. PyTorch is a required runtime
dependency, while ML4GW, PyCBC, and plotting packages are optional extras.

## Select PyTorch first

On a clean Linux system, allowing pip to choose PyTorch can download a large
CUDA runtime even when the machine will run on CPU. Use the official
[PyTorch installation selector](https://pytorch.org/get-started/locally/) to
choose the CPU, CUDA, or ROCm build appropriate for the machine, and install
that build first. A compatible existing `torch>=2.4` installation satisfies
CASTOR's requirement.

On a cluster where PyTorch and ML4GW are supplied by an Apptainer or
Singularity image, do not create another environment inside the container.
The supplied SLURM templates load CASTOR from the checkout with `PYTHONPATH`.

## Install a release

After selecting PyTorch, install the base package:

```bash
python -m pip install castor-gw
```

If `castor-gw` has not yet been published to PyPI, install from a clone:

```bash
git clone https://github.com/chayanchatterjee/castor.git
cd castor
python -m pip install -e .
```

## Optional dependencies

Install only the extras needed by the workflow:

```bash
python -m pip install -e ".[training]"   # ML4GW online generation
python -m pip install -e ".[evaluation]" # PyCBC whitening
python -m pip install -e ".[data]"       # PyCBC data utilities
python -m pip install -e ".[plotting]"   # matplotlib and pandas
```

Multiple extras can be combined:

```bash
python -m pip install -e ".[training,evaluation,plotting]"
```

## Verify the installation

```bash
python -c "import castor_gw; print(castor_gw.__version__)"
castor-train --help
castor-eval --help
```

The command help is the authoritative list of options for the installed
version.

## Documentation-only environment

Building the documentation does not require CASTOR or PyTorch:

```bash
python -m pip install -r docs/requirements.txt
make -C docs html
```
