# Data preparation and formats

Large datasets are intentionally not stored in Git. CASTOR 0.1.0 consumes
prepared HDF5 products but does not expose a public dataset-generation CLI.
This page defines the supported package inputs so independently generated
data can be validated before a long run.

## Pregenerated training examples

`--pregen-dir` must contain one or more files ending in `.h5`, `.hdf`, or
`.hdf5`. Every file must contain `training` and `validation` groups. Each
group contains:

- `waveforms`: float-compatible array shaped `(examples, 2, samples)`;
- `noises`: float-compatible array shaped `(examples, 2, samples)`.

The two detector axes represent H1 and L1. Waveform and noise detector/sample
shapes must agree, all files must use the same sample length, and arrays must
be non-empty. CASTOR center-crops or zero-pads the final axis to the model
window.

The historical indexing convention treats rows below the waveform count as
signals and later noise rows as pure noise. Supplying at least twice as many
noise rows as waveform rows avoids warnings and provides a balanced pool.

Pregenerated PyCBC-whitened arrays are divided by 32 during loading. This is
intentional and reconciles the PyCBC and ML4GW whitening conventions used by
the paper workflow.

## ML4GW online backgrounds

`--ml4gw-data-dir` contains HDF5 time-series files readable by ML4GW's
`Hdf5TimeSeriesDataset`, with H1 and L1 channels. The online provider draws
background kernels, generates CBC waveforms with component masses uniformly
sampled from 10 to 50 solar masses, rescales them to the configured SNR, and
whitens the injected strain and clean signal with ML4GW.

## Continuous evaluation input

The evaluation HDF5 file contains top-level `H1` and `L1` groups. Both groups
must contain the same segment keys. Each segment dataset must:

- be a one-dimensional strain array;
- have matching H1/L1 length;
- define finite `start_time` and positive `delta_t` attributes;
- agree across detectors in timing and sample rate;
- be at least one model window long.

The input sample rate must be an integer multiple of the model sample rate.
Use `--white` only when the input is already whitened. Without `--white`, the
evaluation extra and PyCBC are required and CASTOR writes an identified
intermediate whitened file.

## Dataset identity

Training records sorted source-file identities and a manifest digest in each
checkpoint. Evaluation records input and evaluated-file identities in caches
and outputs. Content SHA-256 hashing is enabled by default; disabling it makes
identity checks faster but weaker.

The original paper-source inventory is described in `repro/SOURCE_SNAPSHOT.md`.
Generators should be promoted into supported package commands in a separate,
tested change rather than copied silently from the historical snapshot.
