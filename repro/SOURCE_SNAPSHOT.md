# Validated source snapshot

The file `source-manifest.sha256` records the SHA-256 identities of the
source material used to begin the CASTOR package migration.

This snapshot was created after the complete paper workflow successfully
ran:

- CASTOR training for 500 epochs.
- Raw-weight inference with the model trained using `--no-ema`.
- One-month DS3 and DS4 foreground and background inference.
- Sensitive-distance evaluation for DS3 and DS4.
- Generation of the final sensitive-distance-versus-FAR plots.

## Included material

The manifest covers:

- CASTOR training and inference source.
- Dataset-generation and segment-handling utilities.
- Evaluation and plotting scripts.
- DS3 and DS4 configuration files.
- Cluster submission scripts.
- The cluster environment snapshot.
- The paper PDF.
