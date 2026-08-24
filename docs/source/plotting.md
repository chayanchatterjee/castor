# Sensitive-distance plotting

Sensitive distance versus false-alarm rate is a downstream analysis of the
foreground/background trigger products. It is not currently exposed as a
`castor-gw` command, and the comparison plotting script is not included in the
installable 0.1.0 package.

The paper workflow used `plot_sensitive_dist_vs_far.py` to plot CASTOR for
MLGWSC-1 datasets 3 and 4, with optional GW-Whisper and other comparison
methods. Those comparison paths must remain opt-in: a CASTOR-only plot must
not require GW-Whisper inputs.

Before promoting the plotting workflow into the package, it should receive:

- a stable input schema for foreground/background trigger products;
- command-line options for selecting CASTOR and comparison series;
- explicit detector livetime and injection-population metadata;
- tests for FAR ordering, interpolation, and missing optional methods;
- a documented output filename and figure format.

Until that interface is packaged, use the validated paper script from the
paper-analysis source snapshot. Do not infer sensitive distance directly from
the `castor-eval` cache; use the final clustered output and the corresponding
injection metadata.
