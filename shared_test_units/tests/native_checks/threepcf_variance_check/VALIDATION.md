# Variance and supplied bispectrum checks

[The snapshot tests](test_snapshot.py) compare the shared smoothing
integrals with analytic power laws and independent quadrature on curved
spectra. They also check array ownership, sampling changes and restoration,
and agreement between one and four OpenMP threads. The
[FFTLog endpoint calculation](FFTLOG_TAILS.md) describes the tail correction.

[The supplied-input tests](test_fit_input.py) check that the model owns
its arrays, preserves the supplied linear power and uses the theory's
matter bispectrum. Changing a legacy variance argument cannot select a
different matter bispectrum. Changing power or cosmology requires
resupplying the baseline before constructing a new model.

## Running the checks

From the activated core directory, select a three-point extension on the
Python import path and the project's input helper. The helper provides
controlled matter tables, bridge installation and covariance examples.
The [loader](../../native_3pcf.py) reads the specified file directly. Run each
project in its own process.

```bash
COCOA_3PCF_MODULE="$MODULE" COCOA_3PCF_TEST_HELPER="$HELPER" \
  python -m pytest -q shared_test_units/tests/native_checks/threepcf_variance_check
```

The shared snapshot reads the installed linear matter power. It neither
installs a cosmology nor rescales that power. Matching mass and redshift
nodes and reference density are required before using the snapshot for
halo covariance. Component checks alone do not establish survey accuracy.
Project build counts, input hashes and private comparisons belong to the
project's validation record.
