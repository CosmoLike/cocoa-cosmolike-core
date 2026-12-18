# Supplied matter bispectrum validation

The required input is an absolute matter bispectrum, in `(Mpc/h)^6`.
A response ratio answers a different question: how much feedback changes an
already chosen matter model. The two owners remain separate. They share
uniform-grid validation, natural-cubic preparation, and multilinear reads of
logarithmic values in `physics_grid_3pcf.c`; no dummy power response is allocated
for the baseline.

For ordered magnitudes $`a \le b \le c`$, the baseline coordinates are
$`z`$, $`\ln(b/[h/{\rm Mpc}])`$, $`\ln(a/b)`$ and $`(c-b)/a`$.
`log_bispectrum` is a flat C-order array,
with the last coordinate varying fastest. Every input axis is uniform and
has at least four points. `boost` controls dense intervals per loaded
interval. `clamp=0` refuses queries outside the specified table. Boundary
holding is possible only through the explicit `clamp=1` setting.

The production and notebook factories both expose
`PhysicsModelWithBispectrum`. They require a `baseline` dictionary
and the matter fraction `omega_m_z`. A change of power or cosmology
requires the corresponding table to be supplied again. Clearing the table
leaves the bridge without a baseline. Models returned before a reset keep
their own arrays.

## Capturing a reference

[The capture driver](capture_default.py) uses the selected project's
`tests/cocoa_test_utils.py` to provide physical inputs and small projection
grids. The Python theory supplies the full matter bispectrum. Component 0
reads that table and component 1 evaluates the tree-level expression.
A full table does not specify separate one-halo and three-halo terms.

From the core directory, set `INTERFACE` to the compiled extension folder,
`MODULE` to its import name, `TESTS` to the project test folder and `OUT`
to a fresh directory. Set BLAS to one thread.

```bash
python shared_test_units/tests/native_checks/supplied_baseline_check/capture_default.py \
  --interface "$INTERFACE" --module "$MODULE" --fixtures "$TESTS" \
  --output "$OUT/supplied.npz" --threads 1
```

Repeat with four threads and another output name. Compare like-for-like
arrays across builds using the same input files. The JSON gives the
extension and input file digests and identifies the supported components.
A capture from an internal fit can have a different set of components.
