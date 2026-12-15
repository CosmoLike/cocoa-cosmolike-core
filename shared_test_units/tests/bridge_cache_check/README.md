# Bridge inputs and cache checks

A change to an intrinsic-alignment amplitude or feedback strength changes
how the bridge queries the model. It should reuse the prepared tables.
A change to the physical inputs can require a new model. Keep the numerical
arrays separate from the model generation counters so each can be checked.

[The capture driver](capture.py) takes a project input file with
`physical_inputs`, `baseline_input`, `paired_input` and `install_bridge`.
Use a fresh directory for the outputs. The module and interface directory
select one compiled three-point extension per process.

**Step :one:** Save the inputs once. Run from the core directory with the
project test helper path in `HELPER` and the output directory in `OUT`.

```bash
python shared_test_units/tests/bridge_cache_check/capture.py freeze \
  --helper "$HELPER" --output "$OUT/inputs.npz"
```

**Step :two:** Capture the same inputs on each compatible build. Set
`INTERFACE` to the build directory, `MODULE` to its Python module name
and `LABEL` to a distinct output name for each build and thread count.

```bash
python shared_test_units/tests/bridge_cache_check/capture.py capture \
  --helper "$HELPER" --interface "$INTERFACE" --module "$MODULE" \
  --inputs "$OUT/inputs.npz" --output "$OUT/$LABEL.npz" --threads 1
```

Compare the array names, shapes, types and bytes across runs. The capture
uses a varying and a constant supplied matter bispectrum. For each one it
changes the alignment, feedback and power prescription, then restores the
initial values. The two-point alignment check uses only the linear terms.
The three-point outputs retain the quadratic terms. The adjacent JSON
identifies the build, saved inputs, thread count and sequence of model
generations. An archive without both supplied tables needs a fresh freeze.
