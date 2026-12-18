# Bridge inputs and cache checks

The bridge is the C layer that reads CosmoLike's global structs and
assembles the plain-array inputs of the three-point physics model
(the bridge half of `cosmolike/3pcf/threepcf.c`). A change to an
intrinsic-alignment amplitude or feedback strength changes
how the bridge queries the model. It should reuse the prepared tables.
A change to the physical inputs can require a new model. Keep the numerical
arrays separate from the model generation counters so each can be checked.

[The capture driver](capture.py) takes a project input file with
`physical_inputs`, `baseline_input`, `paired_input` and `install_bridge`.
Use a fresh directory for the outputs. The module and interface directory
select one compiled three-point extension per process.

Assume Cocoa and a three-point project interface have been compiled and
the Cocoa Conda environment is active, with the working directory
`cocoa/Cocoa`.

**Step :one:**: Activate the Cocoa environment and enter the core
repository.

```bash
source start_cocoa.sh
cd external_modules/code/cosmolike_core
```

For the DES 3PCF project, the values used by the later steps are

```bash
HELPER="${ROOTDIR:?}/projects/des_3pcf/tests/cocoa_test_utils.py"
MODULE=cosmolike_des_3pcf_interface
INTERFACE="${ROOTDIR:?}/projects/des_3pcf/interface"
OUT="${ROOTDIR:?}/projects/des_3pcf/chains/bridge_cache_capture"
```

**Step :two:**: Save the inputs once, with the project test helper path
in `HELPER` and a fresh output directory in `OUT`.

```bash
python shared_test_units/tests/native_checks/bridge_cache_check/capture.py freeze \
  --helper "$HELPER" --output "$OUT/inputs.npz"
```

**Step :three:**: Capture the same inputs on each compatible build. Set
`INTERFACE` to the build directory, `MODULE` to its Python module name
and `LABEL` to a distinct output name for each build and thread count.
`--threads` accepts 1 through 6.

```bash
python shared_test_units/tests/native_checks/bridge_cache_check/capture.py capture \
  --helper "$HELPER" --interface "$INTERFACE" --module "$MODULE" \
  --inputs "$OUT/inputs.npz" --output "$OUT/$LABEL.npz" --threads 1
```

Each stage writes its `.npz` archive and an adjacent `.json` record. The
driver compares nothing itself: compare the array names, shapes, types
and bytes across runs.

The capture uses a varying and a constant supplied matter bispectrum. For
each one it changes the alignment, feedback and power prescription, then
restores the initial values. The two-point alignment check uses only the
linear terms. The three-point outputs retain the quadratic terms.

The adjacent JSON identifies the build, saved inputs, thread count and
sequence of model generations. An archive without both supplied tables
needs a fresh freeze.
