# Checking FFTW plan reuse

The [private builder](build_validation.py) adds counters and allocation
checks to an isolated copy of a three-point extension. [The tests](test_retained_plan.py)
check when the transform must rebuild a plan, whether two owners are
independent, and whether changing the input or thread count changes the
answer. [The tracer](trace_fftw.cpp) fills fresh workspaces with NaNs and
checks alignment and finite inputs before each transform.

The project supplies a Makefile, the extension registration, a controlled
input helper and the transform checks with their NumPy reference. The
builder copies these into the private directory. The installed extension
and its FFTW planning policy stay unchanged.

## Run the checks

From the core directory in an activated Cocoa session, set `PROJECT` to
the project directory and `MODULE` to its extension import name. Choose a
fresh build folder outside Cocoa. Keep BLAS at one thread.

```bash
BUILD=$(mktemp -d)
export OMP_NUM_THREADS=4 OMP_THREAD_LIMIT=4 OMP_DYNAMIC=FALSE
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
```

```bash
python shared_test_units/tests/native_checks/threepcf_fft_plan_check/build_validation.py \
  --project "$PROJECT" --module "$MODULE" \
  --helper "$PROJECT/tests/cocoa_test_utils.py" \
  --transform-test "$PROJECT/tests/data_vector/test_transform.py" \
  --output "$BUILD" --root "$ROOTDIR" --conda "$CONDA_PREFIX" \
  --python "$ROOTDIR/.local/bin/python" --threads 4
```

Run pytest from the generated test root so it loads the private extension
and supplies the same library path to child processes.

```bash
python -B -m pytest -q -p no:cacheprovider --rootdir "$BUILD" "$BUILD/tests"
```

For a sanitizer check use a separate fresh folder, add `--debug` to the
build command and repeat pytest there. Compare the individual results on
the selected source revision. The counters measure plan lifetimes. Timing
this instrumented build cannot establish production performance.
