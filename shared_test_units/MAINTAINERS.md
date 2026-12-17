# Maintainer tools of the data-vector tests

# Table of contents

1. [Before every command](#setup)
2. [Which project has which tool](#tools)
3. [Publish a run](#publish_run)
4. [Write the README tables](#readme_tables)
5. [Publish one check's record or figure](#one_record)
6. [Apply the selected settings to the yamls](#apply_settings)
7. [The frozen snapshot](#frozen)
8. [The Fisher references](#fisher)
9. [Regenerate the 3PCF plot examples](#plot_examples)
10. [Writes into tests/ without an option](#default_writes)

# Before every command <a name="setup"></a>

This file is for the maintainer of the Cosmolike projects and the
maintainer's AI agent. It lists the scripts and options that write into
a project's repository folders: `tests/`, `data/`, a README or a yaml.
The project guides and the [shared test units README](README.md) never
explain them. Every command those guides give writes below the
project's `chains/` folder, except the stored references of
[Writes into tests/ without an option](#default_writes).

Run every command from `Cocoa/` in the Cocoa Conda environment.
`JOB_ID` names a finished run folder under
`projects/${COCOA_PROJECT}/chains/data_vector_tests/` (under
`chains/covariance_tests/` for the covariance tables). Review every
change with `git diff` before committing it.

**Step :one:**: Activate Cocoa's project and library paths.

```bash
source start_cocoa.sh
```

**Step :two:**: Choose the project, the OpenMP threads and one BLAS thread.

- Linux

      export COCOA_PROJECT=lsst_y1
      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export COCOA_PROJECT=lsst_y1
      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

> [!NOTE]
> `start_cocoa.sh` sets `OMP_NUM_THREADS=1`; the test harness refuses it.

# Which project has which tool <a name="tools"></a>

**Table 1.** The maintainer tools of each project's `tests/` folder.

| Tool | Projects |
| --- | --- |
| `data_vector/publish_run.sh` | lsst_y1, roman_real, des_y3, desy1xplanck, des_cluster, roman_fourier, roman_kl |
| `data_vector/update_readme_results.py --install` | lsst_y1, roman_real, des_y3 |
| `covariance/update_readme_results.py --install` | lsst_y1, roman_real, des_y3 |
| `data_vector/apply_selected_settings.py` | lsst_y1, roman_real, des_y3, desy1xplanck, des_cluster, roman_fourier, roman_kl |
| `generate_frozen_reference.py` | lsst_y1, roman_real, des_y3, desy1xplanck, des_cluster, roman_fourier, roman_kl |
| `fisher_region.py --install` | lsst_y1, roman_real, des_y3 |

In this file, "all seven" means the seven projects of the
`generate_frozen_reference.py` row of Table 1. The read-only checks of the frozen
inputs, `check_frozen_inputs.py`, and the N-models redraw,
`data_vector/plot_nmodels_accuracy.py`, are user scripts: the project
guides explain them.

# Publish a run <a name="publish_run"></a>

A run's records reach `tests/` only when the run is published.

**Step :one:**: Publish the run.

```bash
source projects/${COCOA_PROJECT:?}/tests/data_vector/publish_run.sh projects/${COCOA_PROJECT:?}/chains/data_vector_tests/JOB_ID
```

The script:

- copies the run's records, figures and new reference-store entries
  into `tests/`;
- copies the hybrid-emulator records (`e5_<probe>/` of the run folder)
  into `tests/data_vector/figures/e5_<probe>/`;
- copies the FoM screens (`fom_<probe>/`): in lsst_y1, roman_real and
  des_y3 their text records into `tests/fisher_reference/forecast_<probe>/`;
  in the other four every file into `tests/fisher_reference/fom_<probe>/`,
  together with `survey_fisher/` into `tests/fisher_reference/survey_fisher/`;
- copies the run's working yamls into `tests/baseline_yamls/`;
- lists the changed files.

**Step :two:**: Review the changed files.

```bash
git -C projects/${COCOA_PROJECT:?} diff -- tests
```

A run writes its new reference-store entries into its own store,
`tests/data_vector/references/` of the run folder. Keep that store in
the run's archive when the run is to be published.

# Write the README tables <a name="readme_tables"></a>

Most result tables of the lsst_y1, roman_real and des_y3 guides follow
a line `<!-- results: KEY -->`, invisible on GitHub.
`update_readme_results.py` writes those tables from a run's records and
redraws each figure from the same records. Publish the run first, then
write the tables from the same run.

**Step :one:**: Write every table and figure of the run into one folder.

```bash
python projects/${COCOA_PROJECT:?}/tests/data_vector/update_readme_results.py --run ${COCOA_PROJECT:?}_run_JOB_ID.tar.xz
```

A tar is extracted into `chains/data_vector_tests/JOB_ID/`; a folder
there is used as it is. The output goes to
`chains/readme_results/JOB_ID/`:

- `README_results.md`: every table under its key, ready to paste over
  the table that follows the same key in the guide;
- the figures, each under the path the guide uses (`figures/`,
  `w0wa_accuracy/`, or the folder itself for three des_y3 figures).

The terminal lists each figure as redrawn, copied from the run or
`FAILED`, and each table it could not write, with its error (usually
the missing record). It exits with status 1 if anything failed.
`--tables-only` writes the tables and draws no figure; `--output FOLDER`
names another output folder; keep it below `chains/`.

**Step :two:**: Install the tables and figures.

```bash
python projects/${COCOA_PROJECT:?}/tests/data_vector/update_readme_results.py --run projects/${COCOA_PROJECT:?}/chains/data_vector_tests/JOB_ID --install
```

The script replaces the table after each marker of the guide and copies
the figures into `tests/data_vector/`. It installs what it wrote even
when another item failed. To change one table only, paste that table
from `README_results.md` instead. Commit the tables with the records of
[Publish a run](#publish_run).

**Tables without a marker.**

- des_y3: the joint refinement, copied by hand from the joint-refinement
  records.
- roman_real and des_y3: the CAMB settings of the baseline copies of the
  examples; edit them by hand when a published run changes those
  settings in `tests/baseline_yamls/`.
- lsst_y1 and roman_real: the endpoint checks have no result column; the
  pytest run of `test_nonlimber_endpoint.py` reports the results.
- desy1xplanck, des_cluster, roman_fourier and roman_kl: every result
  table; these projects have no `update_readme_results.py`.

**The covariance guide.** In lsst_y1, roman_real and des_y3,
`tests/covariance/update_readme_results.py` writes the tables of
`tests/covariance/README.md` from a covariance run in the same way.

**Step :one:**: Install the covariance tables of one run.

```bash
python projects/${COCOA_PROJECT:?}/tests/covariance/update_readme_results.py --run projects/${COCOA_PROJECT:?}/chains/covariance_tests/JOB_ID --install
```

**The shared README's tables.** The settings tables of the shared test
units README come from constants of the shared code, so they need no
run.

**Step :one:**: Write and install the settings tables of the shared test
units README.

```bash
python external_modules/code/cosmolike_core/shared_test_units/update_shared_readme.py --output projects/${COCOA_PROJECT:?}/chains/shared_readme_tables --install
```

# Publish one check's record or figure <a name="one_record"></a>

Without the option in Table 2, each script writes into `chains/` or into
the folder its command names. The option writes into the published
folder instead, or copies a record from `chains/` there. The project
guide gives each script's full command; add the option to it.

**Table 2.** The publishing option of each check.

| Script (`tests/data_vector/`) | Option | What it writes | Projects |
| --- | --- | --- | --- |
| `generate_native_integration_figure.py` | `--output projects/${COCOA_PROJECT:?}/tests/data_vector/figures` | the native-integration figure | lsst_y1, roman_real |
| `test_accuracy.py` | `--redraw-native projects/${COCOA_PROJECT:?}/tests/data_vector/figures` | the native-integration figure | des_y3, desy1xplanck, roman_fourier, roman_kl |
| `test_native_integration_accuracy.py` | `--redraw-native projects/${COCOA_PROJECT:?}/tests/data_vector/figures` | the native-integration figure | des_cluster |
| `nonlimber_limber_scan.py` | `--install` | copies the focused and broad records into `figures/`; prints `CHANGED` when a decision changed | lsst_y1, roman_real, des_y3 |
| `nonlimber_settings_scan.py` | `--install-record projects/${COCOA_PROJECT:?}/chains/nonlimber_settings_scan/nonlimber_settings_scan.txt` | copies the broad record onto the published one | lsst_y1, roman_real, des_y3 |
| `nonlimber_settings_scan.py` | `--apply-selection PATH --write-yamls` | writes the MCMC setting of a focused record into the yamls and publishes that record | lsst_y1, roman_real, des_y3 |
| `nonlimber_joint_refinement.py` | `--output-dir projects/${COCOA_PROJECT:?}/tests/data_vector/figures` | the three joint-refinement records | all seven |
| `accuracy_grid_scan.py` | `--install projects/${COCOA_PROJECT:?}/chains/accuracy_grid_scan` | copies the grid-scan records into `figures/` | lsst_y1, roman_real, des_y3 |
| `plot_accuracy_grid_scans.py` | `--input projects/${COCOA_PROJECT:?}/tests/data_vector/figures --prefix accuracy_grid_ --output projects/${COCOA_PROJECT:?}/tests/data_vector/figures` | the grid-check figure, redrawn from the installed records | lsst_y1, roman_real, des_y3 |
| `test_nonlimber.py` | `--bias-study redraw-comparison --output NEW --install` | copies the points, the comparison, their inputs and the cap figures into `figures/nonlimber_bias<cap>/` (removing figures of caps not compared) and writes `receipt.json` | lsst_y1, roman_real, des_y3 |
| `plot_cosmolike_postprocessing.py` | `--output projects/${COCOA_PROJECT:?}/tests/data_vector/w0wa_accuracy` | the postprocessing-scan figures of both probes | lsst_y1, roman_real, des_y3 |
| `plot_lcdm_w0wa_space.py` | `--output projects/${COCOA_PROJECT:?}/tests/data_vector/figures/lcdm_w0wa_space.png` | the figure of the ΛCDM and w0wa focused points | lsst_y1, roman_real, des_y3 |
| `score_w0wa_broad_baseline.py` | `--install` | the scorer's record beside `results.json` in `w0wa_accuracy/<probe>/` | lsst_y1, roman_real, des_y3 |
| `plot_lcdm_w0wa_accuracy.py` | `--output projects/${COCOA_PROJECT:?}/tests/data_vector/w0wa_accuracy/3x2pt/lcdm_w0wa_accuracy.png` | the figure of the ΛCDM and w0wa distances | lsst_y1, roman_real, des_y3 |
| `generate_photoz_convention_figure.py` | `--output-dir projects/${COCOA_PROJECT:?}/tests/data_vector/figures` | the two photo-z PNGs (`*_dxi.png`) and `photoz_conventions_dxi.npz` | lsst_y1, roman_real, des_cluster |
| `generate_photoz_convention_figure.py` | `--output-dir projects/${COCOA_PROJECT:?}/tests/data_vector` | the two photo-z PNGs (`*_dxi.png`, or `*_dcl.png` in roman_fourier and roman_kl) and the matching `photoz_conventions_<dxi\|dcl>.npz` | des_y3, desy1xplanck, roman_fourier, roman_kl |
| any pytest run | `--install-records` | the records of the photo-z conventions, the CFASTPT against FAST-PT sweeps and the HMCode2020 against EE2 tables (frozen mask), and the non-Limber stencil noise (`nonlimber_stencil_level<L>.json`) | all seven |
| `test_accuracy.py` | `--install-native SCAN_DIRECTORY` | copies the native-integration scan records into `figures/` | lsst_y1, roman_real, des_y3 |
| `test_accuracy.py` | `--apply-focused-native NEW_FOLDER --probe P --write-yamls` | writes the selected native setting into the class yamls and every yaml that pins it, and copies its records into `figures/` | lsst_y1, roman_real, des_y3 |
| `test_accuracy.py diagnose` | `--install DIAGNOSIS_FOLDER [--native-selection TABLE]` | copies a completed diagnosis into `figures/accuracy_diagnostic/` (with `--native-selection` also `receipt.json`) | all seven |
| `test_w0wa_accuracy.py` | `--apply-selection --probe P --write-yamls` | writes the selected w0wa settings into `mcmc/EXAMPLE_MCMC3.yaml` (shear) or `mcmc/EXAMPLE_MCMC4.yaml` (3x2pt), or into the file `--yaml` names | lsst_y1, roman_real, des_y3 |
| `test_matter_power.py` | `--ee2-benchmark NEW_FOLDER --install` | the records of the EE2 modification benchmark | all seven but des_cluster |

The FAST-PT grid figure is drawn from its record by a shared script;
`update_readme_results.py --install` redraws it too.

**Step :one:**: Redraw the FAST-PT grid figure from its record.

```bash
python external_modules/code/cosmolike_core/shared_test_units/plot_accuracy_and_points.py projects/${COCOA_PROJECT:?}/tests/data_vector/figures/fastpt_grid_comparison.json projects/${COCOA_PROJECT:?}/tests/data_vector/figures/fastpt_grid_comparison.png
```

# Apply the selected settings to the yamls <a name="apply_settings"></a>

A run changes no yaml: its `recommended_settings.tsv` lists the
settings the run selected. `apply_selected_settings.py` writes each key
into the example yaml that states it (theory keys always). Otherwise:

- lsst_y1, roman_real and des_y3: into the likelihood yaml
  (`likelihood/*.yaml`) that holds its default, except the w0wa MCMC
  examples (`mcmc/EXAMPLE_MCMC3.yaml`, `mcmc/EXAMPLE_MCMC4.yaml`), which
  get their own lines;
- the other four: into the likelihood yaml for a w0wa example, and as a
  new pinned line in each ΛCDM example.

It never writes `tests/baseline_yamls/`; `publish_run.sh` copies the
run's working yamls there. Run it only after the maintainer decides to
adopt the selection.

**Step :one:**: Write the selected settings into the project yamls.

```bash
python projects/${COCOA_PROJECT:?}/tests/data_vector/apply_selected_settings.py --from-report projects/${COCOA_PROJECT:?}/chains/data_vector_tests/JOB_ID/recommended_settings.tsv --change-log projects/${COCOA_PROJECT:?}/chains/data_vector_tests/JOB_ID/yaml_changes.tsv
```

**Step :two:**: Review the yaml changes.

```bash
git -C projects/${COCOA_PROJECT:?} diff
```

If a yaml changed after the run, the command leaves that yaml as it is,
prints the value in the yaml, the value the run measured with and the
recommended value, and exits with status 1. Apply that line of
`recommended_settings.tsv` by hand.

# The frozen snapshot <a name="frozen"></a>

`generate_frozen_reference.py` is the only writer of `tests/frozen/`
and `tests/manifest_sha256.json`. `--overwrite` rebuilds the frozen
state. The other modes that change `tests/frozen/` verify it against the
manifest, rewrite one part and pin the manifest again. The point-table
modes write `tests/nmodels_*_example2.npz` and its pin in
`tests/fisher_reference/pins.json`.

**Step :one:**: Print the project's modes; every mode of Table 3 runs
with this command, the mode in place of `--help`.

```bash
python projects/${COCOA_PROJECT:?}/tests/generate_frozen_reference.py --help
```

**Table 3.** The modes of `generate_frozen_reference.py`.

| Mode | What it writes | Projects |
| --- | --- | --- |
| `--overwrite` | the whole frozen state: data copy, example snapshots, resolved configurations, the generated vectors (TATT; des_cluster its synthetic vectors), the TATT mask descriptors, roman_real's halo reference, reference χ² and manifest; it keeps the stored N-models vectors and drops the baryon vectors | all seven |
| `--tatt-masks` | the per-mask dataset descriptors | all seven but des_cluster |
| `--baryons` | the baryonic-feedback vectors | all seven but des_cluster |
| `--refreeze EXAMPLE` | one example, from its source yaml (the baseline copy in lsst_y1, roman_real and des_y3; the project's example yaml elsewhere) | all seven |
| `--nmodels [EXAMPLE ...] [--mpi]` | the reference vectors of the N-random-models check; `--changed-rows` recomputes changed points only | all seven |
| `--nmodels-focused example2 [--mpi]` | the 25 focused reference vectors | lsst_y1, roman_real, des_y3, roman_fourier, roman_kl |
| `--write-focused-draws example2` | the focused point table and its pin | lsst_y1, roman_real, des_y3 |
| `--replace-nmodels-rows example2` | the broad rows whose σ8 lies outside `SIGMA8_WINDOW` | lsst_y1, roman_real, des_y3 |
| `--draw-nmodels-gaussians example2` | the Gaussian-prior columns of the broad table | lsst_y1, roman_real, des_y3 |
| `--draw-nmodels-points example2` | the broad point table and its pin | roman_real, des_y3 |
| `--halo` | the halo reference | roman_real |
| `--write-baseline-yamls` | the first baseline copies in `tests/baseline_yamls/`; refuses when a copy exists | lsst_y1, roman_real, des_y3 |

A refreeze changes what the tests protect. Run it only when the change
is deliberate, in this order:

1. Run every pytest test of the project against the current snapshot
   and keep the printed χ² values.
2. If a shipped `.modelvector` file of `data/` must change, regenerate
   it: build the model from its frozen configuration, print its data
   vector at the frozen point onto the shipped file and check the entry
   count.
3. Run `--overwrite`.
4. Run `--baryons` (all seven but des_cluster).
5. Run `--nmodels`, and `--nmodels-focused` where Table 3 lists it, only
   when their settings or points changed.
6. Run every pytest test of the project.
7. Compare the χ² values of steps 1 and 6 before committing.

A refreeze absorbs every change since the last one, so each difference
in step 7 needs a known cause. It leaves `tests/fisher_reference/`
unchanged. Run `--baryons` alone after every core change to the shear
prediction: the baryon tests rewrite their frozen vectors in place, and
the manifest check then fails.

# The Fisher references <a name="fisher"></a>

`tests/fisher_reference/` holds the Fisher summaries, contours and point
banks the tests read. Table 4 lists the scripts that write there.

**Table 4.** The scripts that write the Fisher references.

| Script (`tests/`) | Option | What it writes | Projects |
| --- | --- | --- | --- |
| `fisher_region.py` (`draw`, `compute`, `summarize`, `matched-benchmark`, `joint-points`) | `--install` | the summary with its pin and contours, the focused tables and pins (also `tests/nmodels_focused_example2.npz`), the matched benchmark, `joint_points.json` | lsst_y1, roman_real, des_y3 |
| `data_vector/test_w0wa_accuracy.py` | `--points --fisher-input FILE --probe P --install` | the w0wa focused and broad point banks in `fisher_reference/mcmc_w0wa/<probe>/` | lsst_y1, roman_real, des_y3 |
| `fisher_reference/prepare_native_banks.py` | `--install` | the native-integration point banks | des_y3 |
| `fisher_reference/prepare_native_integration_points.py` | `--install` | the native-integration point banks | desy1xplanck, des_cluster |

A candidate contour calibration (`check_fom_convergence.py
--save-fisher-contours`, in every project with `publish_run.sh`) is
written to `reference/` inside its `--output` folder (the shared README
uses `chains/fisher_reference_candidate/<probe>`). Check it against the
physics, data selection and priors of the probe. In lsst_y1, roman_real
and des_y3, `fisher_region.py compute --kind e5 --install` makes and
installs it; elsewhere copy its contour files into
`tests/fisher_reference/` by hand. The saved joint comparison points and
their provenance records stay as they are.

# Regenerate the 3PCF plot examples <a name="plot_examples"></a>

Run from the activated `Cocoa/` directory. The default destination is
`projects/des_3pcf/chains/3pcf_plot_examples/`. Inspect the rendered
panels before updating the tracked examples. The explicit destination
below replaces the PNGs and the list of input sources and file hashes in
`manifest.json`.

```bash
plots=external_modules/code/cosmolike_core/cosmolike_notebook_utils/3pcf
python -B "$plots/tests/render_examples.py" --project-dir projects/des_3pcf
python -B "$plots/tests/render_examples.py" --project-dir projects/des_3pcf \
  --output-dir "$plots/examples"
```

Verify the list against the rendered files and inspect every image.
Commit the generated images and their manifest together.

# Writes into tests/ without an option <a name="default_writes"></a>

- A check that computes a refined reference outside an end-to-end run
  saves the new entry into the committed store,
  `tests/data_vector/references/`. A passed row check there writes
  `checks.json`, and `--recompute-references` rewrites the entries.
  Inside a run, every entry goes to the run's own store, and
  `publish_run.sh` copies it.
- `fisher_region.py publish --kind e5|fom --probe P --run RUN` (lsst_y1,
  roman_real, des_y3) replaces the published E5 or FoM folder;
  `--published FOLDER` writes elsewhere.
