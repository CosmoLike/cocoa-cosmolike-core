# Maintenance tools and study records

The scripts here are for maintainers checking source text, diagnosing
thread placement and inspecting saved numerical studies. Survey pytest runs call the harness and
test classes in [shared_test_units](../shared_test_units/README.md#project).
The [standalone regression checks](../shared_test_units/README.md#core_tests)
have their own entry points.

## Checking source text

Both scripts run with any Python 3 and read only the named files. The
working directory is the core source directory
`external_modules/code/cosmolike_core`.

**Step :one:**: Run the check that matches the edit.

- [audit_headers.py](audit_headers.py) takes C or C++ filenames and reports
  functions whose header comments lack the required sections:

      python3 dev_scripts/audit_headers.py cosmolike/basics.c

- [check_comment_only.py](check_comment_only.py) takes an original and an
  edited file. It compares their text after removing the comments it
  recognizes:

      python3 dev_scripts/check_comment_only.py /tmp/basics_original.c cosmolike/basics.c

> [!NOTE]
> The comparison collapses whitespace runs inside string and character
> literals too, so an edit that only changes spacing inside a quoted
> string passes unnoticed. For a guarantee, compare compiler output.

## Checking thread placement

[diagnose_ee2_threads.py](diagnose_ee2_threads.py) checks rank and worker
CPU use while replaying the LSST Y1 EuclidEmulator2 (EE2) boost. Its ten
stored cosmologies need neither CAMB nor a new survey run.

**Step :one:**: From an activated `Cocoa/` shell on a compute allocation,
run the diagnostic. Add `--mpi` to measure the parent and the fixed child
process on every rank.

      python external_modules/code/cosmolike_core/dev_scripts/diagnose_ee2_threads.py

## Inspecting a scientific study

**Table 1.** The saved study records: each row names one file and what it supplies.

| File | What it supplies |
| --- | --- |
| [Redshift reconstruction plotter](plot_nz_akima_preparation.py) | A standalone program that compares cubic and Akima reconstructions of a normalized example histogram and writes plots and a numerical check to the supplied output directory. |
| [Akima validation](nz_akima_factor_validation.json) | Accuracy criteria and a summary of tests of the preparation factor. |
| [Manual redshift study](nz_akima_manual_study.json) | Settings, per-project comparisons and provenance of the manual study. |
| [Prior native refinement](nz_akima_prior_native_refinement.json) | The per-project results for the earlier native refinement comparison. |
| [Raised accuracy](nz_akima_raised_accuracy.json) | The project results when numerical accuracy was raised. |
| [Uniform interpolation grid study](threepcf_uniform_grid_study/VALIDATION.md) | The measured three-point interpolation and validation results. The accompanying [plan](threepcf_uniform_grid_study/PLAN.md) records the study design. |
| [Hybrid sampler validation](hybrid_sampling_validation_20261007.json) | A saved sampling comparison with input hashes, measured likelihoods and scope. The current [sampler regression](../shared_test_units/tests/test_hybrid_sampling.py) creates its own temporary inputs. |

The [redshift reconstruction guide](../cosmolike_notebook_utils/README.md)
discusses the histogram choices. These saved measurements are evidence for
those comparisons. Regenerating a plot and running a production survey
likelihood are separate calculations.
