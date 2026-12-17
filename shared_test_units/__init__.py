"""Shared numerical checks for the Cocoa surveys.

How to read this package
------------------------
Start with a project's test driver. It supplies the likelihood, data files,
survey geometry and priors. The harness is the shared code that builds
the model, runs a check and compares the predictions. The small project
module that gives it the survey inputs is sometimes called a shim.

How to follow a saved prediction
---------------------------------
Suppose a test asks for 128 integration nodes. The YAML records that request.
A readback asks the running library how many it actually used. The saved
record of the code, inputs and settings that produced a vector is its
provenance. The vector and the other arrays used for scoring are the payload.

A manifest lists the saved files and their expected fingerprints. To check
one file, the reader computes a SHA-256 digest, a string of 64 hexadecimal
digits calculated from its bytes. A changed digit tells us the file changed.
It takes a separate calculation to check whether the prediction is accurate.

Where to find each check
------------------------

* common, harness, freeze and baseline_yamls load the survey and its
  frozen reference. worker_process records the rank's CPU set before
  native imports. worker_process.py launches scripts or runs --preflight.
* suites and small_suites build the classes and functions that pytest
  collects under the project. nmodels draws their parameter samples.
* accuracy_and_grid tests integration rules, individual grids and cost.
  w0wa_accuracy evaluates the models. w0wa_scoring ranks settings and
  reports the broad-prior checks for time-varying dark energy.
* survey_driver runs the joint survey scans. survey_points_and_blocks
  handles the draws and data-vector components. survey_reporting writes
  the settings and comparison tables.
* nonlimber_scans varies projection controls. nonlimber_checks checks
  their joint effect. nonlimber_bias isolates quadratic galaxy bias.
  fourier_scans tests multipole coverage for the mean and covariance.
* covariance_fom_and_checks compares forecasts at fixed derivatives.
  covariance_suites binds the native covariance checks to a survey.
* fisher calibrates derivatives. emulator_inputs_and_ee2 validates the model
  and emulator compares its predictions with CAMB.
* figures and plot_accuracy_and_points draw saved measurements.
  plot_style supplies the shared defaults. readme_results collects
  the records used by the table functions.
* tests checks the shared machinery itself. Survey-specific tests and
  published measurements belong to the individual projects.
"""

from .common import (
    REQUIRED_OMP_THREADS,
    CHI2_TOLERANCE,
    RACE_TOLERANCE,
    RACE_PERTURBATIONS,
    HIGH_ACCURACY_CAMB_EXTRA_ARGS,
    BARYON_METHODS,
    BARYON_POINT_OVERRIDES,
    _baryon_method,
    _baryon_dataset,
    _FASTPT_COMPARISON_VALUES,
    fastpt_comparison_points,
    NONLINEAR_COMPARISON_POINTS,
    require_cocoa_environment,
    assert_omp_threads,
    assert_aborts,
    OWN_PROCESS_FLAG,
    own_process,
    sha256_of,
    make_model,
    evaluate_chi2,
    _evaluate_cached,
    _load_datavector,
    FASTPT_FROZEN_SETTINGS,
    RANDOM_MODEL_SEED,
    NMODELS_COUNT,
    EE2_ORIGINAL_COMMIT,
    EE2_ORIGINAL_SHIM,
    report_chi2_test,
    report_race_test,
    report_accuracy,
    report_knob,
    report_fastpt_comparison,
    build_original_ee2,
    report_fastpt_test,
    NMODELS_MAX_DRAWS,
    draw_nmodels_prior_rows,
    FOCUSED_INNER,
    FOCUSED_SHELL,
    FOCUSED_INNER_PROBABILITY,
    FOCUSED_OUTER_PROBABILITY,
    FOCUSED_MAX_PROPOSALS,
    FOCUSED_RADIUS_TOLERANCE,
    FOCUSED_BOUNDARY_MARGIN,
    FOCUSED_REPLAY_RTOL,
    focused_limits,
    draw_focused_rows,
    focused_radius2,
    check_focused_groups,
    load_reference_focused_summary,
    check_reference_focused_table,
    focused_table_digest,
    COMPUTATION_CORE_ROOTS,
    COMPUTATION_BUILD_SUFFIXES,
    computation_sources_digest,
    LINEAR_BIAS_TAG,
    AMPLITUDE_NAME,
    largest_amplitude_ratio,
    held_parameter,
    report_random_model,
    report_random_model_summary,
    report_emul2_advisory,
    report_emul2_race,
    report_nonlinear_comparison,
    _emulator_baryon_density_allowed,
    _emulator_baryon_sample_mask,
)
from .fisher import (
    compute_matter_emulator_fisher,
    _DARK_ENERGY_LCDM,
    _fom_targets,
    _fom_screen_stages,
    _mcmc_as_run_skip_note,
    _fom_full_ratios,
    _top_accuracy_controls,
    _read_fom_target_shifts,
    _fom_accuracy_table,
    matter_emulator_fisher_noise,
    compare_matter_emulator_fisher_accuracy,
    sample_matter_emulator_fisher,
    _matter_emulator_plot_names,
    _matter_emulator_contours,
    plot_matter_emulator_fisher,
)
from .emulator import (
    _write_matter_emulator_json,
    freeze_matter_emulator_reference,
    _load_matter_emulator_reference,
    EMULATOR_BOX_CAPS,
    _matter_emulator_configuration,
    _matter_emulator_emul2_example,
    _matter_emulator_support,
    _inside_sigma8_window,
    _matter_emulator_window_draws,
    STANDARD_HALOFIT,
    STANDARD_NEFF,
    _configuration_physics,
    _standard_physics_problems,
    _fisher_reference_command,
    check_benchmark_physics,
    _reference_physics_records,
    check_reference_physics,
    _match_matter_emulator_prescription,
    _matter_emulator_candidate,
    run_matter_emulator_prior_check,
    draw_matter_emulator_focused_points,
)
from .harness import (
    hashlib,
    json,
    os,
    shutil,
    tempfile,
    _WORKER_FLAG,
    _WORKER_DRIVER,
    _SEQUENCE_DRIVER,
    _sequence_nz_table,
    _sequence_op_source_bins,
    _sequence_op_lens_bins,
    _sequence_op_recount,
    _sequence_op_ggl_exclude,
    _sequence_op_call,
    _sequence_op_init_data,
    _sequence_op_baryons,
    _sequence_op_ia_model,
    _sequence_op_bias_b1,
    _sequence_op_halve_binning,
    _sequence_op_cluster_ytransform,
    _sequence_op_scale_band_centers,
    _sequence_op_rebuild,
    SEQUENCE_OPS,
    SEQUENCE_ELLS,
    _sequence_masked,
    _sequence_cluster,
    _sequence_sizes,
    _sequence_chi2,
    _sequence_spectra,
    SEQUENCE_EVALUATORS,
    _name,
    _sequence_check_band_centers,
    SEQUENCE_CHECKS,
    CocoaTestHarness,
    conftest_addoption,
    conftest_configure,
)

# Keep the detailed harness help after the navigation guide above.
from .harness import __doc__ as _harness_help
if __doc__ and _harness_help:
    __doc__ += "\n" + _harness_help
