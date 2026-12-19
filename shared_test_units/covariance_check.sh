#!/bin/bash
# Sourced inside the survey wrapper. Keep the caller's shell unchanged.
#
# Quick covariance checks that need no MPI and no long computation:
# bash syntax of the end-to-end scripts, the settings check of
# check_accuracy.py, pytest collection, and the FoM unit tests.
#
# Inputs the caller provides:
#   COVARIANCE_PROJECT = the project folder (Cocoa/projects/<name>).
#   ROOTDIR            = the Cocoa folder (set by start_cocoa.sh).
#   CORE               = the core repository's path for shared checks.
# The Cocoa environment must be active, with Cocoa/ as the working
# directory.
#
# Everything runs in one subshell, so the exports below never reach the
# caller's shell. Each check runs through covariance_check, which pins
# OpenMP to four threads and BLAS to one, writes the check's complete
# output to chains/covariance_tests/check-<time>/logs/<name>.log in the
# project, and prints one pass or fail line. The wrapper returns 1 when
# any check failed.

(
  export OPENBLAS_NUM_THREADS=1 OPENBLAS_DEFAULT_NUM_THREADS=1
  export MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
  export OMP_DYNAMIC=FALSE
  covariance_check () {
    # Run one named check: ${1} is the log name, the remaining
    # arguments are the command. "${1:?}" stops with an error when the
    # name is missing. After the shift, "$@" below runs the command.
    # Example: covariance_check collect "${PYTHON}" -m pytest ...
    #   -> logs/collect.log and the line "  collect passed".
    local NAME="${1:?}" LOG STATUS
    shift
    CHECKED=$((CHECKED + 1))
    LOG="${CHECK_DIR:?}/logs/${NAME}.log"
    (
      export OMP_NUM_THREADS=4 OMP_THREAD_LIMIT=4 COBAYA_NOMPI=1
      export COCOA_TEST_YAMLS="${CHECK_DIR}/yamls"
      "$@"
    ) > "${LOG}" 2>&1
    STATUS=$?
    if [ "${NAME}" = fom_units ] && [ "${STATUS}" = 0 ] && \
        ! grep -Eq '[0-9]+ passed' "${LOG}"; then
      printf '%s\n' 'No FoM unit tests passed.' >> "${LOG}"
      STATUS=1
    fi
    if [ "${STATUS}" = 0 ]; then
      PASSED=$((PASSED + 1))
      printf '  %s passed\n' "${NAME}"
    else
      FAILED=$((FAILED + 1))
      printf '  %s failed; log: ${ROOTDIR}/%s\n' "${NAME}" "${LOG}" >&2
      grep -E '^FAILED |^ERROR |^  FAIL ' "${LOG}" >&2 || true
      tail -n 8 "${LOG}" >&2
    fi
  }

  covariance_check_main () {
    local PROJECT_DIR="${COVARIANCE_PROJECT:?}"
    local TESTS_DIR="${PROJECT_DIR}/tests"
    local COV_DIR="${TESTS_DIR}/covariance"
    local OUTPUT_ROOT="${PROJECT_DIR}/chains/covariance_tests"
    local PYTHON="${ROOTDIR:?}/.local/bin/python"
    local CHECK_DIR ITEM SCRIPT
    local CHECKED=0 PASSED=0 FAILED=0

    if [ ! -d "${COV_DIR}" ]; then
      printf '%s\n' 'Source this script from Cocoa/.' >&2
      return 1
    fi
    if [ -z "${CONDA_PREFIX:-}" ] || [ ! -x "${PYTHON}" ]; then
      printf '%s\n' 'Activate Cocoa with source start_cocoa.sh.' >&2
      return 1
    fi
    mkdir -p "${OUTPUT_ROOT:?}" || return 1
    CHECK_DIR="${OUTPUT_ROOT}/check-$(date +%m%d-%H%M)"
    ITEM=1
    while [ -e "${CHECK_DIR}" ]; do
      ITEM=$((ITEM + 1))
      CHECK_DIR="${OUTPUT_ROOT}/check-$(date +%m%d-%H%M)-${ITEM}"
    done
    mkdir -p "${CHECK_DIR}/logs" || return 1
    cp -R "${TESTS_DIR}/baseline_yamls" "${CHECK_DIR}/yamls" || return 1
    printf 'Check folder: ${ROOTDIR}/%s\n' "${CHECK_DIR}"

    for SCRIPT in run_end_to_end.sh check_end_to_end.sh run_uofa.sbatch; do
      covariance_check "syntax_${SCRIPT}" /bin/bash -n "${COV_DIR}/${SCRIPT}"
    done
    for SCRIPT in covariance_run.sh covariance_check.sh; do
      covariance_check "syntax_${SCRIPT}" /bin/bash -n \
        "${CORE}/${SCRIPT}"
    done
    covariance_check settings "${PYTHON}" "${COV_DIR}/check_accuracy.py" \
      check --run "${CHECK_DIR}"
    covariance_check collect "${PYTHON}" -m pytest \
      -o addopts= -p no:cacheprovider --collect-only -q "${COV_DIR}"
    covariance_check fom_units "${PYTHON}" -m pytest \
      -o addopts= -p no:cacheprovider -q "${COV_DIR}/test_fom_accuracy.py"

    printf 'Checks: %s checked, %s passed, %s failed\n' \
      "${CHECKED}" "${PASSED}" "${FAILED}"
    if [ "${FAILED}" -gt 0 ]; then return 1; fi
  }

  covariance_check_main "$@"
)
