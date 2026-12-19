#!/bin/bash
# Sourced inside the survey wrapper. Keep the caller's shell unchanged.
#
# The staged covariance run of one project:
#   Stage 0: worker preflight, settings check, covariance pytest.
#   Stage 1: five-point derivatives at the Highest settings (MPI).
#   Stage 2: the production covariance ladder and optional Fourier scan (MPI).
#   Stage 3: the Fisher and FoM comparison.
#
# Inputs the caller provides:
#   COVARIANCE_PROJECT = the project folder (Cocoa/projects/<name>).
#   ROOTDIR            = the Cocoa folder (set by start_cocoa.sh).
#   OMP_NUM_THREADS    = OpenMP threads per MPI rank (required).
#   COCOA_RANKS        = MPI ranks (default 2).
#   LAST_STAGE         = stop after this stage, 0..3 (default 3).
#   COCOA_RUN_NAME     = optional run folder name (default: the Slurm
#                        job id, or a time stamp).
#   --resume <folder>  = continue an existing run folder.
# The Cocoa environment must be active, with Cocoa/ as the working
# directory.
#
# Each step appends one tab-separated line to the run folder's
# summary.txt (stage, step, status, seconds) and one marker line to
# progress.txt. On --resume, preflight always reruns. Completed steps
# otherwise skip; with COVARIANCE_PROFILES set, only pytest skips and
# the Python drivers check hashes before reusing saved calculations.
# Full step output goes to <run folder>/logs/<step>.log. The wrapper returns 1
# when any step of the requested stages failed.

(
  export OPENBLAS_NUM_THREADS=1 OPENBLAS_DEFAULT_NUM_THREADS=1
  export MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
  export OMP_DYNAMIC=FALSE
  covariance_error () {
    printf 'Covariance run: %s\n' "${1}" >&2
    return 1
  }

  covariance_print () {
    if [ -t 1 ] && [ -z "${NO_COLOR:-}" ] && [ "${TERM:-}" != dumb ]; then
      printf '\033[1;%sm%s\033[0m\n' "${1:?}" "${2:?}"
    else
      printf '%s\n' "${2:?}"
    fi
  }

  covariance_path () {
    # Print a path with the machine's Cocoa prefix written as
    # ${ROOTDIR}, so printed logs read the same on every machine.
    # "${1#"${ROOTDIR%/}"/}" strips one leading "<ROOTDIR>/" from ${1};
    # ${ROOTDIR%/} first drops a trailing slash so both spellings match.
    # Example: with ROOTDIR = /home/user/cocoa/Cocoa,
    #   /home/user/cocoa/Cocoa/projects/lsst_y1/a.log
    #     -> ${ROOTDIR}/projects/lsst_y1/a.log
    #   projects/lsst_y1/a.log -> ${ROOTDIR}/projects/lsst_y1/a.log
    #   /tmp/a.log             -> /tmp/a.log (unchanged)
    case "${1}" in
      "${ROOTDIR%/}"/*) printf '${ROOTDIR}/%s' "${1#"${ROOTDIR%/}"/}" ;;
      projects/*|./projects/*) printf '${ROOTDIR}/%s' "${1#./}" ;;
      *) printf '%s' "${1}" ;;
    esac
  }

  covariance_done () {
    # True when progress.txt's LAST line for this step name is "1"
    # (the step finished in this or a resumed run). Each step writes
    # "<name> 0" when it starts and "<name> 1" when it passes, so an
    # interrupted step reads as not done.
    local NAME="${1:?}" WORD STATE LAST=0
    while IFS=' ' read -r WORD STATE; do
      if [ "${WORD}" = "${NAME}" ]; then LAST="${STATE}"; fi
    done < "${PROGRESS:?}"
    [ "${LAST}" = 1 ]
  }

  covariance_launcher () {
    local VAR
    LAUNCHER=( "${CONDA_PREFIX:?}/bin/mpirun" -n "${1:?}" --oversubscribe )
    if [ "$(uname -s)" = Darwin ]; then return 0; fi
    LAUNCHER+=( --mca pml ob1 --mca btl vader,tcp,self )
    LAUNCHER+=( --mca btl_tcp_if_exclude lo,docker0,virbr0,ib0,eno1,enp1s0f0np0 )
    for VAR in PATH LD_LIBRARY_PATH PYTHONPATH CONDA_PREFIX ROOTDIR \
        OMP_NUM_THREADS OMP_PROC_BIND OMP_PLACES OMP_DYNAMIC \
        OPENBLAS_NUM_THREADS MKL_NUM_THREADS CLIK_PATH CLIK_DATA \
        CLIK_PLUGIN COBAYA_NOMPI OMP_THREAD_LIMIT \
        OPENBLAS_DEFAULT_NUM_THREADS VECLIB_MAXIMUM_THREADS \
        NUMEXPR_NUM_THREADS COCOA_TEST_YAMLS; do
      LAUNCHER+=( -x "${VAR}" )
    done
    if [ "${STAGE}" = 2 ] && [ "${COVARIANCE_MATRIX_PACKAGES:-}" = 2 ]; then
      # Keep the whole OpenMP team on one socket for both Stage 2 launches.
      LAUNCHER+=( --bind-to core --report-bindings )
      LAUNCHER+=( --rank-by slot --map-by "ppr:1:package:pe=${2:?}" )
    elif [ "${COVARIANCE_DERIVATIVE_PACKAGES:-}" = 2 ] && [ "${STAGE}" -lt 2 ]; then
      # Match the derivative placement in the worker preflight.
      LAUNCHER+=( --bind-to core --report-bindings )
      LAUNCHER+=( --rank-by slot --map-by "ppr:$(($1 / 2)):package:pe=${2:?}" )
    elif [ "${STAGE}" = 2 ] && [ -n "${COVARIANCE_PROFILES:-}" ]; then
      LAUNCHER+=( --bind-to core --report-bindings )
      LAUNCHER+=( --rank-by slot --map-by "slot:pe=${2:?}" )
    else
      LAUNCHER+=( --bind-to core:overload-allowed --report-bindings )
      LAUNCHER+=( --rank-by slot --map-by "numa:pe=${2:?}" )
    fi
  }

  covariance_step () {
    local NAME="${1:?}" MODE="${2:?}" N_RANKS="${3:?}"
    local N_THREADS="${4:?}" LOG START STATUS RESULT
    local -a LAUNCHER
    shift 4
    LOG="${RUN_DIR:?}/logs/${NAME}.log"
    # A different allocation requires a new binding check. Profile runs
    # also recheck the plan and the hashes of any expensive saved work.
    if [ "${NAME}" != worker_preflight ] && covariance_done "${NAME}" &&
       { [ -z "${COVARIANCE_PROFILES:-}" ] || [ "${NAME}" = pytest ]; }; then
      printf '  [%s] %s (done)\n' "${STAGE}" "${NAME}"
      return 0
    fi
    set -- "${SHARED:?}/worker_process.py" "$@"
    printf '  [%s] %s ...\n' "${STAGE}" "${NAME}"
    {
      printf 'MPI ranks %s, OpenMP threads %s\n' "${N_RANKS}" "${N_THREADS}"
      printf 'Command:'
      printf ' %q' "$@"
      printf '\n'
    } > "${LOG:?}" || return 1
    printf '%s 0\n' "${NAME}" >> "${PROGRESS:?}" || return 1
    START="$(date +%s)"
    if [ "${MODE}" = mpi ]; then
      covariance_launcher "${N_RANKS}" "${N_THREADS}"
      (
        export OMP_NUM_THREADS="${N_THREADS}" OMP_THREAD_LIMIT="${N_THREADS}"
        export COCOA_TEST_YAMLS="${YAMLS}"
        export COBAYA_NOMPI=1 COCOA_HALO_SLOW=1
        unset OMPI_MCA_btl_tcp_if_include
        "${LAUNCHER[@]}" "${PYTHON}" -m mpi4py "$@"
      ) >> "${LOG}" 2>&1
      STATUS=$?
    else
      (
        export OMP_NUM_THREADS="${N_THREADS}" OMP_THREAD_LIMIT="${N_THREADS}"
        export COCOA_TEST_YAMLS="${YAMLS}"
        export COBAYA_NOMPI=1 COCOA_HALO_SLOW=1
        "${PYTHON}" "$@"
      ) >> "${LOG}" 2>&1
      STATUS=$?
    fi
    if [ "${NAME}" = pytest ] && [ "${STATUS}" = 0 ] && \
        ! grep -Eq '[0-9]+ passed' "${LOG}"; then
      printf '%s\n' 'No covariance tests passed.' >> "${LOG}"
      STATUS=1
    fi
    RESULT=$(( $(date +%s) - START ))
    STAGE_SECONDS=$((STAGE_SECONDS + RESULT))
    printf '%s\t%s\t%s\t%s\n' "${STAGE}" "${NAME}" "${STATUS}" \
      "${RESULT}" >> "${SUMMARY:?}" || return 1
    CHECKED=$((CHECKED + 1))
    STAGE_CHECKED=$((STAGE_CHECKED + 1))
    if [ "${STATUS}" = 0 ]; then
      PASSED=$((PASSED + 1))
      STAGE_PASSED=$((STAGE_PASSED + 1))
      printf '%s 1\n' "${NAME}" >> "${PROGRESS:?}" || return 1

      if [ "${NAME}" = pytest ]; then
        grep -E '[0-9]+ passed' "${LOG}" | tail -n 1
      fi
      if [ "${NAME}" = worker_preflight ] || [ "${NAME}" = matrix_preflight ]; then
        grep -E '^OpenMP checked |^skipped: no affinity API' "${LOG}" || true
      fi
      if [ "${NAME}" = compare ] || [ "${NAME}" = settings ] || \
          [ "${NAME}" = fourier_caps ]; then
        grep -E '^  [^[:space:]]|^  +[0-9]' "${LOG}" || true
      fi
      printf '      Step completed in %s s\n' "${RESULT}"
      covariance_print '4;34' '      DONE'
    else
      FAILED=$((FAILED + 1))
      STAGE_FAILED=$((STAGE_FAILED + 1))
      printf '       failed in %s s; log: %s\n' "${RESULT}" \
        "$(covariance_path "${LOG}")" >&2
      grep -E '^FAILED |^ERROR |^  FAIL ' "${LOG}" >&2 || true
      tail -n 8 "${LOG}" >&2
    fi
    return "${STATUS}"
  }

  covariance_stage () {
    STAGE="${1:?}"
    STAGE_CHECKED=0
    STAGE_PASSED=0
    STAGE_FAILED=0
    STAGE_SECONDS=0
    covariance_print 34 "Stage ${STAGE}: ${2:?}"
  }

  covariance_stage_counts () {
    printf 'Stage %s: %s checked, %s passed, %s failed in %s s\n' \
      "${STAGE}" "${STAGE_CHECKED}" "${STAGE_PASSED}" \
      "${STAGE_FAILED}" "${STAGE_SECONDS}"
  }

  covariance_finish () {
    covariance_stage_counts
    printf 'Checks: %s checked, %s passed, %s failed\n' \
      "${CHECKED}" "${PASSED}" "${FAILED}"
    printf 'Summary: %s\n' "$(covariance_path "${SUMMARY}")"
    return "${1:?}"
  }

  covariance_main () {
    local PROJECT_DIR="${COVARIANCE_PROJECT:?}"
    local SHARED="${ROOTDIR:?}/external_modules/code/cosmolike_core/shared_test_units"
    local TESTS_DIR="${PROJECT_DIR}/tests"
    local SCRIPT="${TESTS_DIR}/covariance/check_accuracy.py"
    local OUTPUT_ROOT="${PROJECT_DIR}/chains/covariance_tests"
    local PYTHON="${ROOTDIR:?}/.local/bin/python"
    local RUN_NAME RUN_DIR YAMLS PROGRESS SUMMARY PROJECT_COMMIT CORE_COMMIT
    local RANKS THREADS MATRIX_RANKS MATRIX_THREADS PYTEST_THREADS
    local STOP_STAGE="${LAST_STAGE:-3}" RESUME="" STAGE
    local CHECKED=0 PASSED=0 FAILED=0 FINAL_STATUS=0
    local STAGE_CHECKED=0 STAGE_PASSED=0 STAGE_FAILED=0 STAGE_SECONDS=0
    local ITEM

    if [ ! -d "${PROJECT_DIR}/tests/covariance" ]; then
      covariance_error 'source this script from Cocoa/'
      return 1
    fi
    if [ -z "${CONDA_PREFIX:-}" ] || [ ! -x "${PYTHON}" ]; then
      covariance_error 'activate Cocoa with source start_cocoa.sh'
      return 1
    fi
    if [ -z "${OMP_NUM_THREADS:-}" ]; then
      covariance_error 'set OMP_NUM_THREADS before the run'
      return 1
    fi
    RANKS="${COCOA_RANKS:-2}"
    THREADS="${OMP_NUM_THREADS}"
    case "${RANKS}:${THREADS}:${STOP_STAGE}" in
      *[!0-9:]*|:*|*::*) covariance_error 'RANKS, THREADS, and LAST_STAGE must be integers'; return 1 ;;
    esac
    if [ "${RANKS}" -lt 1 ] || [ "${THREADS}" -lt 1 ] || \
        [ "${STOP_STAGE}" -gt 3 ]; then
      covariance_error 'RANKS and THREADS must be positive; LAST_STAGE is 0..3'
      return 1
    fi
    if [ "${COVARIANCE_DERIVATIVE_PACKAGES:-}" = 2 ] && [ "$((RANKS % 2))" != 0 ]; then
      covariance_error 'Two derivative packages require an even number of ranks.'
      return 1
    fi
    while [ "$#" -gt 0 ]; do
      case "$1" in
        --resume)
          if [ -z "${2:-}" ]; then covariance_error '--resume needs a folder'; return 1; fi
          RESUME="$2"
          shift 2 ;;
        *) covariance_error "unknown option: $1"; return 1 ;;
      esac
    done
    MATRIX_RANKS="${RANKS}"
    if [ "${MATRIX_RANKS}" -gt "${COVARIANCE_PROFILES:-4}" ]; then
      MATRIX_RANKS="${COVARIANCE_PROFILES:-4}"
    fi
    if { [ "${COVARIANCE_MATRIX_PACKAGES:-}" = 2 ] ||
         [ "${COVARIANCE_FOURIER_CAPS:-}" = 1 ]; } && [ "${MATRIX_RANKS}" -gt 2 ]; then
      MATRIX_RANKS=2
    fi
    MATRIX_THREADS=$((THREADS * RANKS / MATRIX_RANKS))
    PYTEST_THREADS=$((RANKS * THREADS))
    if [ "${PYTEST_THREADS}" -gt 8 ]; then PYTEST_THREADS=8; fi
    mkdir -p "${OUTPUT_ROOT:?}" || return 1
    if [ -n "${RESUME}" ]; then
      RUN_DIR="${RESUME}"
      if [ ! -f "${RUN_DIR}/progress.txt" ] || [ ! -d "${RUN_DIR}/logs" ] || \
          [ ! -d "${RUN_DIR}/yamls" ]; then
        covariance_error "not a covariance run folder: ${RUN_DIR}"
        return 1
      fi
    else
      RUN_NAME="${COCOA_RUN_NAME:-${SLURM_JOB_ID:-$(date +%m%d-%H%M)}}"
      RUN_DIR="${OUTPUT_ROOT}/${RUN_NAME}"
      if [ -n "${COCOA_RUN_NAME:-}" ] && [ -e "${RUN_DIR}" ]; then
        covariance_error "run folder exists; use --resume: ${RUN_DIR}"
        return 1
      fi
      ITEM=1
      while [ -e "${RUN_DIR}" ]; do
        ITEM=$((ITEM + 1))
        RUN_DIR="${OUTPUT_ROOT}/${RUN_NAME}-${ITEM}"
      done
      mkdir -p "${RUN_DIR}/logs" || return 1
      cp -R "${TESTS_DIR}/baseline_yamls" "${RUN_DIR}/yamls" || return 1
      : > "${RUN_DIR}/progress.txt" || return 1
    fi
    YAMLS="${RUN_DIR}/yamls"
    PROGRESS="${RUN_DIR}/progress.txt"
    SUMMARY="${RUN_DIR}/summary.txt"
    if [ ! -f "${SUMMARY}" ]; then
      printf 'stage\tstep\tstatus\tseconds\n' > "${SUMMARY}" || return 1
    fi
    PROJECT_COMMIT="$(git -C "${PROJECT_DIR}" rev-parse HEAD)" || return 1
    CORE_COMMIT="$(git -C external_modules/code/cosmolike_core rev-parse HEAD)" \
      || return 1
    printf '# %s project %s core %s\n' "$(date +%Y-%m-%dT%H:%M:%S)" \
      "${PROJECT_COMMIT}" "${CORE_COMMIT}" \
      >> "${SUMMARY}" || return 1
    printf 'Step logs: %s\n' "$(covariance_path "${RUN_DIR}/logs/")"
    printf 'Run folder: %s\n' "$(covariance_path "${RUN_DIR}")"

    covariance_stage 0 'configuration and covariance tests'
    covariance_step worker_preflight mpi "${RANKS}" "${THREADS}" \
      --preflight "${PROJECT_DIR}" \
      --ranks "${RANKS}" --threads "${THREADS}" --directory "${RUN_DIR}" \
      || { covariance_finish 1; return 1; }
    covariance_step settings direct 1 "${PYTEST_THREADS}" \
      "${SCRIPT}" check --run "${RUN_DIR}" || FINAL_STATUS=1
    if [ "${FINAL_STATUS}" = 0 ]; then
      covariance_step pytest direct 1 "${PYTEST_THREADS}" \
        -m pytest -o addopts= -p no:cacheprovider -q \
        "${TESTS_DIR}/covariance" || FINAL_STATUS=1
    fi
    if [ "${FINAL_STATUS}" != 0 ] || [ "${STOP_STAGE}" = 0 ]; then
      covariance_finish "${FINAL_STATUS}"
      return $?
    fi

    covariance_stage_counts
    covariance_stage 1 'five-point derivatives at Highest settings'
    covariance_step derivatives mpi "${RANKS}" "${THREADS}" \
      "${SCRIPT}" derivatives --mpi --run "${RUN_DIR}" || FINAL_STATUS=1
    if [ "${FINAL_STATUS}" != 0 ] || [ "${STOP_STAGE}" = 1 ]; then
      covariance_finish "${FINAL_STATUS}"
      return $?
    fi

    covariance_stage_counts
    covariance_stage 2 'production covariance ladder'
    if [ -n "${COVARIANCE_PROFILES:-}" ]; then
      covariance_step matrix_preflight mpi "${MATRIX_RANKS}" "${MATRIX_THREADS}" \
        --preflight "${PROJECT_DIR}" \
        --ranks "${MATRIX_RANKS}" --threads "${MATRIX_THREADS}" --directory "${RUN_DIR}" \
        || { covariance_finish 1; return 1; }
    fi
    covariance_step matrices mpi "${MATRIX_RANKS}" "${MATRIX_THREADS}" \
      "${SCRIPT}" matrices --mpi --run "${RUN_DIR}" || FINAL_STATUS=1
    if [ "${FINAL_STATUS}" = 0 ] && [ "${COVARIANCE_FOURIER_CAPS:-}" = 1 ]; then
      covariance_step fourier_caps mpi "${MATRIX_RANKS}" "${MATRIX_THREADS}" \
        "${SCRIPT}" fourier_caps --mpi --run "${RUN_DIR}" || FINAL_STATUS=1
    fi
    if [ "${FINAL_STATUS}" != 0 ] || [ "${STOP_STAGE}" = 2 ]; then
      covariance_finish "${FINAL_STATUS}"
      return $?
    fi

    covariance_stage_counts
    covariance_stage 3 'Fisher and FoM comparison'
    covariance_step compare direct 1 "${PYTEST_THREADS}" \
      "${SCRIPT}" compare --run "${RUN_DIR}" || FINAL_STATUS=1
    covariance_finish "${FINAL_STATUS}"
    return $?
  }

  covariance_main "$@"
)
