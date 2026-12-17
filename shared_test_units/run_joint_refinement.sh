#!/bin/bash
# Sourced once all Stage 2 selections have been applied to the run's YAMLs.
# The timed scans use their own thread count. Restore the normal rank layout.
STEP_THREADS="${THREADS:?}"

# A completion marker can predate the final grid and radial choices. Check
# the artifact in a fresh interpreter before run_step decides to skip it.
if step_done nonlimber_joint; then
  if ! (
    step_environment
    "${PYTHON:?}" "${CORE_DIR:?}/shared_test_units/worker_process.py" \
      "${DATA_VECTOR_DIR:?}/nonlimber_joint_refinement.py" \
      --check-record --output-dir "${RUN_FIGURES_DIR:?}"
  ) > "${RUN_DIR:?}/logs/nonlimber_joint_check.log" 2>&1; then
    printf '  Refreshing joint refinement for the final settings.\n'
    printf 'nonlimber_joint 0\n' >> "${PROGRESS:?}" \
      || { error "WRITE ${PROGRESS}"; return 1; }
  fi
fi

run_step nonlimber_joint "${RANKS:?}" \
  "${DATA_VECTOR_DIR:?}/nonlimber_joint_refinement.py" \
  --mpi \
  --output-dir "${RUN_FIGURES_DIR:?}" \
  ${RECOMPUTE_OPTION} || warning "TEST FAILED: nonlimber_joint"
