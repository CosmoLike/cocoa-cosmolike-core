#!/bin/bash
# Sourced before survey_draws so a resumed run cannot reuse an older bank.

if step_done survey_draws; then
  if ! (
    step_environment
    "${PYTHON:?}" "${CORE_DIR:?}/shared_test_units/worker_process.py" \
      "${SURVEY:?}" verify-draws
  ) > "${RUN_DIR:?}/logs/survey_draws_verify.log" 2>&1; then
    error "SURVEY DRAWS DO NOT MATCH THE CURRENT JOINT FISHER. START A NEW RUN. SEE ${RUN_DIR:?}/logs/survey_draws_verify.log"
    return 1
  fi
fi
