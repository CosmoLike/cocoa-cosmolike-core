#!/bin/bash
# Sourced by run_numerical_accuracy.sh before the numerical stages.
# Arguments: group (ordinary or w0wa), expected OpenMP threads, probe labels.
# A group's preflight, timing and scores all depend on the thread count,
# which is included in the reference and accuracy fingerprints.
if ! step_done "thread_checks_${1:?}"; then
  return 0
fi

# The preflight writes one JSON list per probe, with a thread count per
# candidate. Check every candidate, including missing or malformed receipts.
if "${PYTHON:?}" -c '
import json
from pathlib import Path
import sys

folder = Path(sys.argv[1])
threads = int(sys.argv[2])
for label in sys.argv[3:]:
    receipt = folder / label / "thread_checks.json"
    try:
        records = json.loads(receipt.read_text())
    except (OSError, ValueError):
        sys.exit(f"Cannot read {receipt}")
    if not isinstance(records, list) or not records:
        sys.exit(f"{receipt} does not certify {threads} threads")
    for row in records:
        if not isinstance(row, dict) or type(row.get("threads")) is not int:
            sys.exit(f"{receipt} has an invalid thread count")
        observed = row["threads"]
        if observed != threads:
            sys.exit(f"{receipt} records {observed} threads; expected {threads}")
' "${RUN_DATA_VECTOR_DIR:?}/survey_accuracy" "${2:?}" "${@:3}"; then
  return 0
fi

# apply can write several run-local YAMLs before it completes. A thread
# change is safe only before that step starts.
if grep -q "^apply_${1:?} " "${PROGRESS:?}"; then
  error "SURVEY THREADS CHANGED OR CHECKS INVALID AFTER APPLY (${1}). USE THE ORIGINAL LAYOUT OR A NEW RUN"
  return 1
fi

echo "Repeating ${1} survey checks, paired times and scores at ${2} threads."
for PROBE in "${@:3}"; do
  if step_done "accuracy_${PROBE}"; then
    printf '%s 0\n' "accuracy_${PROBE}" >> "${PROGRESS:?}" \
      || { error "WRITE ${PROGRESS}"; return 1; }
  fi
done
unset -v PROBE
if [ "${1}" = w0wa ]; then
  printf '%s 0\n' w0wa_native_post >> "${PROGRESS:?}" \
    || { error "WRITE ${PROGRESS}"; return 1; }
fi

# Write the thread marker last so an interrupted reset is safe to repeat.
printf '%s 0\n' "block_checks_${1}" "paired_times_${1}" "thread_checks_${1}" \
  >> "${PROGRESS:?}" || { error "WRITE ${PROGRESS}"; return 1; }
