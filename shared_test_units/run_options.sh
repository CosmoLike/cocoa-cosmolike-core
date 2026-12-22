#!/bin/bash
# Sourced by each data-vector driver after it creates or locates the run.
# Column one selects the Fisher stages. Column two selects the project's
# optional regression stages (3PCF) or reference recomputation (two-point).
# A resume with no flags keeps both original choices.

data_vector_run_options () {
  local FILE="${RUN_DIR:?}/options.txt"
  local MODE="${1:?}"
  local EXTRA=0
  local SAVED

  if [ "${MODE}" = "--with-regression" ]; then
    EXTRA="${WITH_REGRESSION:?}"
  elif [ -n "${RECOMPUTE_OPTION:-}" ]; then
    EXTRA=1
  fi

  if [ -z "${RESUME:-}" ]; then
    printf '%s %s\n' "${WITH_FISHER:?}" "${EXTRA}" > "${FILE}" \
      || { error "WRITE ${FILE}"; return 1; }
    return 0
  fi

  if [ ! -f "${FILE}" ]; then
    error "RUN OPTIONS MISSING: ${FILE}. Start a fresh run to record the original options."
    return 1
  fi
  SAVED="$(cat "${FILE}")" || { error "READ ${FILE}"; return 1; }
  case "${SAVED}" in
    '0 0'|'0 1'|'1 0'|'1 1') ;;
    *) error "INVALID RUN OPTIONS: ${FILE}"; return 1 ;;
  esac

  if [ "${WITH_FISHER:?}" = 1 ] && [ "${SAVED% *}" != 1 ]; then
    error "--with-fisher differs from the original run"
    return 1
  fi
  if [ "${EXTRA}" = 1 ] && [ "${SAVED#* }" != 1 ]; then
    error "${MODE} differs from the original run"
    return 1
  fi
  WITH_FISHER="${SAVED% *}"
  if [ "${MODE}" = "--with-regression" ]; then
    WITH_REGRESSION="${SAVED#* }"
  elif [ "${SAVED#* }" = 1 ]; then
    RECOMPUTE_OPTION="--recompute-references"
  fi
}

if ! data_vector_run_options "${1:?}"; then
  unset -f data_vector_run_options
  return 1
fi
unset -f data_vector_run_options
