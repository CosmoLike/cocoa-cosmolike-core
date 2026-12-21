#!/bin/bash
# Source from Cocoa/. Like a survey build, start from clean objects even
# when only the compiler flags or the CPU selected by -march=native changed.
if [[ -n "${IGNORE_BIHALOFIT_CODE:-}" || -n "${IGNORE_COSMOLIKE_CODE:-}" ]]; then
  return 0
fi

if [[ -z "${ROOTDIR:-}" ]]; then
  source ./start_cocoa.sh || return 1
  if [[ -n "${IGNORE_BIHALOFIT_CODE:-}" || -n "${IGNORE_COSMOLIKE_CODE:-}" ]]; then
    return 0
  fi
fi

_bihalofit_compile() {
  local package python
  ( source "${ROOTDIR:?}/installation_scripts/flags_check.sh" ) || return 1
  package="${ROOTDIR}/external_modules/code/${COSMOLIKE_NAME:-cosmolike_core}/theory/bihalofit"
  python="${ROOTDIR}/.local/bin/python"
  if [[ ! -d "$package" || ! -f "$package/Makefile" || ! -x "$python" ]]; then
    echo "BiHalofit compile needs its core package, Makefile and Cocoa Python" >&2
    return 1
  fi
  # A batch shell can inherit ROOTDIR without the display functions.
  if typeset -f ptop >/dev/null 2>&1; then
    ptop "COMPILING BIHALOFIT" || return 1
  else
    echo "  COMPILING BIHALOFIT"
  fi
  (
    cd "$package" || exit 1
    export LD_LIBRARY_PATH="${ROOTDIR}/.local/lib:${CONDA_PREFIX:?}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
    make clean && make -j "${MNT:-1}" all "PYTHON=$python"
  ) >>"${OUT1:-/dev/stdout}" 2>>"${OUT2:-/dev/stderr}" || return 1
  if typeset -f pbottom >/dev/null 2>&1; then
    pbottom "COMPILING BIHALOFIT" || return 1
  else
    echo "  COMPILING BIHALOFIT DONE"
  fi
}

if ! _bihalofit_compile; then
  unset -f _bihalofit_compile
  return 1
fi
unset -f _bihalofit_compile
return 0
