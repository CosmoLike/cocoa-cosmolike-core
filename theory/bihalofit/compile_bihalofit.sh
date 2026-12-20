#!/bin/bash
# Source from an activated Cocoa directory. The Makefile builds the Python extension.
if [[ -n "${IGNORE_BIHALOFIT_CODE:-}" || -n "${IGNORE_COSMOLIKE_CODE:-}" ]]; then
  return 0
fi

_bihalofit_compile() {
  local package python
  if [[ -z "${ROOTDIR:-}" ]]; then
    echo "BiHalofit compile needs an active Cocoa ROOTDIR" >&2
    return 1
  fi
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
  ( cd "$package" && make all "PYTHON=$python" ) \
    >>"${OUT1:-/dev/stdout}" 2>>"${OUT2:-/dev/stderr}" || return 1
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
