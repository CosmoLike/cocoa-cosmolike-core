#!/bin/bash
# Remove only the link this module owns; leave any other target untouched.
_bihalofit_stop() {
  local link package target
  if [[ -z "${ROOTDIR:-}" ]]; then
    echo "BiHalofit stop needs an active Cocoa ROOTDIR" >&2
    return 1
  fi
  link="${ROOTDIR%/}/cobaya/cobaya/theories/bihalofit"
  package="${ROOTDIR%/}/external_modules/code/${COSMOLIKE_NAME:-cosmolike_core}/theory/bihalofit"
  [[ -L "$link" ]] || return 0
  target=$(readlink "$link")
  if [[ "$target" != "$package" ]]; then
    echo "Leaving unowned BiHalofit link untouched: $link -> $target" >&2
    return 0
  fi
  rm -f "$link"
}

if ! _bihalofit_stop; then
  unset -f _bihalofit_stop
  return 1
fi
unset -f _bihalofit_stop
return 0
