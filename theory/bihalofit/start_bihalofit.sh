#!/bin/bash
# Source after start_cocoa has selected the core; this module owns its link.
if [[ -n "${IGNORE_BIHALOFIT_CODE:-}" || -n "${IGNORE_COSMOLIKE_CODE:-}" ]]; then
  return 0
fi

_bihalofit_start() {
  local package link target
  if [[ -z "${ROOTDIR:-}" ]]; then
    echo "BiHalofit start needs an active Cocoa ROOTDIR" >&2
    return 1
  fi
  package="${ROOTDIR%/}/external_modules/code/${COSMOLIKE_NAME:-cosmolike_core}/theory/bihalofit"
  link="${ROOTDIR%/}/cobaya/cobaya/theories/bihalofit"
  if [[ ! -d "$package" || ! -d "${ROOTDIR%/}/cobaya/cobaya/theories" ]]; then
    echo "BiHalofit start needs its core package and Cobaya theories directory" >&2
    return 1
  fi
  if [[ -L "$link" ]]; then
    target=$(readlink "$link")
    if [[ "$target" == "$package" ]]; then
      return 0
    fi
    echo "BiHalofit link points to an old or different package: $link -> $target" >&2
    return 1
  fi
  if [[ -e "$link" ]]; then
    echo "BiHalofit link path is already occupied: $link" >&2
    return 1
  fi
  ln -s "$package" "$link"
}

if ! _bihalofit_start; then
  unset -f _bihalofit_start
  return 1
fi
unset -f _bihalofit_start
return 0
