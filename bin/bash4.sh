#!/usr/bin/env bash
# Stop a script that needs bash 4 (declare -A, mapfile) and runs under an older
# one. macOS ships bash 3.2, and without this the script fails a few lines in,
# on `declare: -A: invalid option`. Source it first, before anything that
# needs bash 4.
(( BASH_VERSINFO[0] >= 4 )) || {
  echo "${0##*/}: needs bash 4 or newer, found $BASH_VERSION. On macOS: brew install bash, and put it first in PATH" >&2
  exit 1
}
