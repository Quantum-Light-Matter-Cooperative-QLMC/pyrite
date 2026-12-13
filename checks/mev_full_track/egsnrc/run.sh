#!/bin/bash
# One EGSnrc input per private user directory. Run inside an approved CPU job.
set -euo pipefail
: "${HEN_HOUSE:?}" "${EGS_CONFIG:?}" "${EGS_HOME:?}" "${EGS_SLAB_BINARY:?}"
mkdir -p "$EGS_HOME/pyrite_slab"
cp "$1" "$EGS_HOME/pyrite_slab/request.egsinp"
cd "$EGS_HOME/pyrite_slab"
"$EGS_SLAB_BINARY" -a pyrite_slab -e "$EGS_HOME" -H "$HEN_HOUSE" -i request
