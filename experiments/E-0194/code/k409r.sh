#!/bin/bash
# k409r.sh SPEC.. (step 409) = k368.sh (PM-KVQ's rows, joint184 | joint214) with 60 slots, the count of every arm of the step
export RF_SLOTS=60; exec bash "$(dirname "$0")/k368.sh" "$@"
