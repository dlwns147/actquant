#!/bin/bash
# k367s.sh SPEC.. (step 367 smoke): k367.sh with as many slots as the smoke specs have rows (4)
RF_SLOTS=4 exec bash "$(cd "$(dirname "$0")" && pwd)"/k367.sh "$@"
