#!/bin/bash
# t357.sh SPEC (container, through gs14c.sh; step 355): k357.sh (exact prompt rule + step 346's fast path) with 3 slots, as g355.sh ran q179ygk1G / H through k355.sh, so the texts must be the same bit for bit (cmp357.py on the host)
C=$(cd "$(dirname "$0")" && pwd); RF_SLOTS=3 bash $C/k357.sh "$@"
