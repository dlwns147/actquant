#!/bin/bash
# t370.sh SPEC (container, through gs14d.sh): q179xs1O (slow form) and q179xf1O (fast path) in 3 slots = parity of arm O's fast path (cmp357.py xs1O xf1O on the host); any other spec = k365o.sh as it is
C=$(cd "$(dirname "$0")" && pwd); case $1 in q179xs*) export K361_SLOW=1 RF_SLOTS=3;; q179xf*) export RF_SLOTS=3;; esac; bash $C/k365o.sh "$@"
