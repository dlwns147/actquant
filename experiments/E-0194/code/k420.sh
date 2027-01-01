#!/bin/bash
# k420.sh JOB.. (step 420; gs14d.sh GPU k420.sh JOB..) = k413.sh with the slots of step 409 (60) for KOR logic (q179kp*), 100 for the rest; one pass gives answers (b/JOB.jsonl) and peak
C=$(cd "$(dirname "$0")" && pwd); b=0; for j in "$@"; do case $j in q179kp*) s=60;; *) s=100;; esac; RF_SLOTS=$s bash $C/k413.sh $j || b=1; done; exit $b
