#!/bin/bash
# kw332.sh q179c50V_w322_1 (owed 24; through gs14b.sh GPU kw332.sh q179c50V_w322_1) = k317e.sh (read at run time, not edited) taking this spec name in the place of q179c50V_fQ1..8: paired replay with an exact-state
# reference, refill317.py (every row here has 8 slots = period 9, as the G rows on file), verify317.py after it, no fold probe (E300_CHK unset). Files as k317e.sh. Never replaces a file
C=$(cd "$(dirname "$0")" && pwd); t=$(<$C/k317e.sh); a='q179c50V_fQ[1-8])'; [[ $t == *"$a"* ]] || { echo "kw332: k317e.sh has changed"; exit 2; }
unset E300_CHK E317_ALL RF_SLOTS
exec bash -c "${t//"$a"/'q179c50V_w332_[1-9])'}" $C/kw332.sh "$@"
