#!/bin/bash
# send211.sh gs14|slurm HOURS "NOTE" SPEC (from rloop/) = send.sh (text read when it starts, not edited) with setcheck211.py and arm B of step 211 (k211.sh)
C=$(cd "$(dirname "$0")" && pwd); s=$(<$C/send.sh); s=${s//'cd "$(dirname "$0")/../../.."'/'cd "'$C'/../../.."'}; s=${s//setcheck.py \$s/setcheck211.py \$s}; s=${s//'in X) k=k194.sh;;'/'in B) k=k211.sh;; X) k=k194.sh;;'}
for w in "cd \"$C/../../..\"" 'setcheck211.py $s' 'B) k=k211.sh'; do [[ $s == *"$w"* ]] || { echo "send211: send.sh has changed ($w)"; exit 2; }; done
exec bash -c "$s" send211 "$@"
