#!/bin/bash
# send210.sh gs14|slurm HOURS "NOTE" SPEC (from rloop/) = send.sh (text read when it starts, not edited) with setcheck210.py and arm T of step 210 (k210.sh)
C=$(cd "$(dirname "$0")" && pwd); s=$(<$C/send.sh); s=${s//'cd "$(dirname "$0")/../../.."'/'cd "'$C'/../../.."'}; s=${s//setcheck.py \$s/setcheck210.py \$s}; s=${s//'in X) k=k194.sh;;'/'in T) k=k210.sh;; X) k=k194.sh;;'}
for w in "cd \"$C/../../..\"" 'setcheck210.py $s' 'T) k=k210.sh'; do [[ $s == *"$w"* ]] || { echo "send210: send.sh has changed ($w)"; exit 2; }; done
exec bash -c "$s" send210 "$@"
