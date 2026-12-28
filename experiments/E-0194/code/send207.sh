#!/bin/bash
# send207.sh gs14|slurm HOURS "NOTE" SPEC (from rloop/) = send.sh (text read when it starts, not edited) with setcheck207.py and arm V (k207.sh)
C=$(cd "$(dirname "$0")" && pwd); s=$(<$C/send.sh); s=${s//'cd "$(dirname "$0")/../../.."'/'cd "'$C'/../../.."'}; s=${s//setcheck.py \$s/setcheck207.py \$s}; s=${s//'in X) k=k194.sh;;'/'in V) k=k207.sh;; X) k=k194.sh;;'}
for w in "cd \"$C/../../..\"" 'setcheck207.py $s' 'V) k=k207.sh'; do [[ $s == *"$w"* ]] || { echo "send207: send.sh has changed ($w)"; exit 2; }; done
exec bash -c "$s" send207 "$@"
