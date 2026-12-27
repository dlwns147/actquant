#!/bin/bash
# run164f.sh f169_NN ..: run164.sh with the fresh-text specs of pair169.py let through; everything else (driver joint164.py, settings, checks) is run164.sh as it stands
C=$(cd "$(dirname "$0")" && pwd); a='f164_[0-9][0-9]|'; t=$(cat $C/run164.sh); [[ $t == *"$a"* ]] || { echo "run164.sh changed: no $a"; exit 3; }
exec bash -c "${t/"$a"/"f169_[0-9][0-9]|$a"}" run164f "$@"
