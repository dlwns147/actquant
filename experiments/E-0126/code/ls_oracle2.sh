#!/bin/bash
# p10 oracle part 2 (re-run of the f32 arm + compares). usage: ls_oracle2.sh [NTOK] [NIT] [LSMID]
NTOK=${1:-640}; NIT=${2:-4}; LSMID=${3:-400}; O=$A126/p10/ls
BASE="E126_S=1 E126_AUTO= E98T_MARGIN=4"
env $BASE python -u $E126C/kvt126.py eng K3F32 $O/f32.pt $NTOK $NIT 2>&1 | grep -E "arm|Error|error|Traceback" | tail -4 | cut -c1-300
python $E126C/lscmp.py $O/f32.pt $O/lsinf.pt "LS=inf vs K3F32 arm (must be equal)"
python $E126C/lscmp.py $O/f32.pt $O/lsmid.pt "LS=$LSMID vs K3F32 (equal until the switch)"
