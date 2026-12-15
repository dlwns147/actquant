#!/bin/bash
# p10 oracle part 4: switch position exactness (LS = 300 / 500 first_diff shifts by exactly 200 vs LS 300 -> 500) + join-vs-reencode bytes. usage: ls_oracle4.sh [NTOK] [NIT]
NTOK=${1:-640}; NIT=${2:-4}; O=$A126/p10/ls
BASE="E126_S=1 E126_AUTO=$A126/p3/bench126s_rtx.json:auto_max E98T_MARGIN=4"
run() { tag=$1; arm=$2; shift 2; env $BASE "$@" python -u $E126C/kvt126.py eng $arm $O/$tag.pt $NTOK $NIT 2>&1 | grep -E "arm|Error|error|Traceback|ls126" | tail -3 | cut -c1-300; }
run ls300 K3S20 E126_LS=300 E126_LSCHK=1
run ls500 K3S20 E126_LS=500
python $E126C/lscmp.py $O/f32.pt $O/ls300.pt "LS=300 vs K3F32"
python $E126C/lscmp.py $O/f32.pt $O/ls500.pt "LS=500 vs K3F32"
