#!/bin/bash
# p10 oracle part 3: LS arms re-run after the exact-prefill-state fix, then all compares. usage: ls_oracle3.sh [NTOK] [NIT] [LSMID]
NTOK=${1:-640}; NIT=${2:-4}; LSMID=${3:-400}; O=$A126/p10/ls
BASE="E126_S=1 E126_AUTO=$A126/p3/bench126s_rtx.json:auto_max E98T_MARGIN=4"
run() { tag=$1; arm=$2; shift 2; env $BASE "$@" python -u $E126C/kvt126.py eng $arm $O/$tag.pt $NTOK $NIT 2>&1 | grep -E "arm|Error|error|Traceback|ls126" | tail -4 | cut -c1-300; }
run lsinf K3S20 E126_LS=1000000000
run lsmid K3S20 E126_LS=$LSMID E126_LSCHK=1
python $E126C/lscmp.py $O/s20.pt $O/ls1.pt "LS=1 vs S20 arm (must be equal)"
python $E126C/lscmp.py $O/f32.pt $O/lsinf.pt "LS=inf vs K3F32 arm (must be equal)"
python $E126C/lscmp.py $O/f32.pt $O/lsmid.pt "LS=$LSMID vs K3F32 (equal until the switch)"
python $E126C/lscmp.py $O/s20.pt $O/lsmid.pt "LS=$LSMID vs S20 arm (diverges)"
