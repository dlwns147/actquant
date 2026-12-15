#!/bin/bash
# E-0126 p10 step 1 oracle chain (gs15 GPU, inside aqrl_main via job126.sh): K3-LS20 vs the fp32 arm / the S20 arm.  usage: ls_oracle.sh [NTOK=640] [NIT=4] [LSMID=400]
NTOK=${1:-640}; NIT=${2:-4}; LSMID=${3:-400}; O=$A126/p10/ls; mkdir -p $O
BASE="E126_S=1 E126_AUTO=$A126/p3/bench126s_rtx.json:auto_max E98T_MARGIN=4"
[ -f $A126/plans/plan_F32.pt ] || python $E126C/mkplanf32.py $A126/plans/plan_S20.pt $A126/plans/plan_F32.pt
run() { tag=$1; arm=$2; shift 2; env $BASE "$@" python -u $E126C/kvt126.py eng $arm $O/$tag.pt $NTOK $NIT 2>&1 | grep -E "arm|Error|error|Traceback|ls126" | tail -4 | cut -c1-300; }
run s20 K3S20
run ls1 K3S20 E126_LS=1
run f32 K3F32 E126_AUTO=
run lsinf K3S20 E126_LS=1000000000
run lsmid K3S20 E126_LS=$LSMID E126_LSCHK=1
python $E126C/lscmp.py $O/s20.pt $O/ls1.pt "LS=1 vs S20 arm (must be equal)"
python $E126C/lscmp.py $O/f32.pt $O/lsinf.pt "LS=inf vs K3F32 arm (must be equal)"
python $E126C/lscmp.py $O/f32.pt $O/lsmid.pt "LS=$LSMID vs K3F32 (equal until the switch)"
python $E126C/lscmp.py $O/s20.pt $O/lsmid.pt "LS=$LSMID vs S20 arm (diverges)"
