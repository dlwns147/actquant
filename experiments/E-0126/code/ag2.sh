# E-0126 p8: reference = engine with ieee-fp32 Triton attention (E98T_ATT=j); test current tf32 Triton and a variant against it.  ag2.sh <arm> <tag> "<variant env>" [N] [T]
arm=$1; tag=$2; VAR=$3; N=${4:-128}; T=${5:-2048}; mkdir -p $A126/p8
BASE="E126_S=1 E126_AUTO=$A126/p3/bench126s_rtx.json:auto_max"
[ -f $A126/p8/${tag}_gen.json ] || env $BASE E98T_ATT=j python -u $E126C/agree126.py $arm $A126/p8/${tag}_gen.json gen none $N $T 2>&1 | grep -E "agree|Error|error" | tail -3
env $BASE python -u $E126C/agree126.py $arm $A126/p8/${tag}_tf32.json force $A126/p8/${tag}_gen.json $N $T 2>&1 | grep -E "agree|Error|error" | tail -3 | cut -c1-330
env $BASE $VAR python -u $E126C/agree126.py $arm $A126/p8/${tag}_var.json force $A126/p8/${tag}_gen.json $N $T 2>&1 | grep -E "agree|Error|error" | tail -3 | cut -c1-330
