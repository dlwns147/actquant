#!/bin/bash
# q9_gpu.sh STAGE [..] (inside sjobcmd194.sh's container: env187 loaded, cwd E-0191). Every step is skipped if its output exists (restart = same command).
#   exact | rsr | law WIDTH [none] | gate8 A2F|none | low | refit | report        env LOSS: the added-loss array 'file.npz:key' (default: the 4B's A2F, a STAND-IN for the 9B)
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments; H=$C/E-0194/code; Q=$A/E-0194/q9
[ "$E170_DM" = 1 ] || exit 2
LOSS=${LOSS:-$A/E-0191/out/coef/RES78.npz:A2F}
export M4B=$Q/q35_9b_w4awqclipstd_bf16 W4Q=$Q/w4-awqclipstd-packed.safetensors E190_TAB=$Q/rsr/rsr_table_all.npz E190_LAM=32
export PYTHONPATH=$C/E-0190/code:$C/E-0191/code:$H:${PYTHONPATH:-}
mkdir -p $Q/logs $Q/law $Q/coef $Q/rsr $Q/exact
die() { tail -n 25 $1 | cut -c1-500; echo "FAILED ($1)"; exit 1; }
rows() { python3 -c "import json;print(len(json.load(open('$1'))['rows']))"; }
specs() { [ -f $Q/specs/rsr.json ] || python3 $H/q9_mk.py || exit 3; }
fit() { Q9_LOSS=$1 python3 -u $H/q9_fit.py "${@:2}" || exit 4; }
# one PLAN CONSTLABEL SPEC(law|gate) LOSSARG(NONE|file:key) COEF(ZERO|name)
one() { local P=$1 CL=$2 S=$3 X=$4 CO=$5 T=none EV=8; [ $X = NONE ] || T=${X##*:}; [ $S = gate ] && EV=32
  local O=$Q/law/$P.$CL.$S.$T.jsonl L=$Q/logs/law_$P.$CL.$S.$T.log
  [ -f $O.gain.npz ] && { echo "$P.$CL.$S.$T done before"; return; }
  [ $CO = ZERO ] || CO=$Q/coef/$CO.$T
  E168_PLAN=$Q/plans/$P.pt E191_CMP=$CO E191_EVERY=$EV Q9_LOSS=$X E93_MF=$(rows $Q/specs/$S.json) python -u $H/q9_run.py $H/q9_law.py --spec $Q/specs/$S.json --out $O > $L 2>&1 || die $L
  grep "\[q9\]\|brn11\]\|cmp191\]\|br185\] done\|q9law" $L | cut -c1-300; echo "$P.$CL.$S.$T ok"; }
# uniform PLAN LOSSARG: ZERO, pass 1, pass 2 on the law texts
uniform() { local P=$1 X=$2 T=none; [ $X = NONE ] || T=${X##*:}
  one $P ZERO law $X ZERO
  [ -f $Q/coef/${P}p1.${T}_cmp.npz ] || fit $X const $P 1
  one $P p1 law $X ${P}p1
  [ -f $Q/coef/${P}u.${T}_cmp.npz ] || fit $X const $P 2
  one $P u law $X ${P}u; }
case $1 in
 exact) specs
   L=$Q/logs/exact_hf.log; [ -f $Q/exact/hf.json ] || python -u $H/q9_exact.py hf > $L 2>&1 || die $L
   L=$Q/logs/exact_eng.log; E170_DM=0 E168_PLAN=$Q/plans/U32.pt E93_MF=4 python -u $H/q9_run.py $H/q9_exact.py eng > $L 2>&1 || die $L
   grep "\[q9\]\|q9exact\]" $L | cut -c1-1500;;
 rsr) specs; [ -f $E190_TAB ] && { echo "rsr table done before"; exit 0; }
   L=$Q/logs/rsr.log; E168_PLAN=$Q/plans/U4.pt E93_MF=24 python -u $H/q9_run.py $H/q9_rsr.py --spec $Q/specs/rsr.json --out $Q/rsr/rec.jsonl --no-graph > $L 2>&1 || die $L
   grep "\[q9\]\|q9rsr\]\|br185\] done" $L | cut -c1-300;;
 law) specs; [ -f $E190_TAB ] || exit 3; X=$LOSS; [ "${3:-}" = none ] && X=NONE; uniform U$2 $X;;
 refitw) specs; [ -f $Q/coef/U$2r.none_cmp.npz ] || Q9_LOSS=NONE python3 -u $H/refit9b.py make $2 || exit 4; one U$2 r law NONE U$2r;;
 gate8) specs; X=$LOSS; [ $2 = none ] && X=NONE; one U8 u gate $X U8u;;
 low) specs; [ -f $Q/plans/A2p.pt ] && [ -f $Q/coef/A2pc.${LOSS##*:}_cmp.npz ] || fit $LOSS compose
   one A2p c law $LOSS A2pc; one A2p c gate $LOSS A2pc; fit $LOSS verdict c;;
 refit) specs; [ -f $Q/coef/A2pq.${LOSS##*:}_cmp.npz ] || fit $LOSS refit; one A2p q gate $LOSS A2pq; fit $LOSS verdict q;;
 report) fit $LOSS report;;
 *) echo "unknown stage $1"; exit 2;;
esac
