#!/bin/bash
# run191c17.sh ktest | zero | law NAME [PLAN] | free NAME K: step 17c, the compensated write (cmp191.py). Constants calls/coef/NAME_cmp.npz (mkcmp.py). Text and logs on the project disk (calls/, git-ignored)
#  zero       constants ZERO, HX1017, the 200 rows of E-0190's RSR_0 in their order, first 300 tokens: must equal the saved text bit for bit
#  law NAME   the law of one write measured again with the constants NAME: spec sp_PLAN.json of step 10b, brn12_191.py -> calls/law_out/NAME.jsonl.gain.npz (then mkcmp.py PLAN NEW --iter NAME)
#  free NAME K  the 200 prompts of E-0190, seed set K (0 / 1), to 16,384 tokens, on the plan the constants were made for
set -u; cd /SSD/actquant_rloop/E-0191; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments; O=$C/E-0191/calls; [ "$E170_DM" = 1 ] || exit 2; mkdir -p $O/law_out $O/c_out $O/joblogs $O/coef
export E190_LAM=32 PYTHONPATH=$C/E-0190/code:$C/E-0191/code:${PYTHONPATH:-}; export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-/tmp/triton_191c}; P=$C/E-0191/code
plan() { case $1 in HX1017) echo $A/E-0183/plans/HX1017.pt;; DB7) echo $A/E-0189/plans/DB7.pt;; HG7|W5S|W5E) echo $A/E-0190/plans/$1.pt;; *) exit 3;; esac; }
of() { python3 -c "import numpy as np; print(np.load('$O/coef/$1_cmp.npz')['plan'])"; }
rows() { python3 -c "import json; print(len(json.load(open('$1'))['rows']))"; }
fail() { tail -n 20 $1 | cut -c1-600; exit 1; }
k=$1; x=${2:-ZERO}
case $k in
ktest) export E168_PLAN=$(plan HX1017); python -u $P/cmp191.py ktest 2>&1 | tail -12; exit ${PIPESTATUS[0]};;
zero) L=$O/joblogs/c17_zero.log; S=/tmp/c17_zero.json; [ -f $O/coef/ZERO_cmp.npz ] || python3 $P/mkcmp.py ZERO
  python3 -c "import json; s=json.load(open('$A/E-0190/specs/dRSR_0.json')); [r.update(n_end=300) for r in s['rows']]; json.dump(s, open('$S','w'))"
  E191_CMP=ZERO E93_MF=$(rows $S) E168_PLAN=$(plan HX1017) python -u $P/cmp191.py --spec $S --out $O/c_out/zero.jsonl > $L 2>&1 || fail $L
  python3 - <<PY || exit 4
import json
r=lambda f:[json.loads(l) for l in open(f)]; A={x['rid']:x for x in r('$A/E-0190/out/d/RSR_0.jsonl')}; B=r('$O/c_out/zero.jsonl'); sp=[]
for x in B:
    g,h=x['gen'],A[x['rid']]['gen'][:300]; n=next((i for i in range(min(len(g),len(h))) if g[i]!=h[i]),None if len(g)==len(h) else min(len(g),len(h)))
    if n is not None or x['st']!=A[x['rid']]['st'][:len(x['st'])]: sp.append((x['rid'],n))
print(f"[zero] {len(B)-len(sp)} of {len(B)} rows identical in text and in the saved log-probs, tokens {min(len(x['gen']) for x in B)}-{max(len(x['gen']) for x in B)}; first differences {sp[:6]}"); raise SystemExit(bool(sp) or len(B)!=200)
PY
  ;;
law) p=$(of $x); [ $p = any ] && p=${3:?plan}; L=$O/joblogs/c17_law_$x.log; S=specs/sp_$p.json; E191_CMP=$x E93_MF=$(rows $S) E168_PLAN=$(plan $p) python -u $P/brn12_191.py --spec $S --out $O/law_out/$x.jsonl > $L 2>&1 || fail $L;;
free) p=$(of $x); [ $p = any ] && p=HX1017; case $p in HX1017) s=RSR;; DB7) s=DBR;; *) s=$p;; esac; L=$O/joblogs/c17_free_${x}_$3.log; S=$A/E-0190/specs/d${s}_$3.json; E191_CMP=$x E93_MF=$(rows $S) E168_PLAN=$(plan $p) python -u $P/cmp191.py --spec $S --out $O/c_out/${x}_$3.jsonl > $L 2>&1 || fail $L;;
*) exit 5;;
esac
grep "brn11\|cmp191\]\|br190\] rsr\|br185\] done" $L | tail -5 | cut -c1-500; echo "$k $x ok"
