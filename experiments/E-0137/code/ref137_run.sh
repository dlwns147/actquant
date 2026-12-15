#!/bin/bash
# E-0137 reference runs (launch_3 issue 1), inside gs15 aqrl_main. usage: ref137_run.sh <gpu> <TAG:side> ...   side old = UNMODIFIED E-0128 p12 worker p12acc.sh (mode J, ITEMS=e137_ref2.json, seed 0; TAG lines in /SSD/actquant_rloop/E-0128/p12/accjobs.txt),
# side new = the E-0137 worker e137acc.sh (accjobs_ref.txt). Each run is wrapped by ref_ident.py pre (run-time prompt ids + checkpoint identity) and post (identity unchanged, prompt_len == n_in, engine line). Ident files: E-0132/refid137/<TAG>.json
G=$1; shift; X=/SSD/actquant_rloop/E-0132; R=/SSD/actquant_rloop/E-0128; E=/SSD/actquant_rloop/E-0137; MODEL=/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16; cd $X || exit 1; mkdir -p refid137
for TS in "$@"; do TAG=${TS%%:*}; SIDE=${TS##*:}
  (source $R/code125/env128a.sh; python3 $E/code/ref_ident.py pre $TAG items/e137_ref2.json $MODEL refid137/$TAG.json) || exit 21
  if [ $SIDE = old ]; then
    # launch_4 issue 2: p12acc.sh stays UNMODIFIED; an exported bash function `python` sends only its run131.py call through idwrap131.py (the score step and everything else pass through)
    python(){ if [ "$1" = -u ] && [[ "$2" == *run131.py ]]; then command python -u /SSD/actquant_rloop/E-0137/code/idwrap131.py "$@"; else command python "$@"; fi; }; export -f python
    ITEMS=e137_ref2.json bash $R/p12/p12acc.sh $G $TAG; PM=acc12/${TAG}_pm.jsonl; LG=logs12/p12acc_$TAG.log; unset -f python
  else JOBS=$E/accjobs_ref.txt OUTD=acc137ref bash $E/code/e137acc.sh $G $TAG; PM=acc137ref/${TAG}_pm.jsonl; LG=logs137/acc_$TAG.log; fi
  rc=$?; echo "worker $TAG rc $rc"; [ $rc = 0 ] || exit $rc
  (source $R/code125/env128a.sh; python3 $E/code/ref_ident.py post $TAG refid137/$TAG.json $PM $LG) || exit 22
done
