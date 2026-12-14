#!/bin/bash
# E-0121 p1 (1)/(2) known answers on the 20 smoke items (k 0, fp32 state, E113_CHECK + E121_CHECK):
#  a) static K-b through the new mixed-KV code == the existing uniform path (E-0113 vllm113 bits b) at M 96 MB, cap 6,144 (the fallback fires), b = 4, 3, 2
#  b) PK432 with no cap (never leaves 4 b) == K4 static (mixed code), cap 2,048
#  c) run121 PK == E-0118 run118 PK (copied runner path) at M 96, cap 4,096; d) scorer runs on the a) rows.
export TRITON_CACHE_DIR=/tmp/triton E113_CHECK=1 E121_CHECK=1
S=ka; rm -rf $S; mkdir -p $S/logs; I="--items items/smoke20.json --k 0 --max-seqs 32 --util 0.85"
r() { T=$1; shift; echo "== $(date +%T) $T"; python -u code/run121.py "$@" $I --tag $T > $S/logs/$T.log 2>&1; echo "rc $? $(grep -h '\[run121\] done' $S/logs/$T.log | cut -c1-400)"; }
for b in 4 3 2; do r K${b}m --kv K$b --mb 96 --cap 6144 --out $S/a; r REF${b}m --kv REF$b --mb 96 --cap 6144 --out $S/a; python code/cmp121.py $S/a/K${b}m_pm.jsonl $S/a/REF${b}m_pm.jsonl | tee -a $S/cmp.log; done
r PK432n --kv PK432 --mb 0 --cap 2048 --out $S/b; r K4n --kv K4 --mb 0 --cap 2048 --out $S/b; python code/cmp121.py $S/b/PK432n_pm.jsonl $S/b/K4n_pm.jsonl | tee -a $S/cmp.log
r PKm --kv PK --mb 96 --cap 4096 --out $S/c
echo "== run118 PK"; python -u code/run118.py --arm PK --mb 96 --cap 4096 --items items/smoke20.json --k 0 --max-seqs 32 --util 0.85 --res code/reservation.json --out $S/c118 > $S/logs/run118PK.log 2>&1; echo "rc $?"
python code/cmp121.py $S/c/PKm_pm.jsonl $S/c118/PK_pm.jsonl | tee -a $S/cmp.log
(source code/env121s.sh; cd /SSD/actquant_rloop/E-0121 && python code/score121.py $S/a/K3m_pm.jsonl --out $S/pu_K3m.jsonl) 2>&1 | tail -1
grep -h '"v121"' $S/*/timing_*.jsonl | python -c "import json,sys; [print(r['arm'], r['v121'], r['e113']['check_ok'], r['e113']['check_fail'], r['e113']['evict_rows']) for r in map(json.loads, sys.stdin)]"
python - <<'PY'
import glob, json
ok = True; out = []
for l in open('ka/cmp.log'):
    r = json.loads(l); out.append(r); ok &= r['equal'] == r['n'] == 20 and r['only_a'] == r['only_b'] == 0
for f in glob.glob('ka/*/timing_*.jsonl'):
    t = json.loads(open(f).readline()); v = t.get('v121') or {}; e = t.get('e113') or {}
    ok &= v.get('over_rows', 0) == 0 and v.get('grid_fail', 0) == 0 and e.get('check_fail', 0) == 0
ev = [r['rows_with_eviction'] for r in out[:3]]
ok &= all(x > 0 for x in ev)                                   # the fallback must have fired in a)
open('ka/PASS' if ok else 'ka/FAIL', 'w').write(json.dumps(dict(cmp=out, evicted_rows_a=ev)))
print('KA', 'PASS' if ok else 'FAIL', ev)
PY
echo "== done $(date +%T)"
