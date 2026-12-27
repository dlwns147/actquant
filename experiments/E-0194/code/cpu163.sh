# cpu163.sh: body for gs14cpu.sh ('source $C/cpu163.sh codec alloc ledger kernel family gdry build' | 'source $C/cpu163.sh glue'): environment of the engine for the CPU tests of step 163, as cpu159b.sh
export E170_DM=1 E190_LAM=32 E190_EPS=0.2 E168_PLAN=$A/E-0194/U8.pt E191_CMP=U8h E194_PLANB=$A/E-0183/plans/HX1017.pt E194_CMPB=HX1017_u2 E93_MF=10 E194_COPY=0 MKL_NUM_THREADS=8
f() { grep -v "^\[d170\]\|^\[ls126\]\|FutureWarning\|No CUDA runtime\|^\[sw194\]" | cut -c1-1100; }
if [ "$1" = glue ]; then      # joint159.py's own CPU test on both stores: every KV block after every step, ledger, widths, conversions the same
 export E93_MF=4 J115_CHK=1; r=0
 for m in 0 1; do mkdir -p /tmp/g163_$m; PKV163=$m P163_KV=/tmp/g163_$m python -u $C/joint163.py --base joint159.py cpu159 > /tmp/g163_$m/log 2>&1 || r=1; f < /tmp/g163_$m/log | grep -v "^\[s158\] row" | tail -n $((m*25+6)); done
 python - <<'P' || r=1
import json,numpy as np
a,b=(json.load(open(f'/tmp/g163_{m}/kv.json')) for m in(0,1));p,q=(dict(np.load(f'/tmp/g163_{m}/c159.jsonl.j107.npz')) for m in(0,1));k=[x for x in p if x!='ks' and p[x].dtype!=object];d=[x for x in k if not np.array_equal(p[x],q[x])];n=sum(a[x]!=b[x] for x in a);print('[glue] KV blocks, crc of the decoded values after each block:',len(a),'compared,',n,'differ; ledger, widths, last tokens, conversions differ in',d);assert a.keys()==b.keys() and len(a)>20 and not n and not d;print('[glue] both stores the same PASS')
P
 [ $r = 0 ] && echo "cpu163 glue PASS" || echo "cpu163 glue FAIL"; exit $r
fi
python -u $C/cpu163.py "$@" 2>&1 | f; exit ${PIPESTATUS[0]}
