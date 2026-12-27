# cpu164p.sh: body for gs14cpu.sh ('source $C/cpu164p.sh spec codec alloc ledger kernel gdry build' | '... glue'); settings of cpu164.sh
export E170_DM=1 E190_LAM=32 E190_EPS=0.2 E168_PLAN=$A/E-0194/U8.pt E191_CMP=U8a E194_PLANB=$A/E-0194/A2.pt E194_CMPB=A2 E93_MF=8 E194_COPY=0 MKL_NUM_THREADS=8
f() { grep -v "^\[d170\]\|^\[ls126\]\|FutureWarning\|No CUDA runtime\|^\[sw194\]" | cut -c1-1100; }
if [ "$1" = glue ]; then      # joint164.py's own CPU test (stub of the model, all its checks) on both stores; every output file the same
 export J157_CRC=1 J115_CHK=1; r=0
 for m in 0 1; do D=/tmp/g164_$m; mkdir -p $D/t$$; TMPDIR=$D/t$$ PKV164=$m python -u $C/joint164p.py --base joint164.py --tap cpu164 > $D/log 2>&1 || r=1; f < $D/log | grep -v "^\[s158\] row\|^\[j107\] row" | tail -n $((m*32+5)); q=($(find $D/t$$ -name 'c164p.jsonl.u164.npz')); [ ${#q[@]} = 1 ] || { echo "outputs of run $m: ${#q[@]}"; r=1; }; cp ${q[0]%.u164.npz}.* $D/; echo "[glue] run $m: $(grep -c '^\[pkv164\] packed KV store' $D/log) packed store made; outputs ${q[0]}"; done
 python - <<'P' || r=1
import glob,os,numpy as np
n=bad=0
for f in sorted(glob.glob('/tmp/g164_0/c164p.jsonl.*.npz')):
    a,b=(dict(np.load(f.replace('g164_0',f'g164_{m}'),allow_pickle=True)) for m in(0,1));d=[k for k in a if not (np.array_equal(a[k],b[k],equal_nan=True) if a[k].dtype.kind=='f' else np.array_equal(a[k],b[k]))];n+=len(a);bad+=len(d);print('[glue]',os.path.basename(f),len(a),'arrays, differ:',[(k,int((a[k]!=b[k]).sum()) if a[k].shape==b[k].shape and a[k].dtype!=object else 'shape') for k in d])
    if 'ucrc' in a: print('[glue] crc of every KV unit after every block:',int((a['ucrc']!=0).sum()),'compared,',int((a['ucrc']!=b['ucrc']).sum()),'differ')
print('[glue]',n,'arrays,',bad,'differ');assert n>8
P
 [ $r = 0 ] && echo "cpu164p glue PASS" || echo "cpu164p glue FAIL"; exit $r
fi
python -u $C/cpu164p.py "$@" 2>&1 | f; exit ${PIPESTATUS[0]}
