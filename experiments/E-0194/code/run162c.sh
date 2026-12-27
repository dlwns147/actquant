#!/bin/bash
# run162c.sh s162z | s162zm | s162zr | s162zk | s162x | s162m | s162r | s162k | SPEC...: run162b.sh for refill162c.py: joint164 (KV units), joint164m (with middle widths) too. As run162b.sh: run162.sh with drivers joint161 (plan A2) and joint159m (middle widths) too, end-rule rows, packed KV store, finished rows kept. One GPU; outputs E-0194/b/NAME.jsonl* (leading b dropped), log E-0191/logs/SPEC.log; then mk162c.py check. A complete spec is not run again
#  SPEC = a spec with 'driver' and 'mf' in its head: mk162c.py queue. 'store': 'packed' in the head (queue --packed) or STORE=packed: through joint163.py, joint164 / joint164m: joint164p.py
#  smoke: s162z = joint164, s162zm = joint164m, s162x = joint161, s162m = joint159m: the refill run, two batches of the UNCHANGED driver, then check + same -> NAME SMOKE PASS / FAIL (specs: mk162c.py smoke164, smoke)
#         s162r (s162zr) = s162m (s162z) broken off at step 900 and started again on the rows kept (after s162m, s162z): formulas at every token, rows taken over -> s162r SMOKE PASS / FAIL
#         s162zk = HOOK, only when run164p.sh smoke164p has passed: s162zu (units alone) with refill on both stores: smoke163.py -> s162zk SMOKE PASS / FAIL
#         s162k = s162x with refill on the packed store against s162x (after s162x): smoke163.py -> s162k SMOKE PASS / FAIL
#  FINISHED ROWS: written one by one to /tmp/part162c/... on the node. Where a run fails or is ended (scancel, time limit: SIGTERM) they are copied ONCE to $A/E-0194/part162/NAME.<spec>.<time>.tar; THE SAME COMMAND, on any node, takes the newest of them and runs only the rest. Lost only when the node dies or the job gets SIGKILL first
#  The log is written on the node too and copied at the end (look at it while it runs: /tmp/log162c/ on the node). Kernel caches and their seeds as run162.sh (same places, KEY with the store)
set -u; A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; C=$X/E-0194/code; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || exit 2; O=$A/E-0194/b; SD=${T162_DIR:-$A/E-0194/triton162}; TD=/tmp/triton162; PT=${P162_DIR:-$A/E-0194/part162}; PL=/tmp/part162c; LG=/tmp/log162c; mkdir -p $O logs $TD $PL $LG; rc=0; nvidia-smi -L
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$X/E-0191/code:$X/E-0190/code:${PYTHONPATH:-} E194_COPY=0 PYTHONDONTWRITEBYTECODE=1; unset J157_CRC RF_MF RF_SAVE RF_STOP; ME=$(hostname)_$$; PY=; PD=; PN=; LF=; LT=; ST=; STORE=; P0=0
pt() { case $1 in U8) echo $A/E-0194/U8.pt;; A2) echo $A/E-0194/A2.pt;; HX1017) echo $A/E-0183/plans/HX1017.pt;; -) echo -;; *) return 3;; esac; }
ent() { find $1 -mindepth 1 -maxdepth 1 2>/dev/null | wc -l; }
unpack() { # KEY FOLDER: newest seed to FOLDER, if that is not there; whole or not at all
 local f t=$2.new_$ME; [ "${T162_SEED:-1}" = 0 ] || [ -e $2 ] && return 0; f=$(ls $SD/$1.*.tar.gz 2>/dev/null | sort -t. -k$(echo "$SD/$1" | tr -cd . | wc -c | awk '{print $1+2}')n | tail -1); [ -n "$f" ] || return 0
 mkdir $t && tar xzf "$f" -C $t 2>/dev/null && mv -nT $t $2 && [ ! -e $t ] && echo "[seed] $(basename $f) unpacked, $(ent $2) entries" || { rm -rf "$t"; echo "[seed] $(basename $f) not used"; }; return 0; }
pack() { # KEY FOLDER N0: a new seed when the folder grew and no seed has as much
 local n f t=$SD/.new_$1_$ME; n=$(ent $2); [ "${T162_SEED:-1}" = 0 ] || [ $n -le $3 ] && return 0; mkdir -p $SD 2>/dev/null || return 0; f=$SD/$1.$n.tar.gz; [ -e $f ] || [ -e $2/lock ] || [ $(ls $SD/$1.*.tar.gz 2>/dev/null | wc -l) -ge 4 ] && return 0
 tar czf $t --format=posix -C $2 . 2>/dev/null && mv -n $t $f && [ ! -e $t ] && echo "[seed] wrote $(basename $f), $(du -m $f | cut -f1) MB" || rm -f "$t"; return 0; }
rows() { ls $1 2>/dev/null | grep -c '^r[0-9]*\.gz$'; }
bring() { # once for a run that did not end well: log and finished rows off the node
 [ -n "$LF" ] && [ -f "$LF" ] && cp "$LF" "$LT"; LF=
 local n t; [ -n "$PD" ] || return 0; n=$(rows $PD); t=$PT/$PN.$(date +%s)_$ME.tar; [ $n -gt $P0 ] && mkdir -p $PT && tar cf $t.new --exclude='*.new' -C $PD . && mv -n $t.new $t && echo "[part] $n finished rows kept in $t: the same command goes on from there"; PD=; return 0; }
stop() { trap '' TERM INT; [ -n "$PY" ] && { kill $PY 2>/dev/null; for i in 1 2 3 4 5 6 7 8; do kill -0 $PY 2>/dev/null || break; sleep .5; done; kill -9 $PY 2>/dev/null; }; bring; exit 143; }
trap stop TERM INT; trap bring EXIT
run() { # SPEC old|new [NAME of the output]
 local j=$1 nm=${3:-$1} o p n0 e0 K G a b r f X3 x0 AT; o=$O/${nm#b}.jsonl; p=($(python3 -c "import json;d=json.load(open('specs/$j.json'));print(len(d['rows']),d['plan'],d['cmp'],d.get('plan2','-'),d.get('cmp2','-'),d['driver'],d['mf'],d.get('store','bf16'))")) || { echo "$j FAIL: no spec, or no driver / mf in it"; return 1; }
 [ $o.j107.npz -nt specs/$j.json ] && [ -f $o.info.json ] && grep -q "^\[j107\].*ALL CHECKS PASS" logs/$nm.log && { echo "$nm complete, kept"; return 0; }
 unset E194_PLANB E194_CMPB RF_SAVE; export E168_PLAN=$(pt ${p[1]}) E93_MF=${p[6]} E191_CMP=${p[2]} RF_STORE=${STORE:-${p[7]}}; [ -n "$E168_PLAN" ] || return 3; [ ${p[3]} = - ] || { export E194_PLANB=$(pt ${p[3]}) E194_CMPB=${p[4]}; [ -n "$E194_PLANB" ] || return 3; }
 G=$(nvidia-smi --query-gpu=name --format=csv,noheader -i ${CUDA_VISIBLE_DEVICES:-0} | head -1 | tr -cd 'A-Za-z0-9'); K=${p[5]}_${p[1]}_${p[3]}_$G; [ $RF_STORE = packed ] && K=pk_$K; export TRITON_CACHE_DIR=$TD/$K; unpack $K $TD/$K; unpack attn126c_$G ${E126_EXTDIR:-/tmp/attn126c_ext}_s; mkdir -p $TD/$K; n0=$(ent $TD/$K); e0=$(ent ${E126_EXTDIR:-/tmp/attn126c_ext}_s)
 X3=; x0=0; AT=attn163; case ${p[5]} in joint164|joint164m) AT=attn164;; esac
 [ $RF_STORE = packed ] && { X3=$(cd $C && python3 -c "import $AT as T,hashlib,os;print(hashlib.md5((T.HEAD+T.BODY+T.LAUNCH+os.environ.get('TORCH_CUDA_ARCH_LIST','8.9;12.0')).encode()).hexdigest()[:10])"); unpack ${AT}_$X3 /tmp/${AT}_ext_$X3; x0=$(ent /tmp/${AT}_ext_$X3); }
 if [ $2 = old ]; then a=$C/${p[5]}.py; else
  a="$C/refill162c.py --driver ${p[5]}"; [ $RF_STORE = packed ] && { export PKV163=1 PKV164=1; b=joint163.py; [ $AT = attn164 ] && b=joint164p.py; a="$C/$b --base refill162c.py --driver ${p[5]}"; }
  PN=$nm.$(md5sum < specs/$j.json | cut -c1-8)_$RF_STORE; PD=$PL/$PN; P0=0
  if [ $(rows $PD) = 0 ]; then f=$(ls -t $PT/$PN.*.tar 2>/dev/null | head -1); [ -n "$f" ] && mkdir -p $PD && { tar xf "$f" -C $PD && P0=$(rows $PD) && echo "[part] $P0 finished rows taken from $(basename $f)" || { echo "[part] $(basename $f) cannot be read, not used"; PD=$PD.$ME; }; }; fi
  mkdir -p $PD; export RF_SAVE=$PD; fi
 LF=$LG/$nm.$ME.log; LT=logs/$nm.log; python -u $a --spec specs/$j.json --out $o ${ST:-} > $LF 2>&1 & PY=$!; wait $PY; r=$?; PY=; cp $LF $LT
 if [ $r = 0 ]; then LF=; [ -n "$PD" ] && rm -rf "$PD"; PD=; grep "^\[s15[89]\] [^r]\|^\[j107\] [^r]\|^\[two139u\]\|^\[j14[49]\]\|^\[p163\]\|^\[pkv16[34]\]\|^\[refill\] [0-9j]\|br185\] done" logs/$nm.log | cut -c1-1500; echo "$nm ok"
 else grep "^\[s15[89]\]\|^\[j107\]\|^\[j149\]\|^\[two139u\]\|^\[refill\]" logs/$nm.log | tail -n 5 | cut -c1-900; tail -n 15 logs/$nm.log | cut -c1-500; bring; echo "$nm FAIL (rc $r)"; return 1; fi
 pack $K $TD/$K $n0; [ $e0 = 0 ] && pack attn126c_$G ${E126_EXTDIR:-/tmp/attn126c_ext}_s 0; [ -n "$X3" ] && [ $x0 = 0 ] && pack ${AT}_$X3 /tmp/${AT}_ext_$X3 0; return 0; }
smoke() { local b=0 ST="--stat-from 100000"; export J115_CHK=1; run $1 new || b=1; run $1a old || b=1; run $1b old || b=1; unset J115_CHK; python3 $C/mk162c.py check $1 || b=1; python3 $C/mk162c.py same $1 || b=1; return $b; }
verdict() { [ $2 = 0 ] && echo "$1 SMOKE PASS" || { echo "$1 SMOKE FAIL"; rc=1; }; }
for j in "$@"; do case $j in
 s162x|s162m|s162z|s162zm) smoke $j; verdict $j $?;;
 s162r|s162zr) b=0; q=s162m; [ $j = s162zr ] && q=s162z; ST="--stat-from 100000"; export RF_STOP=900; run $q new ${q}_r && b=1; unset RF_STOP; run $q new ${q}_r || b=1; python3 - $O/${q}_r.jsonl $O/$q.jsonl <<'P' || b=1
import sys,json,numpy as np
a,b=sys.argv[1:];s=json.load(open(a+'.info.json'))['refill']['saved'];A,B=([json.loads(l) for l in open(f)] for f in(a,b));p,q=(dict(np.load(f+'.j107.npz')) for f in(a,b));bad=not s or len(s)==len(A)
for r in range(len(A)):
    e=int(min(p['last'][r],q['last'][r]))+1;led=all((p[c][r,:e]==q[c][r,:e]).all() for c in('ledger','pw','n2'));txt=A[r]['gen']==B[r]['gen'] and A[r]['st']==B[r]['st'];ok=led and (txt or r not in s);bad|=not ok;print(A[r]['rid'],'taken over' if r in s else 'run again','; bytes and widths the same:',led,'; text the same:',txt,'PASS' if ok else 'FAIL')
sys.exit(bool(bad))
P
  ST=; verdict $j $b;;
 s162zk) b=0; ST="--stat-from 100000"; run s162zu new || b=1; STORE=packed run s162zu new s162zu_pk || b=1; python3 $C/mk162c.py check s162zu || b=1; python3 $C/smoke163.py $O/s162zu.jsonl $O/s162zu_pk.jsonl || b=1; ST=; verdict $j $b;;
 s162k) b=0; ST="--stat-from 100000"; STORE=packed run s162x new s162x_pk || b=1; python3 $C/smoke163.py $O/s162x.jsonl $O/s162x_pk.jsonl || b=1; ST=; verdict s162k $b;;
 *) run $j new && python3 $C/mk162c.py check $j || rc=1;; esac; done; exit $rc
