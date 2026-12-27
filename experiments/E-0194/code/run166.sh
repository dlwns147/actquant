#!/bin/bash
# run166.sh s166pub | s166own | q66{a,b,c}{SG,PG,SA}{0,1} | bd66{a,b,c}{SG,PG,SA,SB}_NN | e35_d66{a,b,c}{SG,PG,SA,SB}: step 166, static rivals (joint166.py) on one L40S (a = N4, b = N8, c = N16); run162b.sh with plan DB7, refill166.py and the checks of mk166.py; outputs E-0194/b/NAME.jsonl* (leading b dropped), log E-0191/logs/SPEC.log. A complete spec is not run again
#  s166pub = smoke of cSG, cPG: s166g (GGA + PW) against s166gr (ref166.py = E-0189's own driver) bit for bit in 3 rows, s166p (PM-KVQ on that state, all halvings) -> s166pub SMOKE PASS / FAIL
#  s166own = smoke of cSA: s166z against s166r (rcmp78.py), s166a = the arm -> s166own SMOKE PASS / FAIL
#  q66* = 200 rows in the slots of the parts, 25 (N4, N8: 50), with refill (slots, store and length as the parts of K, P, JK), then split under the names of the parts; bd66* = the same rows as parts without refill. Finished rows of a broken queue are kept as in run162b.sh: the same command goes on
set -u; A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; C=$X/E-0194/code; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || exit 2; O=$A/E-0194/b; SD=${T162_DIR:-$A/E-0194/triton162}; TD=/tmp/triton162; PT=${P162_DIR:-$A/E-0194/part162}; PL=/tmp/part162b; LG=/tmp/log162b; mkdir -p $O logs $TD $PL $LG; rc=0; nvidia-smi -L
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$X/E-0191/code:$X/E-0190/code:${PYTHONPATH:-} E194_COPY=0 PYTHONDONTWRITEBYTECODE=1; unset J157_CRC RF_MF RF_SAVE RF_STOP; ME=$(hostname)_$$; PY=; PD=; PN=; LF=; LT=; ST=; STORE=; P0=0
pt() { case $1 in U8) echo $A/E-0194/U8.pt;; A2) echo $A/E-0194/A2.pt;; DB7) echo $A/E-0189/plans/DB7.pt;; HX1017) echo $A/E-0183/plans/HX1017.pt;; -) echo -;; *) return 3;; esac; }
cm() { [ $2 = NONE ] && echo ${1}_u2 || echo $2; }   # codec nearest: a file of the plan, read and thrown away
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
 local j=$1 nm=${3:-$1} o p n0 e0 K G a r f X3 x0; o=$O/${nm#b}.jsonl; p=($(python3 -c "import json;d=json.load(open('specs/$j.json'));print(len(d['rows']),d['plan'],d['cmp'],d.get('plan2','-'),d.get('cmp2','-'),d['driver'],d['mf'],d.get('store','bf16'))")) || { echo "$j FAIL: no spec, or no driver / mf in it"; return 1; }
 [ $o.j107.npz -nt specs/$j.json ] && [ -f $o.info.json ] && grep -q "^\[j107\].*ALL CHECKS PASS" logs/$nm.log && { echo "$nm complete, kept"; return 0; }
 unset E194_PLANB E194_CMPB RF_SAVE; export E168_PLAN=$(pt ${p[1]}) E93_MF=${p[6]} E191_CMP=$(cm ${p[1]} ${p[2]}) RF_STORE=${STORE:-${p[7]}}; [ -n "$E168_PLAN" ] || return 3; [ ${p[3]} = - ] || { export E194_PLANB=$(pt ${p[3]}) E194_CMPB=${p[4]}; [ -n "$E194_PLANB" ] || return 3; }
 G=$(nvidia-smi --query-gpu=name --format=csv,noheader -i ${CUDA_VISIBLE_DEVICES:-0} | head -1 | tr -cd 'A-Za-z0-9'); K=${p[5]}_${p[1]}_${p[3]}_$G; [ $RF_STORE = packed ] && K=pk_$K; export TRITON_CACHE_DIR=$TD/$K; unpack $K $TD/$K; unpack attn126c_$G ${E126_EXTDIR:-/tmp/attn126c_ext}_s; mkdir -p $TD/$K; n0=$(ent $TD/$K); e0=$(ent ${E126_EXTDIR:-/tmp/attn126c_ext}_s)
 X3=; x0=0; [ $RF_STORE = packed ] && { X3=$(cd $C && python3 -c "import attn163 as T,hashlib,os;print(hashlib.md5((T.HEAD+T.BODY+T.LAUNCH+os.environ.get('TORCH_CUDA_ARCH_LIST','8.9;12.0')).encode()).hexdigest()[:10])"); unpack attn163_$X3 /tmp/attn163_ext_$X3; x0=$(ent /tmp/attn163_ext_$X3); }
 if [ $2 = old ]; then a=$C/${p[5]}.py; else
  a="$C/refill166.py --driver ${p[5]}"; [ $RF_STORE = packed ] && { export PKV163=1; a="$C/joint163.py --base refill166.py --driver ${p[5]}"; }
  PN=$nm.$(md5sum < specs/$j.json | cut -c1-8)_$RF_STORE; PD=$PL/$PN; P0=0
  if [ $(rows $PD) = 0 ]; then f=$(ls -t $PT/$PN.*.tar 2>/dev/null | head -1); [ -n "$f" ] && mkdir -p $PD && { tar xf "$f" -C $PD && P0=$(rows $PD) && echo "[part] $P0 finished rows taken from $(basename $f)" || { echo "[part] $(basename $f) cannot be read, not used"; PD=$PD.$ME; }; }; fi
  mkdir -p $PD; export RF_SAVE=$PD; fi
 LF=$LG/$nm.$ME.log; LT=logs/$nm.log; python -u $a --spec specs/$j.json --out $o ${ST:-} > $LF 2>&1 & PY=$!; wait $PY; r=$?; PY=; cp $LF $LT
 if [ $r = 0 ]; then LF=; [ -n "$PD" ] && rm -rf "$PD"; PD=; grep "^\[s15[89]\] [^r]\|^\[j107\] [^r]\|^\[two139u\]\|^\[j14[49]\]\|^\[j166\]\|^\[p163\]\|^\[pkv163\]\|^\[refill\] [0-9j]\|br185\] done" logs/$nm.log | cut -c1-1500; echo "$nm ok"
 else grep "^\[s15[89]\]\|^\[j107\]\|^\[j149\]\|^\[two139u\]\|^\[refill\]" logs/$nm.log | tail -n 5 | cut -c1-900; tail -n 15 logs/$nm.log | cut -c1-500; bring; echo "$nm FAIL (rc $r)"; return 1; fi
 pack $K $TD/$K $n0; [ $e0 = 0 ] && pack attn126c_$G ${E126_EXTDIR:-/tmp/attn126c_ext}_s 0; [ -n "$X3" ] && [ $x0 = 0 ] && pack attn163_$X3 /tmp/attn163_ext_$X3 0; return 0; }
verdict() { [ $2 = 0 ] && echo "$1 SMOKE PASS" || { echo "$1 SMOKE FAIL"; rc=1; }; }
ref() { # SPEC SCRIPT DM: a reference run, 6 rows
 local j=$1 o=$O/$1.jsonl p; [ $o.info.json -nt specs/$j.json ] && { echo "$j complete, kept"; return 0; }; p=($(python3 -c "import json;d=json.load(open('specs/$j.json'));print(len(d['rows']),d['plan'],d.get('cmp','A2'))")) || return 1
 ( unset E194_PLANB E194_CMPB RF_SAVE; export E168_PLAN=$(pt ${p[1]}) E93_MF=${p[0]} E191_CMP=${p[2]} E170_DM=$3 TRITON_CACHE_DIR=/tmp/triton_166_$j; python -u $C/$2 --spec specs/$j.json --out $o --stat-from 100000 > logs/$j.log 2>&1 ) && echo "$j ok" || { tail -n 15 logs/$j.log | cut -c1-500; echo "$j FAIL"; return 1; }; }
for j in "$@"; do case $j in
 s166pub|s166own) b=0; [ $j = s166pub ] && L="s166g s166p" || L="s166a s166z"; ST="--stat-from 100000"; export J115_CHK=1; for s in $L; do run $s old || b=1; done; unset J115_CHK; ST=
  if [ $j = s166pub ]; then ref s166gr ref166.py 0 || b=1; else ref s166r rcmp78.py 1 || b=1; fi; python3 $C/mk166.py check $L || b=1; python3 $C/mk166.py same ${j#s166} || b=1; verdict $j $b;;
 q66[abc]S[GA][01]|q66[abc]PG[01]) run $j new && python3 $C/mk166.py check $j && python3 $C/mk166.py split $j || rc=1;;
 bd66[abc]S[GAB]_[01][0-9]|bd66[abc]PG_[01][0-9]|e35_d66[abc]S[GAB]|e35_d66[abc]PG) run $j old && python3 $C/mk166.py check $j || rc=1;;
 *) echo "$j unknown"; rc=3;; esac; done; exit $rc
