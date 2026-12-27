#!/bin/bash
# run162.sh s162 | s162t | s162j | s162p | SPEC...: runs with refill (refill162.py: more rows than slots) on one GPU; settings and output places of run159.sh / run144.sh / run138.sh -> E-0194/b/NAME.jsonl* (leading b dropped), log E-0191/logs/SPEC.log; then mk162.py check. A complete spec is not run again
#  SPEC = a spec with 'driver' (joint159 | joint144 | joint138) and 'mf' in its head: mk162.py queue
#  smoke: s162t = joint159, s162j = joint144, s162p = joint138: the refill run, two batches of the UNCHANGED driver, then check + same; s162 = all three -> one last line s162 SMOKE PASS / FAIL (specs: mk162.py smoke)
#  Compiled kernels: Triton's group files hold absolute paths, so a cache only counts at the path it was made at. Every run of a KEY (driver, plans, GPU model) uses /tmp/triton162/KEY and, if that folder is not there, first unpacks the seed $A/E-0194/triton162/KEY.N.tar.gz (N = its entries; the largest N) to it; the same for the compiled attention (/tmp/attn126c_ext_s, left alone where it exists).
#   After a good run with new entries the folder is packed under a name of this job's own and moved to KEY.N (never onto a file, at most 4 a KEY): no file is written by two jobs, nothing on file is changed or removed. A seed that is missing, broken or old costs the usual compile, nothing else. T162_SEED=0: no seed read or written
set -u; A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; C=$X/E-0194/code; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || exit 2; O=$A/E-0194/b; SD=${T162_DIR:-$A/E-0194/triton162}; TD=/tmp/triton162; mkdir -p $O logs $TD; rc=0; nvidia-smi -L
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$X/E-0191/code:$X/E-0190/code:${PYTHONPATH:-} E194_COPY=0 PYTHONDONTWRITEBYTECODE=1; unset J157_CRC RF_MF; ME=$(hostname)_$$
pt() { case $1 in U8) echo $A/E-0194/U8.pt;; HX1017) echo $A/E-0183/plans/HX1017.pt;; -) echo -;; *) return 3;; esac; }
ent() { find $1 -mindepth 1 -maxdepth 1 2>/dev/null | wc -l; }
unpack() { # KEY FOLDER: newest seed to FOLDER, if that is not there; whole or not at all
 local f t=$2.new_$ME; [ "${T162_SEED:-1}" = 0 ] || [ -e $2 ] && return 0; f=$(ls $SD/$1.*.tar.gz 2>/dev/null | sort -t. -k$(echo "$SD/$1" | tr -cd . | wc -c | awk '{print $1+2}')n | tail -1); [ -n "$f" ] || return 0
 mkdir $t && tar xzf "$f" -C $t 2>/dev/null && mv -nT $t $2 && [ ! -e $t ] && echo "[seed] $(basename $f) unpacked, $(ent $2) entries" || { rm -rf "$t"; echo "[seed] $(basename $f) not used"; }; return 0; }
pack() { # KEY FOLDER N0: a new seed when the folder grew and no seed has as much
 local n f t=$SD/.new_$1_$ME; n=$(ent $2); [ "${T162_SEED:-1}" = 0 ] || [ $n -le $3 ] && return 0; mkdir -p $SD 2>/dev/null || return 0; f=$SD/$1.$n.tar.gz; [ -e $f ] || [ -e $2/lock ] || [ $(ls $SD/$1.*.tar.gz 2>/dev/null | wc -l) -ge 4 ] && return 0
 tar czf $t --format=posix -C $2 . 2>/dev/null && mv -n $t $f && [ ! -e $t ] && echo "[seed] wrote $(basename $f), $(du -m $f | cut -f1) MB" || rm -f "$t"; return 0; }
run() { # SPEC old|new
 local j=$1 o=$O/${1#b}.jsonl p n0 e0 K G a; p=($(python3 -c "import json;d=json.load(open('specs/$j.json'));print(len(d['rows']),d['plan'],d['cmp'],d.get('plan2','-'),d.get('cmp2','-'),d['driver'],d['mf'])")) || { echo "$j FAIL: no spec, or no driver / mf in it"; return 1; }
 [ $o.j107.npz -nt specs/$j.json ] && [ -f $o.info.json ] && grep -q "^\[j107\].*ALL CHECKS PASS" logs/$j.log && { echo "$j complete, kept"; return 0; }
 unset E194_PLANB E194_CMPB; export E168_PLAN=$(pt ${p[1]}) E93_MF=${p[6]} E191_CMP=${p[2]}; [ -n "$E168_PLAN" ] || return 3; [ ${p[3]} = - ] || { export E194_PLANB=$(pt ${p[3]}) E194_CMPB=${p[4]}; [ -n "$E194_PLANB" ] || return 3; }
 G=$(nvidia-smi --query-gpu=name --format=csv,noheader -i ${CUDA_VISIBLE_DEVICES:-0} | head -1 | tr -cd 'A-Za-z0-9'); K=${p[5]}_${p[1]}_${p[3]}_$G; export TRITON_CACHE_DIR=$TD/$K; unpack $K $TD/$K; unpack attn126c_$G ${E126_EXTDIR:-/tmp/attn126c_ext}_s; mkdir -p $TD/$K; n0=$(ent $TD/$K); e0=$(ent ${E126_EXTDIR:-/tmp/attn126c_ext}_s)
 if [ $2 = new ]; then a="$C/refill162.py --driver ${p[5]}"; else a=$C/${p[5]}.py; fi
 python -u $a --spec specs/$j.json --out $o ${ST:-} > logs/$j.log 2>&1 && { grep "^\[s158\] [^r]\|^\[j107\] [^r]\|^\[two139u\]\|^\[j144\]\|^\[refill\] [0-9j]\|br185\] done" logs/$j.log | cut -c1-1500; echo "$j ok"; } || { grep "^\[s158\]\|^\[j107\]\|^\[two139u\]\|^\[refill\]" logs/$j.log | tail -n 5 | cut -c1-900; tail -n 15 logs/$j.log | cut -c1-500; echo "$j FAIL"; return 1; }
 pack $K $TD/$K $n0; [ $e0 = 0 ] && pack attn126c_$G ${E126_EXTDIR:-/tmp/attn126c_ext}_s 0; return 0; }
smoke() { local b=0 ST="--stat-from 100000"; J115_CHK=1 run $1 new || b=1; J115_CHK=1 run $1a old || b=1; J115_CHK=1 run $1b old || b=1; python3 $C/mk162.py check $1 || b=1; python3 $C/mk162.py same $1 || b=1; return $b; }
for j in "$@"; do case $j in
 s162) b=""; for s in s162 s162j s162p; do smoke $s || b="$b $s"; done; [ -z "$b" ] && echo "s162 SMOKE PASS" || { echo "s162 SMOKE FAIL:$b"; rc=1; };;
 s162t|s162j|s162p) smoke ${j%t} && echo "$j SMOKE PASS" || { echo "$j SMOKE FAIL"; rc=1; };;
 *) run $j new && python3 $C/mk162.py check $j || rc=1;; esac; done; exit $rc
