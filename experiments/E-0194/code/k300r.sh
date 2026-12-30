#!/bin/bash
# k300r.sh SPEC.. (step 300; through gs14c.sh GPU k300r.sh SPEC..) = the KV-only rivals with the state written by FILL: run179kq.sh (text read when it starts, not edited) with the refill file of the spec's driver, as k184.sh / k214.sh
#  s300r                      smoke: unit test of the fold against the engine's own write (test300r.py), then for N (plain 8 bit) and H (GGA+PW mean 5): 8 rows on the present path and under fill, smoke300r.py -> 's300r SMOKE PASS'
#  q179t69F{N,H}{H,K}         specs of mk300r.py, 100 slots (RF_SLOTS overrides); files as k184.sh, + OUT.s300.npz (folds)
# Files of an earlier smoke are moved to b/old300r_TIME. Never replaces a file. A fill run whose log shows no folds counts as failed
C=$(cd "$(dirname "$0")" && pwd); A=/SSD/actquant_rloop; O=$A/E-0194/b; L=$A/E-0191/logs; X=$A/work/rloop/experiments; bad=0; s=$(KQ_DRY=1 bash $C/run179kq.sh) || exit 2
s=${s//--base refill179w.py/--base \$BASE300R}; s=${s//'python3 $C/mk179.py check'/'python3 $C/$CHK300R check'}; s=$(sed -E 's#export TRITON_CACHE_DIR=[^ ;]*#export TRITON_CACHE_DIR=/tmp/triton_all#' <<< "$s")
for w in 'refill179kq.py --base $BASE300R' 'TRITON_CACHE_DIR=/tmp/triton_all' 'python3 $C/$CHK300R check'; do [[ $s == *"$w"* ]] || { echo "k300r: run179k.sh or run179kq.sh has changed ($w)"; exit 2; }; done
[ "${KQ_DRY:-}" = 1 ] && { printf '%s\n' "$s"; exit; }
export PYTHONDONTWRITEBYTECODE=1
go() { # SPEC SLOTS
 local d; d=$(python3 -c "import json;print(json.load(open('$A/E-0191/specs/$1.json'))['driver'])") || return 1
 case $d in joint300[nh]) export BASE300R=refill300r.py;; joint184) export BASE300R=refill184.py;; joint214) export BASE300R=refill214.py;; *) echo "$1: driver $d"; return 1;; esac
 case $d in joint214|joint300h) export CHK300R=ledger214.py;; *) export CHK300R=mk179.py;; esac
 RF_SLOTS=$2 bash -c "$s" k300r $1 || return 1
 case $d in joint300[nh]) grep -q "^\[s300r\] folds of single heads [1-9]" $L/${1}_pk.log || { echo "$1: no fold ran"; return 1; }; grep "^\[s300r\]" $L/${1}_pk.log;; esac
 local f r=0; for f in $O/${1}_pk.jsonl*; do ln "$f" "${f/_pk.jsonl/.jsonl}" || r=1; done; cp -n $L/${1}_pk.log $L/$1.log; return $r; }
smoke() {
 local t=$O/old300r_$(date +%m%d_%H%M%S) n f
 for n in s300rn s300rnv s300rh s300rhv; do for f in $O/$n.jsonl* $O/${n}_pk.jsonl* $L/$n.log $L/${n}_pk.log; do [ -e "$f" ] && { mkdir -p $t; mv "$f" $t/ || return 1; }; done; done
 ( cd $A/E-0191 && export E190_LAM=32 E190_EPS=0.2 E194_COPY=0 PYTHONPATH=$C:$X/E-0191/code:$X/E-0190/code:${PYTHONPATH:-} E191_CMP=U8a E168_PLAN=$A/E-0194/U8.pt E194_PLANB=$A/E-0194/A2.pt E194_CMPB=A2 E93_MF=8 TRITON_CACHE_DIR=/tmp/triton_all; python -u $C/test300r.py 2>&1 | grep --line-buffered -v "^\[d170\]\|^\[ls126\]\|Warning" | tee $L/u300r.log | cut -c1-1200 ); grep -q "^test300r unit PASS" $L/u300r.log || return 1
 for n in n h; do go s300r${n}v 8 && go s300r$n 8 && python3 $C/smoke300r.py $n || return 1; done; }
for j in "$@"; do case $j in
 s300r) smoke && echo "$j SMOKE PASS" || { echo "$j SMOKE FAIL"; bad=1; };;
 q179t69F[NH][HK]) ls $O/$j.jsonl* $O/${j}_pk.jsonl* >/dev/null 2>&1 && { echo "$j is on file: not run"; bad=1; continue; }
  go $j ${RF_SLOTS:-100} || { echo "$j FAIL"; bad=1; };;
 *) echo "k300r: $j is not a spec of the rivals"; bad=1;; esac; done; exit $bad
