#!/bin/bash
# k100f_183.sh SPEC.. (through gs14b.sh GPU k100f_183.sh SPEC): k100q_179.sh with the state write of kern183.py: accuracy run on the packed KV store, light end check (refill179kq.py), 100 slots (RF_SLOTS overrides), files then under the plain name SPEC.jsonl*. Never replaces a file
#  A run whose log does not show the new kernels at work keeps the name SPEC_pk and counts as failed. Compile cache: /tmp/triton_all, the shared one
C=$(cd "$(dirname "$0")" && pwd); O=/SSD/actquant_rloop/E-0194/b; L=/SSD/actquant_rloop/E-0191/logs; bad=0; s=$(KQ_DRY=1 bash $C/run179kq.sh) || exit 2
s=${s//python -u \$C\/refill179kq.py/python -u \$C\/go183.py refill179kq.py}; s=$(sed -E 's#export TRITON_CACHE_DIR=[^ ;]*#export TRITON_CACHE_DIR=/tmp/triton_all#' <<< "$s")
for w in '$C/go183.py refill179kq.py --base' 'TRITON_CACHE_DIR=/tmp/triton_all'; do [[ $s == *"$w"* ]] || { echo "k100f_183: run179k.sh has changed ($w)"; exit 2; }; done
[ "${KQ_DRY:-}" = 1 ] && { printf '%s\n' "$s"; exit; }
export E180_FUSE=1 RF_SLOTS=${RF_SLOTS:-100}
for j in "$@"; do ls $O/$j.jsonl* >/dev/null 2>&1 && { echo "$j is on file: not run"; bad=1; continue; }
 bash -c "$s" k100f_183 $j || { bad=1; continue; }
 grep "^\[k183\] launched" $L/${j}_pk.log | grep -q "'fused[_row]*': [1-9]" || { echo "$j: the new kernels did not run"; bad=1; continue; }
 for f in $O/${j}_pk.jsonl*; do ln "$f" "${f/_pk.jsonl/.jsonl}" || bad=1; done; cp -n $L/${j}_pk.log $L/$j.log; done; exit $bad
