#!/bin/bash
# k276.sh JOB.. (through gs14b.sh GPU k276.sh JOB; step 276b): the engine with the state in the KV pool (state276.py, refill276.py), run179kq.sh's own functions (read when it starts, not edited), one GPU, one after another. Never replaces or removes a file
#  s276x s276n s276f s276a   smoke of arm X | N | G | A: 6 texts of s179y | n | f | a in 4 slots (so slots are filled again), present engine (E276=0) against the new one: all checks on and crc32 of every head and KV unit, then both without checks for memory and speed; ledger check of the arm; cmp276.py -> 's276x SMOKE PASS'. Again under another number: s276x2, s276x3 ..
#  SPEC_276                  accuracy spec SPEC (arm letter X N G A H I) in 100 slots (RF_SLOTS overrides), files SPEC_276.jsonl*; tokens held against SPEC.jsonl when that is there (told, no gate)
#  K276_DRY=1                prints the functions it uses
C=$(cd "$(dirname "$0")" && pwd); s=$(KQ_DRY=1 bash $C/run179kq.sh) || exit 2; e='for j in "$@"; do r=0; case $j in'; [[ $s == *"$e"* ]] || { echo "k276: run179k.sh has changed (loop)"; exit 2; }; s=${s%%"$e"*}
s=${s//'python -u $C/refill179kq.py --base refill179w.py'/'python -u $GO276'}; s=${s//'logs/$n.log | cut -c1-600; ['/'logs/$n.log | cut -c1-600; grep "^\[state276\]" logs/$n.log | cut -c1-900; ['}; s=$(sed -E 's#export TRITON_CACHE_DIR=[^ ;]*#export TRITON_CACHE_DIR=/tmp/triton_all#' <<< "$s")
for w in 'python -u $GO276' 'TRITON_CACHE_DIR=/tmp/triton_all' 'grep "^\[state276\]"' 'run() {' 'chk() {'; do [[ $s == *"$w"* ]] || { echo "k276: run179k.sh or run179kq.sh has changed ($w)"; exit 2; }; done
[ "${K276_DRY:-}" = 1 ] && { printf '%s\n' "$s"; exit; }
eval "$s"      # cd, exports, pt, run, chk; O = outputs
arm() { unset E180_FUSE; case $1 in X) export E180_FUSE=1; GO276="$C/go183.py refill276.py --base refill187.py"; K="verify179.py";; N) GO276="$C/refill276.py --base refill184.py"; K="mk179.py check";; G) GO276="$C/refill276.py --base refill179w.py"; K="mk179.py check";; [AHI]) GO276="$C/refill276.py --base refill214.py"; K="ledger214.py check";; *) echo "k276: no arm $1"; return 1;; esac; }
ran() { grep -q '^\[state276\] \(state and KV in one pool\|fixed state\)' logs/$1.log || { echo "$1: the new memory layout did not run"; return 1; }; [ "${E180_FUSE:-}" != 1 ] || grep "^\[k183\] launched" logs/$1.log | grep -q "'fused[_row]*': [1-9]" || { echo "$1: the new kernels did not run"; return 1; }; }
for j in "$@"; do r=0; case $j in
 s276[xnfa]|s276[xnfa][0-9]) case ${j:4:1} in x) a=X; b=s179y;; n) a=N; b=s179n;; f) a=G; b=s179f;; a) a=A; b=s179a;; esac; { compgen -G "$O/$j.jsonl*" || compgen -G "$O/${j}_*.jsonl*"; } >/dev/null && { echo "$j is on file: take another number"; bad=1; continue; }
  python3 -c "import json;d=json.load(open('specs/$b.json'));d['rows']=[d['rows'][i] for i in(2,3,5,10,0,6)];d['mf']=4;json.dump(d,open('specs/$j.json','w'))" && arm $a || r=1
  if [ $r = 0 ]; then
   export J115_CHK=1 FULL179_CHECK=1 W179_ROWS=3 W179_LAYERS=0,7 S276_TAP=64; E276=0 run $j ${j}_old 4 && E276=1 run $j $j 4 && ran $j || r=1; unset J115_CHK FULL179_CHECK W179_ROWS W179_LAYERS S276_TAP
   [ $r = 0 ] && python3 $C/$K $j $O/$j.jsonl && python3 $C/cmp276.py $O/${j}_old.jsonl $O/$j.jsonl || r=1
   [ $r = 0 ] && E276=0 run $j ${j}_old0 4 && E276=1 run $j ${j}_new0 4 && python3 $C/cmp276.py $O/${j}_old0.jsonl $O/${j}_new0.jsonl tokens && python3 $C/cmp276.py $O/$j.jsonl $O/${j}_new0.jsonl tokens || r=1; fi
  [ $r = 0 ] && echo "$j SMOKE PASS" || { echo "$j SMOKE FAIL"; bad=1; };;
 *_276) q=${j%_276}; ls $O/$j.jsonl* >/dev/null 2>&1 && { echo "$j is on file: not run"; bad=1; continue; }; [[ $q =~ ^[qe]179[a-z][0-9]+([A-Z]) ]] && arm ${BASH_REMATCH[1]} || { echo "k276: $j is not an accuracy spec of X N G A H I"; bad=1; continue; }
  E276=1 run $q $j ${RF_SLOTS:-100} && ran $j && python3 $C/$K $q $O/$j.jsonl && echo "$j complete" || { echo "$j FAIL"; bad=1; continue; }
  [ ! -s $O/$q.jsonl ] || python3 $C/cmp276.py $O/$q.jsonl $O/$j.jsonl tokens || true;;
 *) echo "k276: unknown $j"; bad=1;;
esac; done; exit $bad
