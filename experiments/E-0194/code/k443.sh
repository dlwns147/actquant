#!/bin/bash
# k443.sh SPEC.. (step 443; gs14d.sh GPU k443.sh SPEC..) = k399d.sh's run (prompt exact, prompt files, grouped cuts, plain codec, no write correction) with the state's write rule BY HEAD: meta.wr = 'each' | 'fill' | 'mix' + meta.wf (go443.py, fuse443.py, kern443.py, fill443.py, cut443.py, joint443.py, refill443.py, verify443.py). The spec's driver stays joint300. Never replaces a file
#  s443       smoke: test443.py specs, unit, the runs s443a .. g (4 slots, 700 tokens a text), test443.py read -> last line 's443 SMOKE PASS' | 'FAIL'; comes back: logs/s443.log, b/s443.jsonl.t443.txt. What an earlier smoke left is moved to b/old443_TIME. No model but the unit: k443.sh u443
#  any other  a run, 100 slots (RF_SLOTS). It fails when a spec with mixed rows has no '[w443]' line with folds, codes written by heads under each, and 0 codes changed between folds
C=$(cd "$(dirname "$0")" && pwd); A=/SSD/actquant_rloop; O=$A/E-0194/b; L=$A/E-0191/logs; P=$A/E-0191/specs; X=$A/work/rloop/experiments; bad=0
export PYTHONDONTWRITEBYTECODE=1 E371_PLAIN=1 G353=go443.py E346_BASE=refill443.py GO300=kivi358.py BASE300=refill346.py DRV300=joint443 VER300=verify443.py
s=$(KQ_DRY=1 bash $C/k300.sh) || exit 2; for w in 'export E190_LAM=32 ' '$C/$GO300 refill179kq.py --base $BASE300 --driver $DRV300'; do [[ $s == *"$w"* ]] || { echo "k443: k300.sh has changed ($w)"; exit 2; }; done; s=${s//'export E190_LAM=32 '/'export E190_LAM=0 '}
go() { # SPEC SLOTS
 local j=$1 g=$L/${1}_pk.log ok=1 f r; no() { echo "$j FAIL: $1"; ok=0; }
 RF_SLOTS=$2 bash -c "$s" k443 $j || { echo "$j FAIL"; return 1; }
 grep "^\[k355\] prompt" $g | grep -qE "exact K and V: [1-9][0-9]*; state pieces carried on exact: [1-9][0-9]*, coded at a prompt's end: [1-9]" || no "the exact prompt rule was not at work"
 grep -q "^\[t346\]" $g || no "the fast path was not at work"
 grep -qE "^\[d399\] plain codec.* launches [1-9][0-9]*, at 2 bit [1-9][0-9]*, with a dither 0 " $g || no "not the plain codec"
 grep "^\[br190\] rsr:" $g | grep -qvE "codes changed 0\.0000,| 0 writes, codes changed nan, error energy x 1\.000" && no "read-shaped rounding changed codes"
 grep -q "^\[k183\] coded writes: kern207.py / kern443.py" $g || no "not the kernels of step 443"
 r=$(python3 -c "import json;R=[x['meta'] for x in json.load(open('$P/$j.json'))['rows'] if x['meta'].get('wr')=='mix'];print('two' if any(0<len(m['wf'])<768 for m in R) else 'one' if R else 'none')") || no "spec"
 [ "$r" != two ] || grep -qE "^\[w443\] heads each / fill a mixed row [0-9].*, folds of fill heads [1-9][0-9]*, codes written by each heads [1-9][0-9]*, codes of fill heads changed between folds 0 \(looked at [1-9]" $g || no "the write rule by head was not at work"
 [ "$r" = none ] || grep -q "row-events the old way 0$" $g || echo "$j: note, some cuts went the slow way"
 grep "^\[w443\]" $g | cut -c1-700
 [ $ok = 1 ] || return 1; for f in $O/${j}_pk.jsonl*; do ln "$f" "${f/_pk.jsonl/.jsonl}" || ok=0; done; cp -n $g $L/$j.log; [ $ok = 1 ]; }
unit() { ( cd $A/E-0191 && export E190_LAM=0 E190_EPS=0.2 E194_COPY=0 PYTHONPATH=$C:$X/E-0191/code:$X/E-0190/code:${PYTHONPATH:-} E191_CMP=U8a E168_PLAN=$A/E-0194/U8.pt E194_PLANB=$A/E-0194/A2.pt E194_CMPB=A2 E93_MF=8 TRITON_CACHE_DIR=/tmp/triton_all; python -u $C/test443.py unit 2>&1 | grep --line-buffered -v "^\[d170\]\|^\[ls126\]\|Warning" | cut -c1-1500 ); }
smoke() {
 local k f t=$O/old443_$(date +%m%d_%H%M%S) r=0
 for f in $O/s443*.jsonl* $L/s443[a-g].log $L/s443[a-g]_pk.log $P/s443[a-g].json; do [ -e "$f" ] && { mkdir -p $t; mv "$f" $t/ || return 1; }; done
 echo "== specs $(date +%T)"; python3 $C/test443.py specs | cut -c1-1500; [ ${PIPESTATUS[0]} = 0 ] || return 1
 echo "== unit $(date +%T)"; unit | tee $O/s443.jsonl.t443.txt; grep -q "^test443 unit PASS" $O/s443.jsonl.t443.txt || r=1      # the runs are made all the same: their lines say where it breaks
 export E346_CRC=1 E346_EVERY=1; for k in a b c d e f g; do echo "== s443$k $(date +%T)"; go s443$k 4 || { echo "s443$k did not end well"; r=1; }; done; unset E346_CRC E346_EVERY
 echo "== read $(date +%T)"; python3 $C/test443.py read 2>&1 | tee -a $O/s443.jsonl.t443.txt; grep -q "^test443 read PASS" $O/s443.jsonl.t443.txt || r=1; return $r; }
for j in "$@"; do case $j in
 s443) [ ! -e $L/s443.log ] || mv $L/s443.log $L/s443_$(date +%m%d_%H%M%S).log; { smoke && echo "s443 SMOKE PASS" || echo "s443 SMOKE FAIL"; } 2>&1 | tee $L/s443.log; tail -n 1 $L/s443.log | grep -q "s443 SMOKE PASS" || bad=1;;
 u443) unit | tee $L/u443.log; grep -q "^test443 unit PASS" $L/u443.log || bad=1;;
 *) ls $O/$j.jsonl* $O/${j}_pk.jsonl* >/dev/null 2>&1 && { echo "$j is on file: not run"; bad=1; continue; }; go $j ${RF_SLOTS:-100} || bad=1;; esac; done; exit $bad
