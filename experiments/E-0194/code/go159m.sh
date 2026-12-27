#!/bin/bash
# go159m.sh forecast | specs [PRICE.npz [OUTDIR]]: step 159 M on the CPU of gs14 (8 processes, through gs14cpu.sh). Default price: code/price159m.npz (python3 price159m.py fit)
#  forecast = solve159m.py report, N8 N4 N16 x slack 0 .1 .2 .4 -> solve159m.txt          specs = mk159m.py go -> E-0191/specs/bd63bM_*.json, tab163.json on gs14 and here. OUTDIR (tests): a folder below /SSD/actquant_rloop, nothing comes back
# what is on file with other content is never replaced; assumed prices are refused for the specs folder
#  prepare C6 C4 = FIRST, once the law check has passed (constants' names, e.g. U6h2 U4h2): writes mid159m.json, makes f163m_00..15, s163m, c163m again with them, puts specs, constants and code on gs14 (its older versions of these specs are replaced), freezes the rule (exch159m_rule.txt). Refuses once an output of f163m or s163m is on file
set -u; H=$(cd "$(dirname "$0")" && pwd); w=$1; P=/data-store1/leesangjun/SSD/SJ/actquant_rloop; T=/SSD/actquant_rloop/e185/assets
if [ $w = prepare ]; then a=$2 b=$3; S="ssh -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs14"; K="E-0191/out/coef/${a}_cmp.npz E-0191/out/coef/${b}_cmp.npz"
 (cd $P && ls $K > /dev/null) || exit 2; ls $P/E-0194/b/f163m_* $P/E-0194/b/s163m.* > /dev/null 2>&1 && { echo "outputs are on file: not changed"; exit 2; }; n=$($S -n "ls $T/E-0194/b | grep -c '^[fs]163m'" 2>/dev/null); [ "$n" = 0 ] || { echo "outputs on gs14 ($n): not changed"; exit 2; }
 python3 - $P/E-0191/out/coef/$a $P/E-0191/out/coef/$b $H <<'PY' || exit 2
import sys,json,numpy as np
U=json.load(open(sys.argv[3]+'/use159b.json'))
for f,w in zip(sys.argv[1:3],('6','4')): z=np.load(f+'_cmp.npz');assert str(z['plan'])=='U'+w and z['use'].ravel().astype(int).tolist()==[int(v) for v in U[w]],(f,'another plan or another list of heads served')
PY
 echo "[[\"U6\", \"$a\"], [\"U4\", \"$b\"]]" > $H/mid159m.json; (cd $H && python3 forks159m.py test && python3 forks159m.py spec && python3 mk159m.py smoke | tail -2) || exit 2
 tar cf - -C $P $K $(cd $P && ls E-0191/specs/f163m_*.json E-0191/specs/[sc]163m.json) | $S "tar xf - -C $T" 2>/dev/null; f=$(cd $P && ls $K E-0191/specs/f163m_*.json E-0191/specs/[sc]163m.json); x=$(cd $P && md5sum $f); y=$($S -n "cd $T && md5sum $(echo $f)" 2>/dev/null); [ "$x" = "$y" ] && echo "specs and constants here = on gs14 PASS" || { echo "specs or constants differ on gs14 FAIL"; exit 1; }
 bash $H/gs14cpu.sh $H/../cpu/c159m/prepare.log 'source $C/cpu159m.sh dryf f163m_00; ' mid159m.json forks159m.py price159m.py solve159m.py exch159m.py exch163m.json mk159m.py joint159m.py run159m.sh cpu159m.py cpu159m.sh 2>/dev/null | tail -2; python3 $H/exch159m.py freeze | tail -3; exit 0; fi
 f=${2:-$H/price159m.npz}; o=${3:-E-0191/specs}; [ -f "$f" ] || { echo "no $f yet: price159m.py fit"; exit 2; }; S="ssh -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs14"; h=$(md5sum < "$f" | cut -c1-8); L=$H/../cpu/c159m/go_$w.log; N="forks159m.py price159m.py solve159m.py mk159m.py mid159m.json"
$S "mkdir -p $T/E-0194/price159m $T/$o && cat > $T/E-0194/price159m/$h.npz" < "$f" 2>/dev/null || exit 2; q="\$A/E-0194/price159m/$h.npz"
case $w in
 forecast) bash $H/gs14cpu.sh $L "export OMP_NUM_THREADS=1; python3 -u \$C/solve159m.py report --price $q --tl ${TL:-120} --jobs 8" $N > /dev/null 2>&1; rc=$?; grep -v "^mux_\|^ControlSocket" $L | tee $H/../solve159m.txt; exit $rc;;
 specs) bash $H/gs14cpu.sh $L "export OMP_NUM_THREADS=1; mkdir -p \$A/$o; python3 -u \$C/mk159m.py go --price $q --out \$A/$o/ --tl ${TL:-120} --jobs 8" $N > /dev/null 2>&1; rc=$?; grep -v "^mux_\|^ControlSocket" $L; [ $rc = 0 ] || exit $rc; [ $# -lt 3 ] || exit 0
  $S -n "cd $T/$o && tar cf - tab163.json bd63bM_*.json" 2>/dev/null | tar xf - --skip-old-files -C $P/$o; t=$(mktemp); (cd $P/$o && md5sum tab163.json bd63bM_*.json) | sort > $t; $S -n "cd $T/$o && md5sum tab163.json bd63bM_*.json" 2>/dev/null | sort | cmp - $t && echo "specs here = specs on gs14 PASS" || { echo "specs here and on gs14 differ FAIL"; rc=1; }; rm -f $t; exit $rc;;
 *) echo "forecast | specs"; exit 3;; esac
