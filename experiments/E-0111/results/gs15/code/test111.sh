#!/bin/bash
# E-0111 exec_1 unit tests (one GPU, sequential): kernel oracle, then 2 MATH items (8-16K bin, k 0) x cap 1,024 per configuration -> $X111/test/<name>.
# pairs that must be token-identical: LS@0 = K3S5; LS@inf = K; PK@(0,0,0) = K2; LSP@(0,0,0),0 = K2S5. Mid-schedule smoke: LS@600, PK@(400,600,800), LSP@(400,500,800),600.
set -x
cd $X111; python $E111C/test111k.py || echo KERNEL_FAIL
C="--contest math --sets math --bins 8-16 --k 0 --n 2 --cap 1024 --max-seqs 8 --util 0.5 --res $E111C/reservation.json"
for t in "K3S5 K3S5" "LS0 LS --lstar 0" "K K" "LSinf LS --lstar 99999999" "K2 K2" "PK0 PK --pkT 0,0,0" "K2S5 K2S5" "LSP0 LSP --pkT 0,0,0 --lstar 0" \
         "LSmid LS --lstar 600" "PKmid PK --pkT 400,600,800" "LSPmid LSP --pkT 400,500,800 --lstar 600"; do
  set -- $t; n=$1; shift; python $E111C/run111.py --arm $@ $C --out $X111/test/$n > $X111/test_$n.log 2>&1 || echo "RUN_FAIL $n"; tail -1 $X111/test_$n.log
done
python $E111C/cmp111.py $X111/test
