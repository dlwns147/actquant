#!/bin/bash
# E-0111 exec_2 A0 screen, one shard per GPU: bash screen111.sh <i> <n>   (rows -> $X111/screen/A0_s<i>_{pm,pz}.jsonl; done flag screen/done_<i>)
set -u; cd $X111
python $E111C/run111b.py --arm A0 --items $X111/items/pool111_math.json,$X111/items/pool111_zebra.json --out $X111/screen --shard $1/$2 --k 0 --seed-base 111000 --tag s$1 --max-seqs 128
rc=$?; echo "SCREEN shard $1 rc $rc"; [ $rc = 0 ] && touch $X111/screen/done_$1; exit $rc
