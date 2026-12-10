#!/bin/bash
# lane.sh <outdir> <items: smoke|full> <arm...>: sequential runs of the given arms on the one visible GPU.
# smoke: 2 train items, 3 runs (think cap 2048); full: 300 items, nothink greedy+sample 1K (bs 100), think sample 16K (bs 50).
out=$1; kind=$2; shift 2; rc=0
for a in "$@"; do
  if [ $kind = smoke ]; then
    python code/gsm68.py --arm $a --runs nothink:greedy:1024,nothink:sample:1024,think:sample:16384 --smoke --max_new_override 2048 --out $out || rc=$?
  else
    python code/gsm68.py --arm $a --runs nothink:greedy:1024,nothink:sample:1024 --bs_nothink 100 --out $out || rc=$?
    python code/gsm68.py --arm $a --runs think:sample:16384 --bs 50 --out $out || rc=$?
  fi
done
exit $rc
