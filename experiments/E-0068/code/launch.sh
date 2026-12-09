#!/bin/bash
# E-0068 full run: exactly the registered arms a0-a6 x endpoints 1-3, 300 GSM8K test items (items68) and 100 items per
# long-context task (mk / lk x 16K / 64K), as 18 detached jobs (code/job.sh: launch line, START / EXIT stamps, own end
# line, submitted line with pid / host). gs15 GPUs 0, 1, 4 (PI-assigned); two lanes per GPU, jobs inside a lane wait
# for the previous job's pid. Allocator caps: think lane 56 GiB (bs 50 at 16K), other lane 30 GiB (64K LC peak 26.3 GiB
# and nothink bs 100 in the smoke / estimate) -> <= 86 GiB of 95.6 per GPU.
#   GPU 0: T think a0 -> a1            | L nothink a0..a6 -> lc mk16k -> lc lk16k
#   GPU 1: T think a2 -> a3 -> a4      | L lc mk64k
#   GPU 4: T think a5 -> a6            | L lc lk64k
# Endpoint 4 (memory) is computed by finalize.sh (memory68.py) from the checkpoint shapes and a4's PACE report.
# Usage: bash code/launch.sh   (from anywhere)
set -u
cd /SSD/actquant_rloop/work/rloop/experiments/E-0068
J=code/job.sh
O=results/raw
mkdir -p $O/gsm $O/lc
TCAP=56; LCAP=30
think() { bash $J E-0068-think-$1 $2 $TCAP $3 "python code/gsm68.py --arm $1 --runs think:sample:16384 --bs 50 --out $O/gsm"; }
nothink() { bash $J E-0068-nothink-$1 $2 $LCAP $3 "python code/gsm68.py --arm $1 --runs nothink:greedy:1024,nothink:sample:1024 --bs_nothink 100 --out $O/gsm"; }
lc() { bash $J E-0068-lc-$1$(($2 / 1024))k $3 $LCAP $4 "python code/lc68.py --gen $1 --L $2 --n 100 --out $O/lc"; }
# GPU 0
p=$(think a0 0 0); p=$(think a1 0 $p)
q=0; for a in a0 a1 a2 a3 a4 a5 a6; do q=$(nothink $a 0 $q); done
q=$(lc mk 16384 0 $q); q=$(lc lk 16384 0 $q)
# GPU 1
p=$(think a2 1 0); p=$(think a3 1 $p); p=$(think a4 1 $p)
q=$(lc mk 65536 1 0)
# GPU 4
p=$(think a5 4 0); p=$(think a6 4 $p)
q=$(lc lk 65536 4 0)
echo "launched 18 jobs; see jobs.jsonl"
