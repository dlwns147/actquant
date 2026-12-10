#!/bin/bash
# E-0083 full run on gs15 GPU 1 only: 3 concurrent lanes (the prefill is launch-overhead bound), 50 items per cell, 32K cells first.
# Cells = 11 x 32K (kilt: 32K only, no larger file on disk) + 9 x 128K; stream variant on mk3 / json_kv / mrcr at 32K.
# --deadline_h 7: a lane stops itself before the 8 GPU-h cap. Resumable (done items are skipped).
cd /SSD/actquant_rloop/work/rloop/experiments/E-0083
R() { bash code/job.sh E-0083-full-$1 1 0 0 "python code/run83.py --cells $2 --n 50 --deadline_h 7 --out results/raw"; }
R a icl_banking77:32,icl_clinic150:32,fwe:32,vt:32,mk3:32:stream,json_kv:128,icl_banking77:128,cwe:128
R b kilt_nq:32,kilt_hotpotqa:32,cwe:32,mv:32,json_kv:32:stream,fwe:128,vt:128,mk3:128
R c mrcr:32:stream,icl_clinic150:128,mv:128,mrcr:128
