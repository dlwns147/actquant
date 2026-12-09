#!/bin/bash
# E-0061 full run: exactly the 19 registered cells x 4 tasks, as 4 detached jobs (r2 relaunch; run ids carry -r2) on gs15 GPUs 2 and 5 (rules 4-6, via
# code/launch_one.sh). GSM8K cells split in two processes (separate row files, merged by finalize.sh).
#  GPU 2: gsm A (W16 x KV{16,4,3,2} S8EF, W16/KV16 BF16, W4 x KV{16,4,3,2}, RTN4/KV16) ; MK-NIAH 16K (all cells)
#  GPU 5: gsm B (W3 x KV, W2 x KV, RTN3/KV16) ; lookup 8K (all cells) then WikiText 32K PPL (all cells)
cd /SSD/actquant_rloop/work/rloop/experiments/E-0061
L=code/launch_one.sh
mkdir -p results/full/gsm_a results/full/gsm_b
A=w16_kv16_s8ef,w16_kv16_bf16,w16_kv4_s8ef,w16_kv3_s8ef,w16_kv2_s8ef,w4_kv16_s8ef,w4_kv4_s8ef,w4_kv3_s8ef,w4_kv2_s8ef,rtn4_kv16_s8ef
B=w3_kv16_s8ef,w3_kv4_s8ef,w3_kv3_s8ef,w3_kv2_s8ef,w2_kv16_s8ef,w2_kv4_s8ef,w2_kv3_s8ef,w2_kv2_s8ef,rtn3_kv16_s8ef
bash $L E-0061-gsm-a-r2 2 "python code/gsm61.py --cells $A --n 200 --bs 200 --out results/full/gsm_a"
bash $L E-0061-gsm-b-r2 5 "python code/gsm61.py --cells $B --n 200 --bs 200 --out results/full/gsm_b"
bash $L E-0061-mkniah-r2 2 "python code/run61.py --task mkniah16k --cells all --seed 61101 --n 100 --out results/full"
bash $L E-0061-lookup-ppl-r2 5 "python code/run61.py --task lookup8k --cells all --seed 61001 --n 100 --out results/full && python code/ppl61.py --cells all --windows 8 --out results/full"
# r3 (fix round, exec_5): r2 lookup phase finished (1900 rows = 100 items x 19 cells); its PPL phase OOMed. PPL is resumable (skips finished (cell, window)):
#   bash $L E-0061-ppl-r3 7 "python code/ppl61.py --cells all --windows 8 --out results/full"   # supersedes E-0061-lookup-ppl-r2 for the PPL part
