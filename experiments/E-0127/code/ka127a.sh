# E-0127 p1 known answers (a) and (b), 20 smoke items, k 0, same batch config for baselines (run121 copy with async_scheduling off) and run127.
export TRITON_CACHE_DIR=/tmp/triton; S=ka; mkdir -p $S/logs; I="--items items/smoke20.json --k 0 --max-seqs 32 --util 0.85"
r121() { T=$1; shift; echo "== $(date +%T) run121 $T"; python -u code/run121.py "$@" $I --tag $T > $S/logs/$T.log 2>&1; echo "rc $? $(grep -h '\[run121\] done' $S/logs/$T.log | cut -c1-300)"; }
r127() { T=$1; shift; echo "== $(date +%T) run127 $T"; python -u code/run127.py "$@" $I --tag $T > $S/logs/$T.log 2>&1; echo "rc $? $(grep -h '\[run127\] done' $S/logs/$T.log | cut -c1-700)"; }
c() { python code/cmp121.py $S/$1 $S/$2 | tee -a $S/cmp.log; }
# (a1) no cap hit, bf16 KV: run127 start 0 == A0 (run121 NONE)
r121 A0 --kv NONE --state fp32 --mb 0 --cap 2048 --out $S/a
r127 a_none --start-kv 0 --mb 0 --cap 2048 --out $S/a --ladder ladder127.json
c a/A0_pm.jsonl a/a_none_pm.jsonl
# (a2) no cap hit, 4 b: ladder runner (controller attached, never cuts) == K4 static
r121 K4s --kv K4 --state fp32 --mb 0 --cap 2048 --out $S/a
r127 a_k4 --start-kv 4 --mb 0 --cap 2048 --out $S/a --ladder ladder127.json
c a/K4s_pm.jsonl a/a_k4_pm.jsonl
# (a3) start 3 b, no cap hit == K3 static (per-request table kernel at qmax 7)
r121 K3s --kv K3 --state fp32 --mb 0 --cap 2048 --out $S/a
r127 a_k3 --start-kv 3 --mb 0 --cap 2048 --out $S/a
c a/K3s_pm.jsonl a/a_k3_pm.jsonl
# (b) KV-only ladder (no state cuts) at 96 MB, cap 6144, vs K3 static and PK432 (E-0121 schedules incl. the SnapKV-D fallback)
r121 K3b --kv K3 --state fp32 --mb 96 --cap 6144 --out $S/b
r121 PK432b --kv PK432 --state fp32 --mb 96 --cap 6144 --out $S/b
r127 b_kvonly --start-kv 4 --mb 96 --cap 6144 --out $S/b --ladder ladder127.json --nocut-state
c b/K3b_pm.jsonl b/b_kvonly_pm.jsonl; c b/PK432b_pm.jsonl b/b_kvonly_pm.jsonl; c b/K3b_pm.jsonl b/PK432b_pm.jsonl
echo "== done $(date +%T)"
