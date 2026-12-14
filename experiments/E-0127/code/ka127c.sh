# E-0127 p1 known answers (c) ledger <= M at every step (96 and 160 MB), (d) state cut re-encodes once; 20 smoke items, cap 8192, E127_CHECK=1.
export TRITON_CACHE_DIR=/tmp/triton E127_CHECK=1; S=kc; mkdir -p $S/logs; I="--items items/smoke20.json --k 0 --max-seqs 32 --util 0.85"
r127() { T=$1; shift; echo "== $(date +%T) run127 $T"; python -u code/run127.py "$@" $I --tag $T > $S/logs/$T.log 2>&1; echo "rc $? $(grep -h '\[run127\] done' $S/logs/$T.log | cut -c1-900)"; }
r127 c96 --start-kv 4 --mb 96 --cap 8192 --out $S/c --ladder ladder127.json
r127 c160 --start-kv 4 --mb 160 --cap 8192 --out $S/c --ladder ladder127.json
r127 d_force --start-kv 4 --mb 0 --cap 1500 --out $S/d --ladder ladder127.json --force-at 600 --max-cuts 3000 --nocut-kv
echo "== done $(date +%T)"
