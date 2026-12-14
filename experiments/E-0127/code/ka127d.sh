# E-0127 p1 known answer (c) at 160 MB with cap 16384 (cuts start at ~12K tokens), E127_CHECK=1.
export TRITON_CACHE_DIR=/tmp/triton E127_CHECK=1; S=kc; mkdir -p $S/logs; I="--items items/smoke20.json --k 0 --max-seqs 32 --util 0.85"
python -u code/run127.py $I --start-kv 4 --mb 160 --cap 16384 --out $S/c --ladder ladder127.json --tag c160L > $S/logs/c160L.log 2>&1; echo "rc $? $(grep -h '\[run127\] done' $S/logs/c160L.log | cut -c1-1200)"
