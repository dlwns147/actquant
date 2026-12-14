# E-0127 p1 smoke: 120 dev items (E-0118 pilot118) x 1 seed at 128 MB, online ladder from KV 4 b g128 + fp32 state. No comparison claims.
export TRITON_CACHE_DIR=/tmp/triton; S=smoke; mkdir -p $S/logs
python -u code/run127.py --items items/pilot118.json --k 0 --max-seqs 96 --util 0.85 --start-kv 4 --mb 128 --cap 16384 --out $S --ladder ladder127.json --tag p1_128 > $S/logs/p1_128.log 2>&1; echo "rc $? $(grep -h '\[run127\] done' $S/logs/p1_128.log | cut -c1-900)"
(source code/env127s.sh; cd /SSD/actquant_rloop/E-0127 && python code/score127.py $S/p1_128_pm.jsonl --out $S/p1_128_scored.jsonl) 2>&1 | tail -2
echo "== done $(date +%T)"
