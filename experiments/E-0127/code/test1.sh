export TRITON_CACHE_DIR=/tmp/triton; S=t1; mkdir -p $S
python -c "import statecodecs, torch; print('statecodecs ok', torch.__version__)" 2>&1 | tail -3
F="python -u code/run127.py --items items/smoke20.json --n 2 --cap 700 --max-seqs 8 --util 0.5 --out $S --calib calib118.pt"
$F --start-kv 4 --mb 0 --tag k4_nocap > $S/k4.log 2>&1; grep -v "^INFO\|^WARNING\|^(EngineCore" $S/k4.log | tail -8
$F --start-kv 4 --ladder ladder127.json --mb 0 --force-at 200 --max-cuts 400 --tag force400 > $S/f.log 2>&1; grep -v "^INFO\|^WARNING\|^(EngineCore" $S/f.log | tail -25

$F --start-kv 4 --ladder ladder127.json --mb 0 --force-at 200 --max-cuts 60 --nocut-state --tag forcekv > $S/fkv.log 2>&1; grep -v "^INFO\|^WARNING\|^(EngineCore" $S/fkv.log | tail -6
$F --start-kv 4 --ladder ladder127.json --mb 0 --force-at 200 --max-cuts 3000 --nocut-kv --tag forcest > $S/fst.log 2>&1; grep -v "^INFO\|^WARNING\|^(EngineCore" $S/fst.log | tail -6
ls -la $S
