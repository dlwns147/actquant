# one-request transition check + ledger (known-answer iii) at 112 and 160 MB: 3 requests share the engine, only the first one to reach T0 is rebuilt (--trig-n 1).
mkdir -p logs rb1$SFX
for M in 112 160; do
  python -u code/run123.py --kv PK --state SPK --mb $M --items items/dev123.json --ids-file items/ids3.json --k 0 --cap 16384 --max-seqs 8 --util 0.7 --res code/reservation.json \
     --rebuild 1 --verify 1 --sync 1 --trig-n 1 $EXTRA --out rb1$SFX/m$M --tag RB-$M > logs/rb1${SFX}_$M.log 2>&1; echo "M $M rc $?"
  grep -E "harness ready|Traceback|Error|rebuilt|ledger" logs/rb1${SFX}_$M.log | tail -8 | cut -c1-600
  python - <<P
import json
for l in open('rb1$SFX/m$M/timing_RB-$M.jsonl'):
    r = json.loads(l)
    for e in r['events']: print('RB1', $M, json.dumps({k: v for k, v in e.items() if k not in ('verify',)})[:900]); print('RB1V', $M, json.dumps(e.get('verify'))[:1500])
P
done
