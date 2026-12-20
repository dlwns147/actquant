import json, sys, datetime
# jl.py RUN_ID EVENT GPU CMD [ETA]: append a jobs.jsonl line (ISO +09:00)
run, ev, gpu, cmd = sys.argv[1:5]
t = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=9))).isoformat(timespec='seconds')
rec = dict(run_id=run, event=ev, where='gs15 aqrl_main', gpu=int(gpu), cmd=cmd, at=t)
open('/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0183/jobs.jsonl', 'a').write(json.dumps(rec) + '\n')
if len(sys.argv) > 5: open('/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0183/jobs.jsonl', 'a').write(json.dumps(dict(run_id=run, event='eta', eta=sys.argv[5])) + '\n')
