#!/bin/bash
# chain176p3.sh (p3): parity already passed (results/parity176.json) -> preflight arms 2-4 (6 rows, GPU 3, per-arm MF from serve176.sh) -> gate -> probes (a1..a4 math subsets at arm MF, GPUs 3,5,6) -> STOP for the cost decision (main is launched by hand after the estimate).
P=/SSD/actquant_rloop/E-0176; cd $P; J=$P/jobs_remote.jsonl; log() { echo "$(date -Is) $*" | tee -a logs/chain176.log; }
python3 -c "import json,sys; sys.exit(0 if json.load(open('$P/results/parity176.json'))['gate_pass'] else 1)" || { log "parity not passed"; exit 6; }
[ -e $P/STOP ] && exit 0
bash code/queue176.sh 3 $P/queue_pf3.txt > logs/worker_pf3_g3.log 2>&1 < /dev/null
n=$(cat out_pf/pf_a?_*.jsonl 2>/dev/null | grep -c '"hit_cap"'); log "p3 preflight rows $n / 8"
[ "$n" = 8 ] || { log "preflight incomplete -> stop"; exit 4; }
python3 - <<'PY' > logs/pf_gate3.txt 2>&1 || { log "pf gate failed: $(cat logs/pf_gate3.txt)"; exit 5; }
import json,glob,sys
bad=[]; n=0
for f in sorted(glob.glob('/SSD/actquant_rloop/E-0176/out_pf/timing_pf_*.jsonl')):
    d=json.loads(open(f).readline()); a=d['arm']; print(a,d['kv'],d['state'][:12],'MF',d['MF'],'B',d['B'],'tok',d['tok'],'wall',round(d['wall']),'tok/s',round(d['tok_per_s'],1),'kvw',d.get('kvw'),'kvq',d.get('kvq_calls'),'row_MiB',round(d['per_row_mib']),'peak',round(d['peak_gib'],1))
    want = 16 if a.startswith(('pf_a3','pf_a4')) else 3
    if d.get('kvw')!=want: bad.append(a+' kvw')
    if want==16 and d.get('kvq_calls')!=0: bad.append(a+' kvq')
    n+=1
print('arms',n,'bad',bad); sys.exit(1 if bad or n<8 else 0)
PY
cat logs/pf_gate3.txt >> logs/chain176.log
for g in 3 5 6; do setsid bash code/queue176.sh $g $P/queue_probe.txt > logs/worker_probe_g$g.log 2>&1 < /dev/null & done
wait
log "probes done (end events $(grep -c '"end"' $J))"
