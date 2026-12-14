#!/bin/bash
# E-0121 p1c finisher: merge = the complete cells of p1 (grid/, 360 rows) + every p1c cell (grid1c/, 360 rows) -> $A/gridfinal, then ana121 + tab121 -> results/probes/p1_tables.md (same as final121.sh).
X=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0121; A=/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0121; cd $X
rm -rf $A/gridfinal; mkdir -p $A/gridfinal results/grid results/probes
for m in 96 128 160; do mkdir -p $A/gridfinal/m$m
  for f in $A/grid/m$m/pu_*.jsonl; do [ "$(wc -l < $f)" = 360 ] && cp $f $A/gridfinal/m$m/; done
  for f in $A/grid1c/m$m/pu_*.jsonl; do [ -f $f ] && [ "$(wc -l < $f)" = 360 ] && cp $f $A/gridfinal/m$m/; done      # p1c overrides
  cp $A/grid/m$m/timing_*.jsonl $A/gridfinal/m$m/ 2>/dev/null; cp $A/grid1c/m$m/timing_*.jsonl $A/gridfinal/m$m/ 2>/dev/null
done
PU=$(ls $A/gridfinal/m*/pu_*.jsonl | paste -s -d,)
python3 code/ana121.py "$PU" items/pilot118.json "$A/gridfinal/m*/timing_*.jsonl" results/grid/ana121.json > results/grid/ana121.txt 2>&1 && python3 code/tab121.py results/grid/ana121.json > results/probes/p1_tables.md
cp $A/gridfinal/m*/pu_*.jsonl results/grid/ 2>/dev/null
for m in 96 128 160; do mkdir -p results/grid/logs_m${m}_p1c; cp $A/grid1c/m$m/logs/*.log results/grid/logs_m${m}_p1c/ 2>/dev/null; done
echo "final121c done: $(ls $A/gridfinal/m*/pu_*.jsonl | wc -l) cells, $(wc -l < results/probes/p1_tables.md) table lines"
python3 - <<'P'
import json, collections
X='/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0121'; A='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0121'
d=json.load(open(f'{X}/results/grid/ana121.json')); c=d['cells']; P5={96000000:67.5,128000000:79.4,160000000:83.1}
o=['| cell | rows | acc % | vs PK-fp32 (pt) | vs E-0118 p5 best (pt) | preempted rows | hit_cap | evicted rows |','|---|---|---|---|---|---|---|---|']
for k,v in sorted(c.items(), key=lambda kv:(int(kv[0].split('@')[1]), kv[0])):
    a,M=k.split('@'); M=int(M); b=c.get(f'PK-fp32@{M}')
    o.append(f"| {a}@{M//10**6} | {v['rows']} | {100*v['acc']:.1f} | {100*(v['acc']-b['acc']):+.1f} | {100*v['acc']-P5[M]:+.1f} | {v['preempted_rows']} | {v['hit_cap']} | {v['evicted_rows']} |" if b else f"| {k} | {v['rows']} | {100*v['acc']:.1f} | - | - | {v['preempted_rows']} | {v['hit_cap']} | {v['evicted_rows']} |")
o.append(''); o.append('E-0118 p5 best state plan (same 120 items x 3 seeds): S20@96 67.5, S20@128 79.4, S30@160 83.1.')
H=collections.defaultdict(float); n=collections.Counter()
for l in open(f'{A}/jobs_gs15.jsonl'):
    j=json.loads(l)
    if j['event']=='end' and 'start' in j and j['run_id'].startswith('c-'): H[j['run_id'][:1]]+=(j['end']-j['start'])/3600; n['jobs']+=1; n['fail']+= (j.get('rows360') is False)
o.append(f"p1c GPU-h (sum of c-* job start..end, gs15 RTX PRO 6000): {H['c']:.2f} h over {n['jobs']} jobs ({n['fail']} not complete).")
open(f'{X}/results/probes/p1c_vs_p5.md','w').write('\n'.join(o)+'\n'); print('\n'.join(o[-3:]))
P
