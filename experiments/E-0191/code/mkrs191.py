"""mkrs191.py: specs of step 4c (brrs191.py) and of the held-out plans of step 4b. rs_{HX1017,DB7}: the 16 texts of in_*, rows P T EX F R X (96). in_{W5S,HG7}: = in_DB7 rows. rssmoke: 2 texts x 160 tokens"""
import json
D = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/'
for p in ('HX1017', 'DB7'):
    o = []
    for x in json.load(open(D + f'in_{p}.json'))['rows']:
        if x['meta']['arm'] == 'EX': o += [dict(x, rid=f"{x['group']}_{a}", sched=[[1, ['rsr' if a == 'P' else 'stopq']]], klref=None if a == 'EX' else f"{x['group']}_EX", meta=dict(x['meta'], arm=a)) for a in ('P', 'T', 'EX', 'F', 'R', 'X')]
    assert len(o) == 96; json.dump(dict(plan=p, rows=o), open(D + f'rs_{p}.json', 'w'))
    if p == 'DB7': json.dump(dict(plan=p, smoke=1, rows=[dict(x, n_end=160, hist=x['hist'][:160]) for x in o[:12]]), open(D + 'rssmoke.json', 'w'))
R = json.load(open(D + 'in_DB7.json'))['rows']; [json.dump(dict(plan=p, rows=R), open(D + f'in_{p}.json', 'w')) for p in ('W5S', 'HG7')]
