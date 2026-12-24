"""trans68.py: review 1225-0345 D1, no GPU. never-used puzzles: correct table at 4,096 (step 65; texts closed before = natural answer) against the end (step 62); by size. HC against the switch"""
import json,numpy as np
from final194 import B,od,get,J
R={}
for n,ps in dict(HC=('HCq0','HCq1'),SW=('F1uq0','F1uq1')).items():
    v={};[v.update({u['id']:u['value']>0 for u in J(f'{od}/pu_hw{a}_zebra.jsonl')}) for a in ps];U={k:u for k,u in get('fz'+n).items() if u[3]=='zebra'}
    R[n]={k:(v.get(k,U[k][0]>0),U[k][0]>0,U[k][1]>0,k in v) for k in U}
H={}
for i in range(7):
    for r in json.load(open(f'{B}/E-0191/specs/bfz_HC_0{i}.json'))['rows']: H[r['group']]=len(r['meta']['gold']['rows'])
I=sorted(R['HC']);h=np.array([H[k] for k in I]);rg=np.random.default_rng(0)
cat=lambda t:('R' if t[0] else 'W')+('>right' if t[1] else '>cut' if t[2] else '>wrong')
for nm,m in(('all',h>0),('2-4 houses',h<=4),('5-6 houses',h>=5)):
    ix=np.where(m)[0];j=rg.integers(0,len(ix),(10000,len(ix)));print('##',nm,len(ix))
    for c in('R>right','R>cut','R>wrong','W>right','W>cut','W>wrong'):
        a,b=[np.array([100.*(cat(R[n][I[i]])==c) for i in ix]) for n in('HC','SW')];d=b-a;print('  %-8s HC %3d SW %3d | SW - HC %+.1f [%.1f, %.1f]'%(c,(a>0).sum(),(b>0).sum(),d.mean(),*np.percentile(d[j].mean(1),(2.5,97.5))))
