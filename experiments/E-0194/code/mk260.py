"""mk260.py (host): step 260, DOES X'S RANKING OF THE STATE HEADS EARN ANYTHING? (Codex c177, partner p125) Arm XP = arm X's own tables with the state heads' names shuffled: the same bytes at every token, the same number of heads at every width, the same KV steps, items, seeds, codec, cap; only WHICH head takes each step is random. One permutation of the 768 heads for each sampling seed, the same for all items. No labels. N8 .50, 400 texts: q179b50XP0, 1 from q179b50X0, 1
A check of our own claim (the criterion), no rival and no gate for a method
FROZEN before any output (main grader with the end rule, items bootstrap): X - XP on all 400: lower end > 0: the ranking is credited with that much; upper end < 0: the ranking HARMS; else no credit shown. By task told beside, both ways
Forecast (lead): XP 48 against X 58: puzzles 52 (X 73.9), maths 43 (39.6)"""
import json,os,numpy as np
from verify179 import walk
SP='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/'
for z in '01':
    d=json.load(open(SP+f'q179b50X{z}.json'));P=np.random.default_rng(2600+int(z)).permutation(768).tolist();c={};mx=0
    for r in d['rows']:
        q=r['meta'];p=len(r['prompt_ids']);t0=q['tab'];k=json.dumps(t0)
        t=[[n,{a:([[w,sorted(P[h] for h in g)] for w,g in v] if a=='m' else v) for a,v in e.items()}] for n,e in t0]
        if k not in c: c[k]=1;a,b=(walk(json.loads(json.dumps(y)),p,p+12288,q['M'],every=False) for y in(t0,t));assert a==b,'bytes differ'
        q['tab']=t;q['arm']+='P';q['by']='X, state heads shuffled';assert r['rid'].count('b50X')==1;r['rid']=r['rid'].replace('b50X','b50XP')
    f=SP+f'q179b50XP{z}.json';assert not os.path.exists(f);json.dump(d,open(f,'w'));print(f,len(d['rows']),'tables',len(c),'heads 0..5 ->',P[:6])
