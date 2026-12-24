"""readF1b.py: the finished ZebraLogic answers F1 gets wrong: cells wrong, letter-case only?, row / column swaps, is the gold solution value set in the thinking; prints examples"""
import json,collections,re,numpy as np
R='/SSD/actquant_rloop/';d=lambda f:{w['id']:w for w in map(json.loads,open(f))}
f=d(R+'E-0194/b/results/rows_F1_zebra.jsonl');pf=d(R+'E-0194/b/results/pu_F1_zebra.jsonl');ph=d(R+'E-0190/results/s2/pu_RSR_zebra.jsonl');C=collections.Counter();ex=[];cs=[];sz=collections.defaultdict(list)
for i,w in f.items():
    g=w['gold'] if isinstance(w['gold'],dict) else eval(w['gold']);sz[len(g['rows'])].append((pf[i]['value'],ph[i]['value']))
    if pf[i]['value']==1: continue
    if w['hit_cap']: C['cap']+=1;continue
    t=w['text'];p=t.rfind('</think>');a=t[p+8:] if p>=0 else '';C['HX right' if ph[i]['value']==1 else 'HX wrong too']+=1
    if p<0: C['ended in thinking']+=1;continue
    m=a[a.find('{'):a.rfind('}')+1]
    try: J=json.loads(m)
    except Exception as e: C['json broken']+=1;ex.append((i,'BROKEN',a[:700],str(g)[:500]));continue
    s=J.get('solution')
    if not isinstance(s,dict): C['no solution part']+=1;ex.append((i,'NOSOL',a[:500],str(g)[:300]));continue
    n=lambda x:re.sub(r'[^a-z0-9]','',str(x).lower());bad=[];keymiss=0
    for r in g['rows']:
        h=s.get('House '+str(r[0]),{}) or {};
        for c,v in zip(g['header'][1:],r[1:]):
            if c not in h: keymiss+=1;bad.append((r[0],c,v,'KEY MISSING',list(h)[:6]))
            elif str(h[c])!=v: bad.append((r[0],c,v,h[c],'case/spacing' if n(h[c])==n(v) else 'other'))
    k='key wrong' if keymiss else ('letter form only' if bad and all(b[-1]=='case/spacing' for b in bad) else 'cells wrong');C[k]+=1;cs.append(len(bad));C[f'  {k}, 1-2 cells']+=len(bad)<=2;ex.append((i,k,str(bad[:5]),''))
print(dict(C));print('wrong cells quartiles',np.percentile(cs,[25,50,75]) if cs else '');print('by houses: F1, HX, n',{k:(round(100*np.mean([a for a,_ in v]),1),round(100*np.mean([b for _,b in v]),1),len(v)) for k,v in sorted(sz.items())})
by=collections.defaultdict(list);[by[e[1]].append(e) for e in ex]
for k,v in by.items():
    print('=====',k,len(v))
    for e in v[:6]: print(' ',e[0],e[2][:600].replace('\n',' '),'| GOLD' if e[3] else '',e[3][:300])
