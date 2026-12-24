"""read26b.py (post hoc): ZebraLogic, step 26: what the lost items are. Lenient grading = only the "solution" object is read (an unescaped quote in "reasoning" no longer voids the answer), all cells must match the gold; both arms alike"""
import json,re,collections,numpy as np
R='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';L=lambda f:{u['id']:u for u in map(json.loads,open(R+f))}
S={'HF':'E-0194/b/results','RSR':'E-0190/results/s2','EE':'E-0187/results'};n=lambda s:re.sub(r'[^a-z0-9]','',str(s).lower())
def lenient(t,g):
    a=t.split('</think>')[-1] if '</think>' in t else ''
    for m in reversed(list(re.finditer(r'"solution"\s*:\s*',a))):
        try: o,_=json.JSONDecoder().raw_decode(a[m.end():])
        except Exception: continue
        try: return all(n({n(k):v for k,v in o[f'House {r[0]}'].items()}.get(n(c),''))==n(v) for r in g['rows'] for c,v in zip(g['header'][1:],r[1:]))
        except Exception: return False
    return None
O={};K=None
for a,d in S.items():
    u=L(d+f'/pu_{a}_zebra.jsonl');w=L(d+f'/rows_{a}_zebra.jsonl');o={}
    for k in u:
        x=lenient(w[k]['text'],w[k]['gold']);s=u[k]['value']>0;cap=bool(u[k]['hit_cap']);nt='</think>' not in w[k]['text']
        o[k]=(s,bool(s or (x and not cap)),'right' if s else 'cut' if cap else 'ended inside the thinking' if nt else 'solution right, format broken' if x else 'solution wrong' if x is False else 'no solution found',w[k]['n_gen'])
    O[a]=o;K=sorted(o);print(a,'strict %.1f lenient %.1f'%tuple(100*np.mean([o[k][i] for k in K]) for i in(0,1)),dict(collections.Counter(o[k][2] for k in K)))
rg=np.random.default_rng(0);J=rg.integers(0,len(K),(10000,len(K)))
for a,b in(('HF','RSR'),('HF','EE'),('RSR','EE')): d=np.array([100.*O[a][k][1]-100.*O[b][k][1] for k in K]);print('lenient',a,'-',b,'%+.1f [%.1f, %.1f]'%(d.mean(),*np.percentile(d[J].mean(1),[2.5,97.5])))
