"""score49.py: step 49 (mk194g.py). DB / DBE / HCW on broken and matched ZebraLogic items, by the arm whose text it is; strict right (stopped and parsed), valid JSON, solution present, cells right; mean over 4 seeds, item bootstrap; frozen verdict"""
import json,sys,os,numpy as np
R='/SSD/actquant_rloop/';sys.path.insert(0,R+'work/rloop/experiments/E-0099/code');from tasks99 import zebra_score
from transformers import AutoTokenizer
T=AutoTokenizer.from_pretrained(R+'models/q35_4b_w4awqclipstd_bf16')
def sol(a):
    """last object after a "solution" key, also inside broken JSON"""
    i=a.rfind('"solution"');j=a.find('{',i) if i>=0 else -1
    if j<0: return None
    try: s,_=json.JSONDecoder().raw_decode(a[j:]);return s if isinstance(s,dict) and s else None
    except Exception: return None
def cells(s,g): return bool(s) and all(isinstance(s.get(f'House {r[0]}'),dict) and str(s[f'House {r[0]}'].get(c,'')).lower().strip()==str(v).lower().strip() for r in g['rows'] for c,v in zip(g['header'][1:],r[1:]))
def look(t,st,g):
    a=t.split('</think>')[-1];s=sol(a);m=a[a.find('{'):a.rfind('}')+1]
    try: J=isinstance(json.loads(m),dict)
    except Exception: J=False
    return dict(right=float(st)*float(zebra_score(a,g)['value']),json=float(J),solution=float(s is not None),cells=float(cells(s,g)))
V={};C={}
for x in('DBX_0','DBX_1','HC_0'):
    f=R+f'E-0194/b/ansG_{x}.jsonl';assert os.path.exists(f+'.info.json'),f
    for l in open(f): r=json.loads(l);m=r['meta'];k=(r['group'],m['src']);C[k]=m['cohort'];V.setdefault((k,m['arm']),[]).append(look(T.decode(r['gen'],skip_special_tokens=False),r['stopped'],m['gold']))
A=('DB','DBE','HCW');Z=('right','json','solution','cells');g0=np.random.default_rng(0);o={}
for c in('fail','ok'):
    for s in('DBX','DB7v','both'):
        G=[k for k in sorted(C) if C[k]==c and s in(k[1],'both')];M={a:np.array([[100*np.mean([v[q] for v in V[k,a]]) for q in Z] for k in G]) for a in A};assert all(len(V[k,a])==4 for k in G for a in A);ix=g0.integers(0,len(G),(10000,len(G)));print('##',c,'texts of',s,len(G),{a:dict(zip(Z,M[a].mean(0).round(1).tolist())) for a in A})
        for a,b in(('DBE','DB'),('HCW','DB'),('HCW','DBE')): d=(M[a]-M[b])[:,0];q=np.percentile(d[ix].mean(1),(2.5,97.5));o[c,s,a+b]=(d.mean(),*q);print('    %s - %s right %+.1f [%.1f, %.1f]'%(a,b,d.mean(),*q))
        if s=='both': o[c]={a:M[a][:,0].mean() for a in A};print('    right per item, DB',M['DB'][:,0].tolist())
f=o['fail'];e=o['fail','both','DBEDB'];h=o['fail','both','HCWDB'];print('VERDICT:','ANSWER WRITES' if e[1]>0 and f['DBE']>=95 else 'CHANCE SLIP' if e[1]<=0 else 'open','|','THE PLAN REPAIRS THEM' if h[1]>0 and h[0]>=e[0]/2 else 'plan repair not shown','| matched near ceiling',{a:v>=95 for a,v in o['ok'].items()})
