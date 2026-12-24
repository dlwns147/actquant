"""score43.py: step 43. R0 / ALL / L10_17 / XH on F1's lost and matched right puzzles; lost split (partner p13) into WRAPPER = solution object recoverable from F1's own answer, OMITTED = none. Official value (score169's zebra_score on the text after </think>, capped = wrong), valid JSON, solution present, cells right; mean over 2 seeds, item bootstrap"""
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
W={w['id']:w for w in map(json.loads,open(R+'E-0194/b/results/rows_F1_zebra.jsonl'))};V={};C={}
for f in(R+'E-0194/b/ansF1_0.jsonl',R+'E-0194/b/ansF1_1.jsonl',R+'E-0194/b/ansF1_T.jsonl',R+'E-0191/out/f/ansF1Xs.jsonl',R+'E-0191/out/f/ansF1XL.jsonl',R+'E-0191/out/f/ansF1XA.jsonl',*[R+f'E-0194/b/ansK_{x}.jsonl' for x in('A1','F1u','HC','A1u','HX','DB7v','A1E','A1L0','A1L11','A1L16','F1L11','F1L16')]):
    if not os.path.exists(f+'.info.json'): print('missing',f);continue
    for l in open(f):
        r=json.loads(l);m=r['meta'];k=r['group'];V.setdefault((k,m['arm']),[]).append(look(T.decode(r['gen'],skip_special_tokens=False),r['stopped'],m['gold']))
        if m['cohort']=='ok': C[k]='matched right'
        else: C[k]='WRAPPER' if sol(W[k]['text'].split('</think>')[-1]) is not None else 'OMITTED'
A=[a for a in('R0','L10_17','ALL','XH','XL','XA','T','A1','F1u','HC','A1u','HX','DB7v','A1E','A1L0','A1L11','A1L16','F1L11','F1L16') if any(x[1]==a for x in V)];g0=np.random.default_rng(0)
for c in('WRAPPER','OMITTED','matched right','all'):
    G=[k for k in sorted(C) if c in(C[k],'all')];print('##',c,len(G));M={a:np.array([[np.mean([v[q] for v in V[k,a]]) for q in('right','json','solution','cells')] for k in G]) for a in A}
    for a in A: print('  ',a,dict(zip(('right','json','solution','cells'),(100*M[a].mean(0)).round(1).tolist())))
    ix=g0.integers(0,len(G),(10000,len(G)))
    for a,b in(('A1','R0'),('A1L0','A1'),('A1L11','A1'),('A1L16','A1'),('A1L0','A1L11'),('A1L0','A1L16'),('F1L11','R0'),('F1L16','R0'),('A1E','A1'),('A1E','ALL'),('HC','HX'),('HX','R0'),('DB7v','R0'),('A1u','R0'),('A1u','A1'),('A1u','HC'),('A1u','ALL'),('F1u','R0'),('HC','R0'),('A1','HC'),('A1','ALL'),('T','R0'),('XL','XH'),('XA','XH'),('XL','R0'),('ALL','R0'),('L10_17','R0'),('XH','R0'),('XH','ALL')):
        if a in M and b in M: d=100*(M[a]-M[b])[:,0];q=np.percentile(d[ix].mean(1),(2.5,97.5));print('     %s - %s right %+.1f [%.1f, %.1f]'%(a,b,d.mean(),*q))
