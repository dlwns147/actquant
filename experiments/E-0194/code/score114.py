"""score114.py (host): step 114 (b), written before any output. 128 whole right texts of the exact state, all tokens forced, deployed plans against the exact state (ZERO, step 96) and paired against HXu. Positive = the plan is worse. st row i = [log p(gen[i+1]), log p(</think>), ., entropy].
think: loss over thinking tokens (its </think> left out); close: fall of the log-odds of </think> at its own place; early: change of the expected number of closes before it (sum of p(</think>)); struct / values: loss at the answer's structure tokens / inside the solution (puzzles); slip: probability lost at answer tokens the exact state is sure of (p >= .99), puzzles, x 100 per text"""
import json,os,numpy as np
from tokenizers import Tokenizer
A='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';T=Tokenizer.from_file(A+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');TE=248069;N='HXu HXp I7 G7 G8 A2 A2p DBu DBp U4S'.split()
SP={x['rid']:x for i in(0,1) for x in json.load(open(A+f'E-0191/specs/t96_{i}.json'))['rows']};I=sorted(SP);Z={}
for a in ['ZERO']+N:
    d={}
    for i in(0,1):
        f=A+(f'E-0191/out/f/t96_{i}_ZERO.jsonl' if a=='ZERO' else f'E-0194/b/t114_{a}_{i}.jsonl')
        if not os.path.exists(f+'.info.json'): continue
        for r in map(json.loads,open(f)): g=SP[r['rid']]['hist'];assert r['gen'][:len(g)]==g and r['stat_from']==0;d[r['rid']]=np.array(r['st'],float)[:len(g)-1]
    if len(d)==128: Z[a]=d
    else: print('not in',a,len(d))
def cls(k):
    g=SP[k]['hist'];n=g.index(TE);c=np.zeros(len(g)-1,int);z=SP[k]['meta']['task']=='zebra';full='';on=False;c[n-1]=9
    for i in range(n,len(g)-1): t=T.decode([g[i+1]]);full+=t;on=on or ('"solution"' in full if z else 'boxed' in full);c[i]=1 if any(q in t for q in '"{}:,\n') else 2 if on else 3
    return c,n
M={k:cls(k) for k in I};zb=np.array([SP[k]['meta']['task']=='zebra' for k in I]);lo=lambda l:l-np.log1p(-np.exp(np.minimum(l,-1e-4)))
def meas(a):
    o=[]
    for k in I:
        e,p=Z['ZERO'][k],Z[a][k];c,n=M[k];d=e[:,0]-p[:,0];u=(c>0)&(c<9)&(e[:,0]>=np.log(.99));o.append([d[c==0].sum(),lo(e[n-1,1])-lo(p[n-1,1]),np.exp(p[:n-1,1]).sum()-np.exp(e[:n-1,1]).sum(),d[c==1].sum(),d[c==2].sum(),100*(np.exp(e[u,0])-np.exp(p[u,0])).sum()])
    return np.array(o)
Q=('think','close','early','struct','values','slip');rg=np.random.default_rng(114)
def ci(d): j=rg.integers(0,len(d),(5000,len(d)));q=np.percentile(d[j].mean(1),(2.5,97.5));return d.mean(),q[0],q[1]
s=lambda v:'%+.3f [%+.3f, %+.3f]'%v;D={a:meas(a) for a in N if a in Z};S=lambda q,x:x[zb] if q in('struct','values','slip') else x
print('against the exact state');[print(f'{a:4s}',' | '.join(f'{q} {s(ci(S(q,D[a][:,i])))}' for i,q in enumerate(Q))) for a in D]
if 'HXu' in D:
    print('minus HXu, paired')
    for a in D:
        if a=='HXu': continue
        r={q:ci(S(q,D[a][:,i]-D['HXu'][:,i])) for i,q in enumerate(Q)};print(f'{a:4s}',' | '.join(f'{q} {s(v)}' for q,v in r.items()))
        if a=='I7': w=[q for q in('close','struct','values','slip') if r[q][1]>0];b=all(r[q][0]<=0 for q in('close','struct','values','slip'));print('  FROZEN:','LOCAL: '+', '.join(w) if w else 'NOT SEEN on right texts of the exact state: own trajectory' if b else 'OPEN')
