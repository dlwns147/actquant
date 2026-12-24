"""score55.py [s]: step 55 (mk194m.py). Per structural answer token (text holds a double quote, a backslash or a new line): log-odds of the right token, capped at 9, and break chance; arms N R0 R11 R16 RB XT"""
import json,sys,numpy as np
from transformers import AutoTokenizer
B='/SSD/actquant_rloop/';T=AutoTokenizer.from_pretrained(B+'models/q35_4b_w4awqclipstd_bf16');A=('N','R0','R11','R16','RB','XT');V={};G={};C={}
for i in(sys.argv[1:] or range(4)):
    for r in map(json.loads,open(B+f'E-0194/b/ansM_{i}.jsonl')):
        m=r['meta'];g=r['gen'];n=len(g)-m['t'];s=np.array(r['st'],float);assert len(s)>=n;V[r['group'],m['arm']]=s[-n:,0];G[r['group']]=g[m['t']:];C[r['group']]=m['cohort']
K=sorted(G);H={a:[] for a in A};O={a:[] for a in A};M={a:[] for a in A};Hn={a:[] for a in A};W=[]
for k in K:
    z=np.array([any(c in T.decode([t]) for c in '"\\\n') for t in G[k]]);p={a:np.exp(V[k,a]) for a in A};lo={a:np.clip(np.log(np.clip(p[a],1e-9,1))-np.log(np.clip(1-p[a],1.234e-4,1)),-20,9) for a in A}
    i=np.flatnonzero(z)[np.argmin((lo['N']-lo['XT'])[z])];W.append((lo['N'][i]-lo['XT'][i],repr(T.decode(G[k][max(0,i-6):i])),repr(T.decode([G[k][i]])),*[round(float(lo[a][i]),1) for a in A]))
    for a in A: H[a].append((1-p[a])[z].sum());Hn[a].append((1-p[a])[~z].sum());O[a].append(lo[a][i]);M[a].append(lo[a][z].mean())
H,O,M,Hn=[{a:np.array(v) for a,v in q.items()} for q in(H,O,M,Hn)];co=np.array([C[k] for k in K]);rg=np.random.default_rng(0);f=lambda d,j:'%+.2f [%.2f, %.2f]'%(d.mean(),*np.percentile(d[j].mean(1),(2.5,97.5)))
for c in('all',*sorted(set(co))):
    q=np.flatnonzero((co==c)|(c=='all'));j=rg.integers(0,len(q),(10000,len(q)));print('##',c,len(q))
    for a in A: print('  ',a,'break chance per answer %.1f %%, summed %.3f; other tokens summed %.3f; log-odds at the picked token %.2f, all structural %.2f'%(100*(1-np.exp(-H[a][q])).mean(),H[a][q].mean(),Hn[a][q].mean(),O[a][q].mean(),M[a][q].mean()))
    print('   N - XT summed break chance',f((H['N']-H['XT'])[q],j))
    for nm,Z in(('picked token',O),('all structural',M),('minus summed break chance',{a:-H[a] for a in A})):
        g={a:(Z[a]-Z['N'])[q] for a in A[1:]};b=lambda x:'%.2f [%.2f, %.2f]'%(x[0],*np.percentile(x[1],(2.5,97.5)));gb=g['RB'][j].mean(1);R=lambda d:(d.mean()/g['RB'].mean(),d[j].mean(1)/gb);print('  ',nm,'gains',{a:f(g[a],j) for a in g});print('      share of RB: R11',b(R(g['R11'])),'R16',b(R(g['R16'])),'sum',b(R(g['R11']+g['R16'])),'R0',b(R(g['R0'])))
W.sort();print('picked tokens, largest loss first: loss, before, token, log-odds',A);[print('  ',*w) for w in W[:15]]
