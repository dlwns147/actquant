"""fix8_165.py (host): what would 'state 8 bit for ever + KV 4 > 3 > 2' score UNDER the cap? It fits only until all KV is at 2 bit: about 1,627 tokens before the class's last token. Bound from the JC texts: right only if the text ended before that token (JC lowers KV later than this rival could, so its score is an upper guess, not a measurement)"""
import json,numpy as np,collections
R='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';D=R+'E-0194/b/results/pu24_'
import glob
P={}
for f in glob.glob(R+'E-0191/specs/bd50cJC_*.json'):
    for r in json.load(open(f))['rows']: P[(r['meta']['idx'],r['meta']['arm'],r['seed'])]=(len(r['prompt_ids']),r['meta']['M'])
r=next(iter(P.items()));print(r)
WIN,UB,B2=8388608,14598240,598016
def load(n):
    o={}
    for t in('math','zebra'):
        for x in map(json.loads,open(f'{D}{n}_{t}.jsonl')): o[x['id']]=x
    return o
A={k:load(v) for k,v in dict(JC='d50cJC',JK='d44cJK',K='d40cK').items()};x=next(iter(A['JC'].values()));print({k:v for k,v in x.items() if len(str(v))<80})
pl={k[0]:v for k,v in P.items()}
def idx(i,x): return int(x.get('idx',i.split('#')[0].split('_')[-1].split('m')[-1]))
lim={}
for i,x in A['JC'].items():
    p,M=pl[idx(i,x)] if idx(i,x) in pl else (None,None);nb=(M-UB-WIN)//B2;lim[i]=((nb+1)*128+128+ -p,p)
g=collections.defaultdict(list);[g[i.split('#')[0]].append(i) for i in A['JC']];G=sorted(g);W=np.random.default_rng(1).integers(0,len(G),(10000,len(G)))
v=lambda f:np.array([np.mean([f(i) for i in g[q]]) for q in G])*100;ci=lambda d:f'{d.mean():+.1f} [{np.percentile(d[W].mean(1),2.5):.1f}, {np.percentile(d[W].mean(1),97.5):.1f}]'
a=v(lambda i:float(A['JC'][i]['value'])*(A['JC'][i]['n_gen']<=lim[i][0]));jk=v(lambda i:float(A['JK'][i]['value']))
L=np.array([l[0] for l in lim.values()]);print('last token written that still fits, median',np.median(L),L.min(),L.max());print('JC ends right within it: %.1f ; JC %.1f ; JK %.1f'%(a.mean(),v(lambda i:float(A['JC'][i]['value'])).mean(),jk.mean()),'| minus JK',ci(a-jk))
print('JC texts longer than it: %.1f %%'%(100*np.mean([A['JC'][i]['n_gen']>lim[i][0] for i in lim])))
