# H19 (registered 11-17 20:0x before any pool value; the decision-(3) offline test): M = ln J + b1 * mbar + b2 * g, mbar = mean MLP bits,
# g = depth tilt (h18_fit.g). (b1, b2) per model on the swap directions only: max right count, then min |b|; held-out = top-5 pool rule.
import json,numpy as np,glob
exec(open('h18_fit.py').read().split('out={}')[0])
def mb(a):
    w=a['q']['w'] if 'q' in a else a['w']; return float(np.mean([w[k] for k in ('mlp.gate_proj','mlp.up_proj','mlp.down_proj')]))
out={}
for m,D in DIR.items():
    A={c['id']:c['arch'] for c in json.load(open(S+f'../twin/onpSW_plan_{m}.json'))['configs']}; J={}
    for f in glob.glob(S+f'save/awq_table/{SRC[m]}/{m}/shard*.jsonl'):
        for x in map(json.loads,open(f)): J[x['id']]=float(np.mean(np.log(np.clip(x['J'],1e-6,None))))
    dJ=np.array([J[a]-J[b] for a,b in D]); dm=np.array([mb(A[a])-mb(A[b]) for a,b in D]); dg=np.array([g(A[a])-g(A[b]) for a,b in D])
    G=np.round(np.arange(-10,10.001,0.05),2); best=(-1,)
    for b1 in G:
        r=((dJ[:,None]+b1*dm[:,None]+G[None]*dg[:,None])<0).sum(0)
        for b2,ri in zip(G,r):
            k=(ri,-(abs(b1)+abs(b2)))
            if k>best[:2]: best=(ri,-(abs(b1)+abs(b2)),b1,b2)
    print(m,'dm',np.round(dm,3),'| best',best[0],'/',len(D),'b1',best[2],'b2',best[3]); out[m]=[float(best[2]),float(best[3])]
json.dump(out,open('h19_beta.json','w'))
