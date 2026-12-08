# H18 (registered 11-17 19:5x before any value): M = ln J + beta * g, g = depth-weighted MLP bit tilt = mean_l (1 - 2l/(L-1)) (b_l - mean b),
# b_l = layer l's mean MLP (gate/up/down) bits. beta fitted PER MODEL on the benchmark-measured swap directions only (largest right count,
# smallest |beta| on ties); held-out test = the registered top-5 pool rule (h18_pool.py). Adoption still needs user decision (3).
import json,numpy as np,glob,sys
S='/home1/leesangjun/SJ/actquant/search/'
def g(a):
    w=a['q']['w'] if 'q' in a else a['w']; b=np.mean([w[k] for k in ('mlp.gate_proj','mlp.up_proj','mlp.down_proj')],0); L=len(b)
    return float(np.mean((1-2*np.arange(L)/(L-1))*(b-b.mean())))
DIR={'Qwen3-8B':[('mlpx:4.750:down','mlpx:4.750:SR'),('mlpx:4.750:early','mlpx:4.750:SR'),('mlpx:4.750:knap','mlpx:4.750:SR'),('w5:mlp','w5:S0'),('w5:mid','w5:S0'),('w5:knap','w5:S0')],
     'Llama-3.1-8B-Instruct':[('cswap:4.527:OTO','cswap:4.527:OOO'),('cswap:4.527:OTT','cswap:4.527:OOT'),('cswap:4.527:TTO','cswap:4.527:TOO'),('cswap:4.527:TTT','cswap:4.527:TOT')]}
SRC={'Qwen3-8B':'2611171330_propSW','Llama-3.1-8B-Instruct':'2611171500_propSWL'}
out={}
for m,D in DIR.items():
    A={c['id']:c['arch'] for c in json.load(open(S+f'../twin/onpSW_plan_{m}.json'))['configs']}
    J={}
    for f in glob.glob(S+f'save/awq_table/{SRC[m]}/{m}/shard*.jsonl'):
        for x in map(json.loads,open(f)): J[x['id']]=float(np.mean(np.log(np.clip(x['J'],1e-6,None))))
    dJ=np.array([J[a]-J[b] for a,b in D]); dg=np.array([g(A[a])-g(A[b]) for a,b in D])
    bs=np.round(np.arange(-20,20.001,0.01),2); r=np.array([((dJ+b*dg)<0).sum() for b in bs]); best=r.max(); cand=bs[r==best]; beta=float(cand[np.argmin(abs(cand))])
    print(m,'dlnJ',np.round(dJ,3),'dg',np.round(dg,3),'| right at beta 0:',int(((dJ)<0).sum()),'/',len(D),'| best',best,'beta',beta,'range',cand.min(),cand.max())
    out[m]=beta
json.dump(out,open('h18_beta.json','w'))
