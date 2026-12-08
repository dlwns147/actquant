import json, csv, os, sys, types, time, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); os.chdir('/home1/leesangjun/SJ/actquant/search'); sys.path.insert(0, '.')
from utils.func import get_net_info
m='Qwen3-8B'; cfg=json.load(open('config/qwen3.json'))[m]; T='awq_kivi_think_w234k234v234_g128r128_sk8_t16384'
mem=lambda a: get_net_info(a, cfg, {'w':128,'k':128,'v':128}, n_token=16384, residual_length=128, attn_sink=8)['memory']/2**30
A=json.load(open('save/awq_table/bo3/Qwen3-8B_eps_moo4_keep/iter_200.stats'))['archive']
t=time.time(); M=[mem(e[0]) for e in A]; print('mem calc',time.time()-t,'s for',len(A))
S0=list(csv.DictReader(open(f'save/awq_table/2611030000_{m}_{T}_p2sel_moo4_keep/archs.csv'))); KN=list(csv.DictReader(open(f'save/awq_table/2611101700_{m}_{T}_finals/archs.csv')))
def wv(a): w=a['q']['w']; return np.concatenate([np.array(w[k],float) for k in sorted(w)])
out={}
for si,ki in [(3,7),(6,13)]:
    s=json.loads(S0[si]['arch_json']); k=json.loads(KN[ki]['arch_json']); ms=mem(s); mk=mem(k)
    box=[i for i,x in enumerate(M) if abs(x-ms)<=0.02]
    J=np.array([A[i][1] for i in box]); order=np.argsort(J)
    dk=np.array([np.abs(wv(A[i][0])-wv(k)).mean() for i in box]); ds=np.array([np.abs(wv(A[i][0])-wv(s)).mean() for i in box])
    print(S0[si]['budget'],'S0 mem',round(ms,3),'knap mem',round(mk,3),'| box n',len(box),'| J range',J.min(),J.max(),'| W-dist to knapsack: min',dk.min().round(3),'median',np.median(dk).round(3),'| S0 to knapsack',np.abs(wv(s)-wv(k)).mean().round(3))
    print('   10 nearest-to-knapsack: J ranks',sorted(int(np.where(order==j)[0][0]) for j in np.argsort(dk)[:10]),'of',len(box))
    out[S0[si]['budget']]=dict(short=[box[j] for j in order[:50]], near=[box[j] for j in np.argsort(dk)[:10]])
json.dump(out,open('/home1/leesangjun/SJ/actquant/search/tests/analysis/reach_idx.json','w'))
