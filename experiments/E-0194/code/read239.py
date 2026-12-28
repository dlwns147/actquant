"""read239.py (host): step 239 by the frozen rule of mk239.py"""
import json,numpy as np;D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/q179c50V_o';M={}
for k in range(1,9):
    z=np.load(D+f'{k}.jsonl.sx.npz')
    for l in open(D+f'{k}.jsonl'):
        x=json.loads(l);q,a=x['rid'][:-2].split('_239');t=2048
        if a!='R': M.setdefault(a,{})[q]=z[x['rid']][x['meta']['tab'][0][0]-len(x['prompt_ids']):,2].sum()
G=sorted(M['D4']);A={a:np.array([M[a][q] for q in G]) for a in M};ix=np.random.default_rng(0).integers(0,len(G),(10000,len(G)));o=[f'{len(G)} texts, mean summed KL (uncut || cut): '+'  '.join(f'{a} {A[a].mean():.1f}' for a in A)]
for a,b in(('D4','D3'),('D4','D2'),('a4','D4'),('b4','D4'),('N4','A4'),('B4','A4'),('P4','A4'),('N3','A4'),('P3','N3'),('A6','A4'),('Z4','Z3'),('Z3','Z2')):
    R=A[a][ix].mean(1)/A[b][ix].mean(1);o.append(f'{a} / {b} = {A[a].mean()/A[b].mean():.3f} [{np.quantile(R,.025):.3f}, {np.quantile(R,.975):.3f}]')
print('\n'.join(o));open('../read239.txt','w').write('\n'.join(o)+'\n')
