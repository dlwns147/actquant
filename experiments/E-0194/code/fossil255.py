"""fossil255.py (host): step 255, no GPU: DOES A STATE ERROR STAY IN THE KV? (c177: Codex, Fable apart) Rows of step 253: 128 tokens at 2 bit, then 6 bit again. KL a token by lag after the stretch's end. A head's own residue fades by its half life; what is left long after it must sit in the KV written meanwhile (or in state heads it has moved: an upper bound of the KV's share)
FROZEN before the output (Fable's number): share = KL a token at lag 1,536 to 2,048 / KL a token in the first 128. Under 10 %: no lasting record worth pricing, direction dead. Forecast Fable 12 % (5 to 30); lead 5 %"""
import json,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';SP=D+'E-0191/specs/q179c50V_w';B=D+'E-0194/b/q179c50V_w';L=[0,128,256,512,1024,1536,2048,3072];V={}
for b in range(1,9):
    d=json.load(open(SP+f'{b}.json'));z=np.load(B+f'{b}.jsonl.sx.npz')
    for r in d['rows']:
        a=r['meta']['arm'][4:]
        if a not in('A20','A40','A60','F60','S60'): continue
        e=r['meta']['st'][1]-len(r['prompt_ids'])-1;x=z[r['rid']][:,2];stop=r['meta']['n1']-len(r['prompt_ids'])      # thinking tokens only
        V.setdefault(a,[]).append([x[e+u:e+v].mean() if e+v<=stop else np.nan for u,v in zip(L,L[1:])])
G=np.random.default_rng(255)
print('KL a token by lag, bins',L)
for a,v in V.items():
    v=np.array(v);ok=~np.isnan(v[:,5]);w=v[ok];i=G.integers(0,len(w),(10000,len(w)));s=w[i,5].mean(1)/w[i,0].mean(1)
    print(a,'texts with 2,048 tokens after',ok.sum(),'|',' '.join('%.5f'%q for q in np.nanmean(v,0)),'| share %.1f %% [%.1f, %.1f]'%(100*w[:,5].mean()/w[:,0].mean(),*np.percentile(100*s,[2.5,97.5])))
