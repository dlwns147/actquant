"""expo242.py: how long X really keeps each state head at 6 / 4 / 3 / 2 bit: schedule cut at the length the text reached. -> expo242.npz: mean tokens a text [cell, 768, 4 widths], share of texts with >= 1,024 tokens at that width"""
import json,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';W=(6,4,3,2);out={}
for c in('a50','a60','b50','b60','c50','c60'):
    R={(y['seed'],y['p']):y for y in json.load(open(D+f'E-0194/b/results/side_q179{c}X.json'))['rows'].values()};t=np.zeros((768,4));f=np.zeros((768,4));m=0
    for s in(0,1):
        for r in json.load(open(D+f'E-0191/specs/q179{c}X{s}.json'))['rows']:
            y=R.get((r['seed'],len(r['prompt_ids'])))
            if y is None: continue
            n=y['n'];p=len(r['prompt_ids']);w=np.full(768,8);at=np.zeros(768);u=np.zeros((768,4));m+=1
            for tok,e in r['meta']['tab']+[[p+n,{}]]:
                g=min(tok,p+n)
                for b,h in (e.get('m') or [])if isinstance(e,dict) else []:
                    for x in h:
                        if w[x]<8 and w[x]!=b: u[x,W.index(w[x])]+=max(0,g-at[x])
                        w[x]=b;at[x]=g
            for x in np.where(w<8)[0]: u[x,W.index(w[x])]+=max(0,p+n-at[x])
            t+=u;f+=u>=1024
    out[c]=np.stack([t/m,f/m]);q=out[c][1];print(c,'rows',m,'heads with >= 1,024 tokens in at least half of the texts at 6 4 3 2:',[(q[:,i]>=.5).sum() for i in range(4)],'| L0 heads 16, 17, 6 at 4 bit',q[[16,17,6],1].round(2),'| mean tokens a head',out[c][0].mean(0).round(0))
np.savez_compressed('../expo242.npz',**out)
