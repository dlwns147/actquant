# select 48 heads (2 per GDN layer) incl. H-a disagreement heads; write tag files by layer and bits for whole plans
import numpy as np, json
Z=np.load('results/p69/costs69.npz'); c=Z['mean'].reshape(24,32,5)
B={k:np.load(v) for k,v in {'H7':'results/p69/dp/bits_H7.npy','HG7':'results/p69/dp/bits_HG7.npy','DB7':'results/p52/bits_DB7.npy','H9':'results/p69/dp/bits_H9p09.npy','HG9':'results/p69/dp/bits_HG9p09.npy','DB9':'results/p52/bits_DB9p09.npy'}.items()}
for k,b in B.items(): np.save(f'results/p71/bits/{k}.npy',b.astype(np.int64))
must={}
for o in ('DB7','HG7'):
    for h in np.where((B['H7']==2)&(B[o]>=4))[0]: must.setdefault(h//32,[]).append(h%32)
rng=np.random.default_rng(71); sel=[]
for j in range(24):
    o=np.argsort(-c[j,:,0]); hs=list(dict.fromkeys(must.get(j,[])))[:2]
    for cand in (o[0], o[16]):   # costliest head at width 2 and a median-cost head
        if len(hs)<2 and int(cand) not in hs: hs.append(int(cand))
    sel+= [(j,int(h)) for h in hs]
json.dump(sel,open('results/p71/heads48.json','w')); print(len(sel),sel[:6])
for j in range(24):
    open(f'results/p71/tags_L{j}.txt','w').write(''.join(f'S_{jj}_{h}_{w}\n' for jj,h in sel if jj==j for w in (2,3,4,8)))
