import numpy as np, json
P={'H7':'results/p69/dp/bits_H7.npy','HG7':'results/p69/dp/bits_HG7.npy','DB7':'results/p52/bits_DB7.npy','H9':'results/p69/dp/bits_H9p09.npy','HG9':'results/p69/dp/bits_HG9p09.npy','DB9':'results/p52/bits_DB9p09.npy'}
B={k:np.load(v).reshape(24,32) for k,v in P.items()}
Z=np.load('results/p69/costs69.npz'); c=Z['mean'].reshape(24,32,5); se=Z['se'].reshape(24,32,5)
out={}
for k,b in B.items():
    out[k]=dict(hist={int(w):int((b==w).sum()) for w in (2,3,4,6,8)}, mean_bits=float(b.mean()), layer_mean=[round(float(x),2) for x in b.mean(1)],
      layers_all2=[int(j) for j in range(24) if (b[j]==2).all()], layers_mean_lt2p5=[int(j) for j in range(24) if b[j].mean()<2.5])
    print(k,out[k]['hist'],'mean',round(out[k]['mean_bits'],2)); print('  layer mean',out[k]['layer_mean'])
# per-layer width-2 cost sums
print('layer sum cost@2 (e-6):',[round(float(x),1) for x in c[:,:,0].sum(1)*1e6])
print('layer sum cost@4 (e-6):',[round(float(x),2) for x in c[:,:,2].sum(1)*1e6])
# rank of cost@2 (1=highest)
rk=(-c[:,:,0]).reshape(-1).argsort().argsort().reshape(24,32)+1
for other in ('DB7','HG7'):
    m=(B['H7']==2)&(B[other]>=4); print('H7=2 & %s>=4: n=%d'%(other,m.sum()))
    js=np.where(m)
    print('  per layer',np.bincount(js[0],minlength=24).tolist())
    print('  cost@2 rank (of 768): median %d, min %d, max %d, top100:%d'%(np.median(rk[m]),rk[m].min(),rk[m].max(),(rk[m]<=100).sum()))
    print('  cost@2 sum of these heads e-6: %.1f of total %.1f'%(c[:,:,0][m].sum()*1e6,c[:,:,0].sum()*1e6))
    out['H7_2_%s_ge4'%other]=dict(n=int(m.sum()),per_layer=np.bincount(js[0],minlength=24).tolist(),rank_med=float(np.median(rk[m])),rank_max=int(rk[m].max()),rank_min=int(rk[m].min()))
# the reverse
m=(B['H7']>=4)&(B['DB7']==2); print('H7>=4 & DB7=2:',m.sum(),'cost@2 rank median',np.median(rk[m]) if m.sum() else None)
# plan cost under p69 unit sums at 2: DP minimizes sum; report each plan's sum
idx=lambda b:np.searchsorted([2,3,4,6,8],b)
for k,b in B.items(): print(k,'unit-sum cost e-6: %.1f'%(np.take_along_axis(c,idx(b)[...,None],2).sum()*1e6))
# overlap/agreement
for k in B: print(k,'agree w/ H7 (frac)',round(float((B[k]==B['H7']).mean()),3))
# cost concentration: top heads share
for w,i in ((2,0),(4,2)):
    v=np.sort(c[:,:,i].ravel())[::-1]; print('w',w,'top10 share',v[:10].sum()/v.sum(),'top50',v[:50].sum()/v.sum())
json.dump(out,open('results/p71/ha.json','w'),indent=1)
