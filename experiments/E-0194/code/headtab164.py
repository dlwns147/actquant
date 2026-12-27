"""headtab164.py: share of the 4 KV heads in a layer's price (p164h, all parts on file, mean of texts and switch times), its repeat across text halves, and what layer-wise cuts cost against head-wise ones"""
import glob,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/out/f/';R=[];I=[]
for f in sorted(glob.glob(D+'p164h_s0_*-*.npz')):
    if f.count('_')!=f[:f.rfind('p164h')].count('_')+3-0 and 0: continue
    z=np.load(f);I.append(z['kv_I'].sum(-1));R+=z['rids'].tolist()
I=np.concatenate(I);assert len(set(R))==len(R);ok=np.isfinite(I).any((1,2,3,4,5));I=I[ok];T=np.nanmean(I,1);L=[3,7,11,15,19,23,27,31];print(len(T),'texts')
rng=np.random.default_rng(0)
for c,n in((0,'3>2'),(1,'4>3')):
    for r in(0,1):
        m=T[:,:,r,:,c];M=m.mean(0);print('KV'[r],n,'share % of heads | layer total | dearest / cheapest | dearest head same as the mean in x of',len(T),'texts')
        for l in range(8): print(f'  {L[l]:2d}',' '.join(f'{100*v/M[l].sum():4.0f}' for v in M[l]),f'| {M[l].sum():.2f} | {M[l].max()/M[l].min():.1f} | {(m[:,l].argmax(1)==M[l].argmax()).sum()}')
        q=[]
        for _ in range(200):
            p=rng.permutation(len(T));a,b=(np.log(m[p[k::2]].mean(0)) for k in(0,1));a=a-a.mean(1,keepdims=True);b=b-b.mean(1,keepdims=True);q.append(np.corrcoef(a.ravel(),b.ravel())[0,1])
        g=np.log(M);print('   halves of the texts agree (r of log share inside layers)',round(np.median(q),2),'| share of log variance inside layers',round(1-g.mean(1).var()/g.var(),2))
