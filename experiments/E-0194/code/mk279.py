"""mk279.py (host): step 279, rank cuts ONLY (no head removed), chosen by the output error a cut leaves (step 277 B, texts 16 to 23): energy of the change of a head's output over energy of its output, not by a first-order price (step 278's first text: the first-order choice loses to a random one). Basis kq. Greedy: least error energy a freed byte, 128 > 96 > 64 > 32. -> p279_sets.npz (cfg as in p278)"""
import re,glob,numpy as np
t=open('read277b.py').read();ns={};exec(compile(t[:t.index('G=[np.random')],'read277b','exec'),ns);by,w=ns['by'],ns['w'];O=ns['S'].O
en=np.concatenate([np.load(f)['en'] for f in sorted(glob.glob(O+'p277_B_*.npz'))],1).transpose(1,2,0,3).reshape(16,9,768)
P=np.concatenate([np.zeros((1,768)),en[:8,:3].mean(0)]);Q=np.concatenate([np.zeros((1,768)),en[8:,:3].mean(0)]);B=np.stack([by]+[1344+(by-1344)*r/128 for r in(96,64,32)]);E=[]
for h in range(768):
    c=0
    while c<3: k=min(range(c+1,4),key=lambda k:(P[k,h]-P[c,h])/(B[c,h]-B[k,h]));E.append(((P[k,h]-P[c,h])/(B[c,h]-B[k,h]),B[c,h]-B[k,h],h,k));c=k
E.sort();o={}
for n,T in(('E3',310),('E4',450),('E6',600)):
    c=np.zeros(768,int);f=0
    for e in E:
        if f*128/589824>=T: break
        c[e[2]]=e[3];f+=e[1]
    o[n]=c
o['U96']=np.ones(768,int);g=np.random.default_rng(0);o['rnd']=o['E3'][g.permutation(768)]
for n,c in o.items(): f=(B[0]-B[c,np.arange(768)]).sum();print(n,'frees %.0f tokens; heads at 96 64 32:'%(f*128/589824),[(c==k).sum() for k in(1,2,3)],'relative output error, held-out texts: mean %.4f, largest %.3f'%(Q[c,np.arange(768)].mean(),Q[c,np.arange(768)].max()))
np.savez(O+'p279_sets.npz',names=list(o),cfg=np.stack(list(o.values())),w=w)
