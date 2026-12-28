"""fork244.py (host, no GPU): entropy drop at tokens where the uncut model was unsure, by arm, against closing of free texts; rule in log.md before this was run"""
import json,glob,numpy as np
from scipy.stats import spearmanr
B='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/';A='RAWGQPVDFC';S={};T={};D={}
for a in A:
    for l in open(B+f'q179c50V_g{a}1.jsonl'):
        x=json.loads(l);i=x['rid'].split('_')[0];S[a,i]=np.array(x['st'],float)[2048:6143];T[i]=x['meta']['task']
for f in glob.glob(B+'results/side_cal_*.json')+[B+'results/side_219.json']:
    for k,v in json.load(open(f)).items():
        if k[0]=='h' and 'closed' in v: D[k]=v
rg=np.random.default_rng(244)
for t in('math','zebra'):
    I=sorted(i for i in T if T[i]==t);ix=rg.integers(0,len(I),(4000,len(I)));X=[];Y=[];print('##',t,len(I))
    for a in A:
        d=[];s=[]
        for i in I:
            p=np.exp(S['R',i][:,0]);h=S['R',i][:,3]-S[a,i][:,3];d.append(h[p<.5].mean());s.append(-h[(p>=.9)&(p<.99)].mean())
        d=np.array(d);c=100*np.mean([D[f'h{a}{z}|{i}']['closed'] for i in I for z in '12']);X.append(d.mean());Y.append(c);lo,hi=np.quantile(d[ix].mean(1),[.025,.975]);print(a,'drop at unsure %+.4f [%+.4f, %+.4f]'%(d.mean(),lo,hi),'| rise at .9 to .99 %+.4f'%np.mean(s),'| closed %.1f'%c)
    print('Spearman with closed %.3f; without R %.3f'%(spearmanr(X,Y)[0],spearmanr(X[1:],Y[1:])[0]))
