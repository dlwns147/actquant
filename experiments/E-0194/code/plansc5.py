"""plansc5.py (step 299, 8K and 16K; user 12-30 14:0x "왜 4k로만 판단하고 잇는 거고"): X's own widths at N8 .50 and N16 .50 under the same three write rules as plansc4.py -> ../plansc5.npz"""
import sys;sys.argv=[sys.argv[0],'d'];import loop294 as L,numpy as np
S=L.S;slow=np.zeros(768,bool);slow[np.load('/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/sets220.npz')['slow162'].astype(int)]=1;P=[];K4=np.full(64,4);O=np.zeros(768,bool);A=~O
def three(n,s,k): P.extend([(n+' each',s,k,O),(n+' fill',s,k,A),(n+' mix',s,k,~(slow&(s==2)))])
for c in('N8','N16'):
    L.TL=S.LIM[c];L.CAP=S.cap(.5,c,L.PR);r=L.queue(*L.xtab());q=r[0];T=sorted(q);end=[t for t in T if (q[t][0]!=4).any() or (np.asarray(q[t][1])!=2).any()]
    last=(end[-1]-L.PR);first=next(t for t in T if (np.array(L.W)[q[t][0]]<8).sum()>384)-L.PR;print(c,L.CAP/1e6,'keys',len(T),'half of the heads below 8 bit at',first,'last plan not all lowest',last,T[-1])
    for t in((first+last)//2,last):
        s,k=L.at(q,t);print(c,t,{int(w):int((s==w).sum()) for w in(8,6,4,3,2)},{w:int((np.asarray(k)==w).sum()) for w in(4,3,2)});three(f'{c} {t}',s,k)
    three(f'{c} last state only',L.at(q,last)[0],K4)
np.savez('../plansc5.npz',names=[p[0] for p in P],s=np.array([p[1] for p in P]),k=np.array([p[2] for p in P]),q=np.array([p[3] for p in P]));print(len(P),'plans')
