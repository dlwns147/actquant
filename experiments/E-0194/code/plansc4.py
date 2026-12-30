"""plansc4.py (step 299): X's own widths at four tokens (N4 .50, prompt 300) under three write rules at the same bytes: every write (deployed), FILL (9 writes, one rounding), MIX = FILL but the slow heads (slow162) at 2 bit keep every write -> ../plansc4.npz"""
import sys;sys.argv=[sys.argv[0],'d'];import loop294 as L,numpy as np
q,_=L.queue(*L.xtab());slow=np.zeros(768,bool);slow[np.load('/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/sets220.npz')['slow162'].astype(int)]=1;P=[];K4=np.full(64,4);S8=np.full(768,8);O=np.zeros(768,bool);A=~O
def three(n,s,k): P.extend([(n+' each',s,k,O),(n+' fill',s,k,A),(n+' mix',s,k,~(slow&(s==2)))])
for t in(2772,3284,3796,4436): three(str(t),*L.at(q,t))
three('4436 state only',L.at(q,4436)[0],K4);P+=[('floor each',S8,K4,O),('floor fill',S8,K4,A)]
for w in(6,4,3,2): P+=[(f'all {w} each',np.full(768,w),K4,O),(f'all {w} fill',np.full(768,w),K4,A)]
np.savez('../plansc4.npz',names=[p[0] for p in P],s=np.array([p[1] for p in P]),k=np.array([p[2] for p in P]),q=np.array([p[3] for p in P]));print(len(P),'plans')
