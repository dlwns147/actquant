"""plansc2.py: where does the loss of X's LAST plan come from (N4 .50, prompt 300, X at new token 4,436)? Plans held still, 8 calibration texts (run294c.sh, tag c2): the last plan, one memory of it alone, and the last plan with ONE part put back up; bytes beside -> ../plansc2.npz"""
import sys;sys.argv=[sys.argv[0],'d'];import loop294 as L,numpy as np
q,e=L.queue(*L.xtab());s,k=L.at(q,4436);m,mk=L.at(q,3284);S8,K4=np.full(768,8),np.full(64,4);slow=np.zeros(768,bool);slow[np.load('/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/sets220.npz')['slow162'].astype(int)]=1;lay=np.arange(768)//32;V=np.arange(64)>=32;two=s==2;P=[]
st,kv=L.xtab();iw=np.array([L.IW[int(w)] for w in s]);pr=st[np.arange(768),iw];o=np.argsort(-pr*two)
def add(n,a,b): P.append((n,a.copy(),b.copy()))
up=lambda mask,w:np.where(mask,np.maximum(s,w),s)
add('last',s,k);add('state only',s,K4);add('KV only',S8,k);add('mid',m,mk);add('state last, KV mid',s,mk);add('state mid, KV last',m,k)
for w in(3,4,8): add(f'2 bit -> {w}',up(two,w),k)
for n,g in(('slow162',slow),('fast 2 bit',two&~slow),('layers 0-7',lay<8),('layers 8-15',(lay>=8)&(lay<16)),('layers 16-23',lay>=16)): add(n+' -> 8',up(g,8),k)
for c in(16,64,160): add(f'{c} dearest of the 2 bit -> 8',up(np.isin(np.arange(768),o[:c]),8),k)
add('K -> 4',s,np.where(V,k,4));add('V -> 4',s,np.where(V,4,k));add('KV -> 3',s,np.maximum(k,3))
by=lambda a,b:(L.B[[L.IW[int(w)] for w in a]].sum()+4096*37*(b-2).sum())/1e6;print('last plan',{w:int((s==w).sum()) for w in(8,6,4,3,2)},'KV',{w:int((k==w).sum()) for w in(4,3,2)});[print(f'{n:28s} {by(a,b)-by(s,k):+.2f} MB against the last') for n,a,b in P]
np.savez('../plansc2.npz',names=[p[0] for p in P],s=np.array([p[1] for p in P]),k=np.array([p[2] for p in P]))
