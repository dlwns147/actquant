"""plansc3.py (step 298): the 76 slow heads (of slow162) that X's last plan (N4 .50, prompt 300, new token 4,436) holds at 2 bit. Plans held still on the texts of step 296 (run294c.sh, tag c3).
 A  worth at EQUAL BYTES: X's own queue with only the slow heads' 3 -> 2 step made x5, x10, x1000 dearer, read at the same token (never more bytes than X's plan)
 B  units added up?  the 76 alone at 2 bit (all else 8 bit, KV 4), in 4 and in 8 disjoint parts, at 3 bit; the uncut floor (8 bit, KV 4) taken off every row
 C  control for B: 76 fast 2-bit heads with the largest price, whole and in 4 parts -> ../plansc3.npz"""
import sys;sys.argv=[sys.argv[0],'d'];import loop294 as L,numpy as np
st,kv=L.xtab();q0,_=L.queue(st,kv);s,k=L.at(q0,4436);slow=np.zeros(768,bool);slow[np.load('/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/sets220.npz')['slow162'].astype(int)]=1;P=[];S8,K4=np.full(768,8),np.full(64,4);by=lambda a,b:L.B[[L.IW[int(w)] for w in a]].sum()+4096*37*(b-2).sum()
add=lambda n,a,b:P.append((n,a.copy(),b.copy()));S2=np.where(slow&(s==2))[0];assert len(S2)==76;pr=st[:,0]*1e3
def low(ix,w=2): a=S8.copy();a[ix]=w;return a
add('last',s,k);a=s.copy();a[S2]=3;add('slow76 -> 3 (more bytes)',a,k)
for f in(5,10,1000): t=st.copy();t[slow,0]=t[slow,1]+f*(st[slow,0]-st[slow,1]);q,e=L.queue(t,kv);u,v=L.at(q,4436);assert L.PR+4436<=e;add(f'equal x{f}',u,v);print(f,'bytes against last',by(u,v)-by(s,k),'slow at 2 bit',int((slow&(u==2)).sum()),'KV same',(v==k).all())
add('floor',S8,K4);add('slow76 at 2',low(S2),K4);add('slow76 at 3',low(S2,3),K4);F=np.where(~slow&(s==2))[0];F=F[np.argsort(-pr[F])[:76]];add('fast76 at 2',low(F),K4);add('fast76 at 3',low(F,3),K4)
for n,I,m in(('slow',S2,4),('slow',S2,8),('fast',F,4)):
    o=I[np.argsort(-pr[I])]
    for i in range(m): add(f'{n} part {i} of {m}',low(o[i::m]),K4)
f=lambda i,w:1e3*st[i,L.IW[w]].sum();print('X price slow76 2 / 3 bit',f(S2,2).round(2),f(S2,3).round(2),'fast76',f(F,2).round(2),f(F,3).round(2),'plans',len(P));np.savez('../plansc3.npz',names=[p[0] for p in P],s=np.array([p[1] for p in P]),k=np.array([p[2] for p in P]))
