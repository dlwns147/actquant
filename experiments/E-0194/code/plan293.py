"""plan293.py (host): the plan X's real queue has reached when half of the state's freeable bytes are freed, .50, N4 and N8; and the plan at three quarters. Prompt 300 tokens (tables depend on it by a block at most)"""
import sys,numpy as np
sys.argv=[sys.argv[0],'d']
import sched179 as S
from mk179 import c
x,src=S.load(S.O+'p179h_k1');st,kv=S.prices(x,np.arange(32));m=np.ones((768,5),bool);FULL=768*(c(8)-c(2))
def at(cl,r,p,f):
    E,e=S.solve('Q',S.cap(r,cl,p),p,S.LIM[cl],st,kv,m,0);s=np.full(768,8);k=np.full(64,4);b=0
    for j,(n,q,i,w) in enumerate(E):
        if q=='s': b+=c(int(s[i]))-c(int(w));s[i]=w
        else: k[i]=w
        if b>=f*FULL and (j+1==len(E) or E[j+1][0]>n): return n-p,s.copy(),k.copy()
if __name__=='__main__':
    q={}
    for cl in('N4','N8'):
        for f in(.5,.75): n,s,k=q[cl,f]=at(cl,.5,300,f);print(cl,f,'new token',n,'state',{w:int((s==w).sum()) for w in(8,6,4,3,2)},'KV',{w:int((k==w).sum()) for w in(4,3,2)})
    a,b=q['N4',.5],q['N8',.5];print('same width N4 / N8: state',(a[1]==b[1]).mean().round(3),'KV',(a[2]==b[2]).mean().round(3))
    np.savez('../plan293.npz',s=a[1],k=a[2],n=a[0])
