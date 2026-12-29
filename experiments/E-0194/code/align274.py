"""align274.py (host): p133's table by my own code: each matched recall access of X and Z (step 268, 269b, cap .50) placed at X's generated token where that line starts, against the KV units X still holds above 2 bit"""
import sys;sys.argv=['x'];from grade273 import *
import sched273 as Q
Mx=json.load(open(M.SP+'q179t69XH.json'))['rows'][0]['meta']['M'];Eh,end=Q.S.solve('Q',Mx,Q.p,12288,Q.st,Q.kv,Q.P.m,0);u=np.full(64,4);ev={};[ev.setdefault(n,[]).append((i,w)) for n,k,i,w in Eh if k=='k'];up=[]
for t in range(Q.p,end+1):
    for i,w in ev.get(t,[]): u[i]=w
    up.append((u>2).sum())
pos=np.full((M.NI,n),-1)
for l in open(G.D+'E-0194/b/q179t69XH.jsonl'):
    r=json.loads(l);i=int(r['group'].split('_')[1]);txt=T.decode(r['gen']);off=0;c=np.cumsum([len(T.decode([t])) for t in r['gen']])
    for ln in txt.split('\n'):
        q=G.LN.match(ln)
        if q and 1<=int(q[1])<=n and pos[i,int(q[1])-1]<0: pos[i,int(q[1])-1]=np.searchsorted(c,off,side='right')
        off+=len(ln)+1
w=np.zeros((M.NI,n),bool);w[:,260:375]=1;m=cl['XH']&cl['Z']&(lag>0)&w&(pos>=0);U=np.where(pos>=0,np.array(up)[np.clip(pos,0,len(up)-1)],-1);print('matched',m.sum())
for a,b in((8,64),(1,7),(0,0)):
    g=m&(U>=a)&(U<=b);x,z=[(g&(Y[k][:,:,0]>0)) for k in('XH','Z')];f=lag>32;print(f'units above 2 bit {a}-{b}: X {x.sum()} Z {z.sum()} of {g.sum()}, excess {100*(int(x.sum())-int(z.sum()))/g.sum():.2f} | over 32 lines {(x&f).sum()} : {(z&f).sum()} of {(g&f).sum()}')
last=[(t-Q.p,'KV'[i//32],i%32//4,i%4) for t in sorted(ev) for i,w in ev[t] if w==2][-12:];print('last units to 2 bit (token, role, layer, head):',last)
