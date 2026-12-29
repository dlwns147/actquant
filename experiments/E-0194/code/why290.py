"""why290.py (host): first-order price (m nats a token) of arm L's and P's places on the counters at .50, X's end and 5 steps after; the part that comes from the forced last width cuts and the part from rows"""
import json,numpy as np,sys,io,contextlib
sys.argv=['x','a']
import mk289 as K
Q=K.Q;ix={(int(a),int(c)):j for j,(a,c) in enumerate(zip(Q.WB,Q.RR))};W5=[2,3,4,6,8];r7=K.T.r7
rd=lambda n:json.load(open(K.SP+n+'.json'))['rows'][0]
x,l,p=rd('q179t69XH'),rd('q179t50WMH'),rd('q179t50WPH');n0=len(x['prompt_ids'])
def places(tab,upto):
    b=np.full(768,8);r=np.full(768,128);u=np.full(64,4)
    for n,e in tab:
        if n<=upto:
            for w,q,h in e.get('w',[]): b[h]=w;r[h]=q
            for kv,L,h,w in e.get('l',[]): u[(0 if kv=='K' else 32)+4*L+h]=w
    return b,r,u
pr=lambda b,r:(1e3*sum(Q.st[i,W5.index(int(b[i]))] for i in range(768)),1e3*sum(r7[Q.ROWS.index(int(r[i])),i] for i in range(768)))
X=K.conv(x['meta']['tab']);b,r,u=places(X,10**9);print('X at its end: heads by bits',{w:int((b==w).sum()) for w in W5},'KV',np.bincount(u,minlength=5)[2:],'price width %.1f rows %.1f'%pr(b,r));hi=np.flatnonzero(b>2);c=1e3*np.array([Q.st[i,0]-Q.st[i,W5.index(int(b[i]))] for i in hi]);o=np.argsort(-c)[:12];print('heads still above 2 bit:',len(hi),'price of sending them to 2 bit %.1f, dearest'%c.sum(),[(int(hi[j])//32,int(hi[j])%32,int(b[hi[j]]),round(float(c[j]),2)) for j in o])
for n,t in(('L',l['meta']['tab']),('P',p['meta']['tab'])):
    for s in sorted({s for s,_ in l['meta']['tab'] if s>X[-1][0]}|{X[-1][0]}): b,r,u=places(t,s);print(n,'token',s-n0,'bits',{w:int((b==w).sum()) for w in W5},'mean rows %.0f, heads at 48: %d'%(r.mean(),(r==48).sum()),'price width %.1f rows %.1f'%pr(b,r))
