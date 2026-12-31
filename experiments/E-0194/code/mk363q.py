"""mk363q.py [show] (host): step 363 (c), H1R 8,192, .50, the 8 unseen texts of rq328_h1r7_a50; REAL gradual queues on the prices of pr363_h1r7_0..7 (16 other texts, 8 draws), hy363.py. Written 12-31 18:5x before (a) and (b) were read.
Every arm: same bytes, fold once in 9, FP8 waiting writes, one KV code. ONLY the last rounding of the state's matrix code differs: n nearest | s stochastic at every width | b, for each head and width the one with the lower stored-path price
 SP n | SS s | SB b: the queue on that code's own prices | SW: rounding chosen once a width for ALL heads (lower summed price), code w (p177: is the choice a head worth anything)
 GB: SB's state bytes and KV cuts, heads in GGA's order | GC: SB's own width counts at every moment, handed out by GGA's cost (step 334's rule), SC the same counts handed out by our price; all code b, GGA's cost taken under code b
 P4 P5 P6 (n), P4s P5s P6s (s), P4b P5b P6b (b): PM-KVQ 4 > 3 > 2 on GGA+PW mean 4 / 5 / 6 bit, its head costs taken AGAIN under the code it runs (pr363g, p177)
CHANGED 12-31 19:2x on p177, before (a), (b) were read and before any queue ran: rivals' costs and arms, SW, GC, SC added; halves are halves of the TEXTS, since the draws of a text share one stochastic path.
12-31 19:5x, before the specs were written: SW comes out stochastic at every width, i.e. it IS arm SS; not run twice, SB / SS stands for both.
FROZEN. KL summed to the shortest reach of the two compared, 8 texts, bootstrap over texts.
 1 the code: better of SS / SP and SB / SP <= .90 with the 97.5 % interval below 1 = the repair pays in the real queue and belongs in EVERY arm. SB / SW and SB / SS upper ends < 1 = the choice a head earns something (owed then: chosen by decay, k103); else the simplest code as good.
 2 allocation at EQUAL code: with c the code kept by 1, ours / best of its three PM-KVQ arms <= .90 below 1. Head choice alone: SC / GC; mix and all: SB / GB. A miss of .90 is told as a size and NOT as 'the earlier gain was avoiding heads that rounding hurts' (p177).
KL on given texts only: no gain is claimed before free generation (2611.12127: KL order and closed loop differ).
Forecast (lead): SB / SP .2 to .5, SB / SS .7 to .95, SB / GB .85 to 1"""
import json,sys,numpy as np,sol322c as S
D=S.D;g=S.geo('tiiuae/Falcon-H1R-7B');NM=[f'pr363_h1r7_{i}' for i in range(8)];_,k,c=(x.mean(0) for x in S.rates(NM));X=[]
for n in NM:
    z=np.load(D+f'E-0194/b/{n}.jsonl.price.npz')
    for q in z.files:
        if q[:3]=='sp_': x=z[q].astype(float);X.append(.5*x.sum(-1)**2/(x.shape[-1]*9-9))
X=np.array(X);sp=X.mean(0);n_,s_=sp[:,:,0],sp[:,:,1];B=s_<n_;b_=np.minimum(n_,s_);old=[]
for i in range(8):
    z=np.load(D+f'E-0194/b/pr328_h1r7_{i}.jsonl.price.npz');old+=[.5*z[q].astype(float).sum(-1)[:,:,0]**2/(z[q].shape[-1]*9-9) for q in z.files if q[:3]=='sp_']
print('draws',len(X),'nearest prices against pr328, whole state',(n_.sum((0,1))/np.mean(old,0).sum((0,1))).round(3));print('whole state a token at 8 6 4 3 2 bit: nearest',n_.sum((0,1)).round(4),'stochastic',s_.sum((0,1)).round(4),'the lower a head',b_.sum((0,1)).round(4),'| heads that take stochastic',B.sum((0,1)),'of',B[:,:,0].size)
X=X.reshape(16,8,*X.shape[1:]);h1,h2=X[::2].mean((0,1)),X[1::2].mean((0,1));print('choice of rounding agrees between two halves of the texts',((h1[:,:,1]<h1[:,:,0])==(h2[:,:,1]<h2[:,:,0])).mean((0,1)).round(3))
_,_,cs=(x.mean(0) for x in S.rates([f'pr363g_h1r7_{i}' for i in range(8)]));print('GGA cost stochastic / nearest a width, median head',np.median(cs/np.maximum(c,1e-30),(0,1)).round(2));cb=np.where(B,cs,c);w_=s_.sum((0,1))<n_.sum((0,1));print('SW: stochastic at',[w for w,o in zip(S.SW,w_) if o]);pw=np.where(w_,s_,n_)
Q=dict(SP=S.queue(g,n_,k),SS=S.queue(g,s_,k),SB=S.queue(g,b_,k),SW=S.queue(g,pw,k));C={'':c,'s':cs,'b':cb};mp=lambda M:[[l,h,[int(w) for w,o in zip(S.SW,M[l,h]) if o]] for l in range(g['L']) for h in range(g['H']) if M[l,h].any()]
bas={'n':{},'s':{'basis':1},'b':{'basis':mp(B)},'w':{'basis':mp(np.broadcast_to(w_,B.shape))}};code=lambda a:dict(SP='n',SS='s',SW='w').get(a,'n' if a[0]=='P' and len(a)==2 else a[2] if a[0]=='P' else 'b');IX={w:i for i,w in enumerate(S.SW)}
def swap(p,cost):   # mk334.py
    q={(l,h):w for l,h,w in p['state']};L,H=g['L'],g['H'];cur=np.full((L,H),8);ev=[e for e in p['ev'] if e[1]=='k'];s0=None
    def cut(a,b):
        y=np.where(cur==a,cost[...,IX[b]]-cost[...,IX[a]],np.inf);u=np.unravel_index(int(y.argmin()),y.shape);assert np.isfinite(y[u]);cur[u]=b;return int(u[0]),int(u[1])
    for w in q.values():
        if w!=8: cut(8,w)
    s0=cur.copy()
    for t in sorted({e[0] for e in p['ev'] if e[1]=='s'}):
        o=dict(q)
        for e in p['ev']:
            if e[1]=='s' and e[0]==t: q[(e[2],e[3])]=e[4]
        for a,b in sorted(((o[u],q[u]) for u in q if q[u]!=o[u]),reverse=True): l,h=cut(a,b);ev.append([t,'s',l,h,b])
        assert sorted(q.values())==sorted(cur.ravel().tolist())
    return dict(p,state=[[l,h,int(s0[l,h])] for l in range(L) for h in range(H)],ev=sorted(ev,key=lambda e:e[0]))
out={};PA=dict(a=['SP','SS','SB','GB','GC','SC'],b=[f'P{b}{x}' for x in C for b in(4,5,6)])
for i in range(8):
    J=json.load(open(D+f'E-0191/specs/rq328_h1r7_a50_{i}.json'));r=J['rows'][0];t=r['rid'];P=len(r['prompt_ids']);T=J['T'];cap=.5*S.full(g,P+T);p={a:S.plan(g,q,P,T,cap) for a,q in Q.items()};p['GB']=S.follow(g,S.queue(g,cb,0*k),p['SB']);p['GC']=swap(p['SB'],cb);p['SC']=swap(p['SB'],b_)
    for x,y in C.items():
        for b in(4,5,6): p[f'P{b}{x}']=S.plan(g,Q['SP'],P,T,cap,S.gga(g,y,b),True)
    assert T==8192 and all(S.check(g,q,P,T,cap)<=0 for q in p.values()),t;out[t]=dict(reach={a:q['reach'] for a,q in p.items()},end={a:q['end'] for a,q in p.items()});print(i,t,P,out[t]['reach'],'SB end',p['SB']['end'])
    if len(sys.argv)<2:
        for z,A in PA.items(): json.dump(dict(model=J['model'],T=T,arms=[dict(name='exact')]+[dict(name=a,**{v:p[a][v] for v in('state','kv','ev')},**bas[code(a)]) for a in A],rows=J['rows']),open(D+f'E-0191/specs/rq363q_h1r7_{z}{i}.json','x'))
if len(sys.argv)<2: json.dump(out,open('../plan363q_h1r7_a50.json','x'))
