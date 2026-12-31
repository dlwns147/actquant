"""mk334.py [show] (host) = mk331.py, control asked by p170 (1). C and S of step 331 were built by swap(): the source plan's width changes handed out greedily, in layer order at token 0, while SP and G2 come from the queue (convex hull, damage a byte). So SP / C and S / G2 mix the PRICE with the ASSIGNMENT RULE. New arms, same rule on both sides:
CS = SP's counts, SP's price, by swap() | SG = GGA's counts, GGA's cost, by swap()
FROZEN 12-31 11:5x before any output. Head choice at one assignment rule: CS / C and S / SG; width mix: CS / S and C / SG; rule alone: SP / CS, G2 / SG. KL summed to the shorter reach, bootstrap over the 8 texts.
CS / C <= .90 with the interval below 1 = the head choice by our price is credited, replaces the verdict of step 331; interval holding 1 = step 331's head-choice verdict is withdrawn and the search rule is looked at first (SP / CS)"""
import json,sys,numpy as np,sol322c as S
D=S.D;K='h1r7';g=S.geo('tiiuae/Falcon-H1R-7B');NM=[f'pr328_{K}_{i}' for i in range(8)];c=S.rates(NM)[2].mean(0);sp=[]
for n in NM:
    z=np.load(D+f'E-0194/b/{n}.jsonl.price.npz')
    for q in z.files:
        if q[:3]=='sp_': x=z[q][:,:,0].astype(float);sp.append(.5*x.sum(-1)**2/(x.shape[-1]*9-9))
sp=np.mean(sp,0);IX={w:i for i,w in enumerate(S.SW)}
def swap(p,cost):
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
def at(p,t):
    w={(l,h):w for l,h,w in p['state']}
    for e in p['ev']:
        if e[1]=='s' and e[0]<=t: w[(e[2],e[3])]=e[4]
    return np.array([w[u] for u in sorted(w)])
for i in range(8):
    J=json.load(open(D+f'E-0191/specs/rq328_h1r7_a50_{i}.json'));A={a['name']:a for a in J['arms']};x=J['rows'][0];P=len(x['prompt_ids']);T=J['T'];cap=.5*S.full(g,P+T);pl=json.load(open('../plan328_h1r7_a50.json'))[x['rid']]['reach'];N={}
    for n,src,cost in(('CS','SP',sp),('SG','G2',c)): p=swap(dict(A[src],reach=pl[src]),cost);assert S.check(g,p,P,T,cap)<=0;N[n]=p
    m={}
    for t in(2500,4000,5500,7500): w={'SP':at(A['SP'],t),'G2':at(A['G2'],t),**{k:at(N[k],t) for k in N}};m[t]=dict(two={k:int((v==2).sum()) for k,v in w.items()},unlike_SP_CS=round(100*float((w['SP']!=w['CS']).mean())),unlike_G2_SG=round(100*float((w['G2']!=w['SG']).mean())))
    print(x['rid'],m,flush=True)
    if 'show' not in sys.argv: json.dump(dict(J,arms=[dict(name='exact')]+[dict(name=k,**{v:N[k][v] for v in('state','kv','ev')}) for k in N]),open(D+f'E-0191/specs/rq334_h1r7_a50_{i}.json','x'))
