"""mk331.py [show] (host): step 331 (p169, 1): is SP / G2 the choice of WHICH head, or only another mix of widths (fewer heads at 2 bit)? Falcon-H1R-7B, the 8 texts, cap .50, 8,192, of step 328 Q. A 2 x 2: number of heads at each width at every moment from SP's queue or from G2's x heads named by SP's price or by GGA's cost.
On file: SP (SP's counts, SP's heads), G2 (GGA's counts, GGA's heads). New: C = SP's counts, GGA's heads | S = GGA's counts, SP's heads. For every cut a > b of the source plan the head at width a with the least added cost a > b by the other price goes; so counts, bytes, KV cuts and moments are the source's exactly.
FROZEN 12-31 10:5x before any output: SP / C <= .90, interval below 1 = the head choice itself is worth it; interval holding 1 = SP's gain is its width mix, and the 2-bit price is looked at first. S / G2 the same question on GGA's mix; SP / S and C / G2 = the mix alone. KL summed to the shorter reach, bootstrap over texts"""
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
    for n,src,cost in(('C','SP',c),('S','G2',sp)): p=swap(dict(A[src],reach=pl[src]),cost);assert S.check(g,p,P,T,cap)<=0;N[n]=p
    m={}
    for t in(2500,4000,5500,7500): w={'SP':at(A['SP'],t),'G2':at(A['G2'],t),**{k:at(N[k],t) for k in N}};m[t]=dict(two={k:int((v==2).sum()) for k,v in w.items()},unlike_SP_C=round(100*float((w['SP']!=w['C']).mean())),unlike_G2_S=round(100*float((w['G2']!=w['S']).mean())))
    print(x['rid'],m,flush=True)
    if 'show' not in sys.argv: json.dump(dict(J,arms=[dict(name='exact')]+[dict(name=k,**{v:N[k][v] for v in('state','kv','ev')}) for k in N]),open(D+f'E-0191/specs/rq331_h1r7_a50_{i}.json','x'))
