"""mk333r.py = mk333q.py with 3 bit MEASURED too (hy333c.py, p170): no width between 4 and 2 bit rests on the stored-path price any more. A tie retires THIS form only (single cuts, from exact, state only); owed 25 (3 > 2 from the lowered prefix, KV held) and the KV half of owed 28 stay open.
mk333q.py [show] (host): step 333, the queue half; rules in mk333.py (frozen 12-31 11:3x). Prices from m333_h1r7_0..7 (*.one.npz), specs rq333_h1r7_a50_0..7 (arms exact, M2, MJ), plan ../plan333_h1r7_a50.json"""
import json,sys,numpy as np,sol322c as S
D=S.D;g=S.geo('tiiuae/Falcon-H1R-7B');NM=[f'pr328_h1r7_{i}' for i in range(8)];_,k,c=(x.mean(0) for x in S.rates(NM));sp={}
for n in NM:
    z=np.load(D+f'E-0194/b/{n}.jsonl.price.npz')
    for q in z.files:
        if q[:3]=='sp_': x=z[q][:,:,0].astype(float);sp.setdefault(str(z['rids'][int(q.split('_')[1])]),[]).append(.5*x.sum(-1)**2/(x.shape[-1]*9-9))
ps={t:np.mean(v,0) for t,v in sp.items()};sp=np.mean(list(ps.values()),0);M={}
for i in range(8):
    z=np.load(D+f'E-0194/b/m333_h1r7_{i}.jsonl.one.npz');t=str(z['rids'][0]);z3=np.load(D+f'E-0194/b/m333_h1r7_{i}.jsonl.one3.npz');assert str(z3['rids'][0])==t;y=np.concatenate([z['kl_0']/z['T_0'],z3['kl_0']/z3['T_0']],-1);assert np.isfinite(y).all() and y.shape==(44,24,3);M[t]=np.maximum(y,0)
IA=list(M);m=np.mean([M[t] for t in IA],0);sA=np.mean([ps[t] for t in IA],0);rk=lambda a:np.argsort(np.argsort(a.ravel()));co=lambda a,b:np.corrcoef(rk(a),rk(b))[0,1]
for j,(b,w) in enumerate(((4,2),(2,4),(3,3))):
    r=(m[...,j]+1e-12)/(sA[...,w]+1e-12);big=m[...,j]>np.median(m[...,j]);print(f'{b} bit: sum of single cuts, KL a token {m[...,j].sum():.5f}, stored-path price (same texts) {sA[...,w].sum():.5f}, GGA rank {co(m[...,j],c[...,w]):.3f}, SP rank {co(m[...,j],sA[...,w]):.3f} | upper half of heads within [.5, 2]: {np.mean((r[big]>=.5)&(r[big]<=2)):.2f}, median ratio {np.median(r[big]):.2f}, share of measured in top 20 heads {np.sort(m[...,j].ravel())[-20:].sum()/m[...,j].sum():.2f} (price {np.sort(sA[...,w].ravel())[-20:].sum()/sA[...,w].sum():.2f})')
    for a,T in(('counters',[t for t in IA if t[:3]=='cnt']),('others',[t for t in IA if t[:3]!='cnt'])): x,y=np.mean([M[t][...,j] for t in T],0),np.mean([ps[t][...,w] for t in T],0);print('   ',a,f'measured {x.sum():.5f} price {y.sum():.5f} rank {co(x,y):.3f}')
h=[np.mean([M[t] for t in IA[a::2]],0) for a in(0,1)];print('measured, halves of the texts agree in rank at 4 / 2 / 3 bit: %.3f / %.3f / %.3f'%tuple(co(h[0][...,j],h[1][...,j]) for j in(0,1,2)))
e=1e-12;r4=(m[...,0]+e)/(sp[...,2]+e);q=np.stack([sp[...,0]*r4,sp[...,1]*r4,m[...,0],m[...,2],m[...,1]],-1);OM=S.queue(g,q,k);OS=S.queue(g,sp,k);QM=S.queue(g,q,0*k);out={}
for i in range(8):
    J=json.load(open(D+f'E-0191/specs/rq328_h1r7_a50_{i}.json'));x=J['rows'][0];P=len(x['prompt_ids']);T=J['T'];cap=.5*S.full(g,P+T);p0=S.plan(g,OS,P,T,cap);A={a['name']:a for a in J['arms']};assert p0['ev']==A['SP']['ev'] and p0['state']==A['SP']['state'],'SP plan not rebuilt'
    p=dict(M2=S.follow(g,QM,p0),MJ=S.plan(g,OM,P,T,cap));assert all(S.check(g,y,P,T,cap)<=0 for y in p.values());out[x['rid']]=dict(reach={a:y['reach'] for a,y in p.items()},end={a:y['end'] for a,y in p.items()});print(x['rid'],out[x['rid']]['reach'],'SP',p0['reach'],p0['end'],'MJ',p['MJ']['end'],'M2',p['M2']['end']['s'])
    if 'show' not in sys.argv: json.dump(dict(J,arms=[dict(name='exact')]+[dict(name=a,**{v:p[a][v] for v in('state','kv','ev')}) for a in p]),open(D+f'E-0191/specs/rq333_h1r7_a50_{i}.json','x'))
if 'show' not in sys.argv: json.dump(out,open('../plan333_h1r7_a50.json','x'))
