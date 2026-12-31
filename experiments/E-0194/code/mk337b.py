"""mk337b.py [write] (host): step 337, second part (partner p172, 2; owed 28): does the MEASURED one-cut KL of the KV units change WHICH KV cut the queue buys next? Falcon-H1R-7B, 8K .50, the 8 unseen texts of step 328.
Measured KV price = price x (measured / price of the same texts) a unit and width. Beside read337.py's absolute rank: rank of the INCREMENTS a freed byte, 4 > 3 and 3 > 2, and halves of the measurement on the same.
Arms: MK = SP's state price + measured KV price; MA = measured state (as MJ, step 333) + measured KV price; one queue each, same cap and hand-out rule as SP.
FROZEN 12-31 13:57 before any KV measurement was read: real queues, summed KL up to the common reach, bootstrap over 8 texts: better of MK, MA against SP <= .90 with the interval below 1 = the KV price is repaired (by unit, not by a factor); >= .95 = single KV cuts from exact buy nothing (codec damage of the lowest width and cuts from a lowered prefix, owed 25, stay live); else open"""
import json,sys,numpy as np,sol322c as S
D=S.D;g=S.geo('tiiuae/Falcon-H1R-7B');NM=[f'pr328_h1r7_{i}' for i in range(8)];_,k,_c=(x.mean(0) for x in S.rates(NM));sp={};pr={}
for n in NM:
    z=np.load(D+f'E-0194/b/{n}.jsonl.price.npz')
    for i,t in enumerate(z['rids']): pr[str(t)]=(z,i)
    for q in z.files:
        if q[:3]=='sp_': x=z[q][:,:,0].astype(float);sp.setdefault(str(z['rids'][int(q.split('_')[1])]),[]).append(.5*x.sum(-1)**2/(x.shape[-1]*9-9))
sp=np.mean([np.mean(v,0) for v in sp.values()],0);M,A,m=[],[],[]
for i in range(8):
    b=D+f'E-0194/b/m333_h1r7_{i}.jsonl.';q=np.load(b+'kv1.npz');z1=np.load(b+'one.npz');z3=np.load(b+'one3.npz');t=str(q['rids'][0]);z,j=pr[t];tk=float(q['T_0']);assert str(z1['rids'][0])==t==str(z3['rids'][0]);M.append(q['kl_0']/tk);A.append(np.mean([.5*(z[f'kv_{j}_{d}'].astype(float).sum(4)**2).sum(-1) for d in range(8)],0)/tk);m.append(np.maximum(np.concatenate([z1['kl_0']/z1['T_0'],z3['kl_0']/z3['T_0']],-1),0))
M=np.maximum(np.array(M),0);A=np.array(A);m=np.mean(m,0);e=1e-12;kk=k*(M.mean(0)+e)/(A.mean(0)+e);r4=(m[...,0]+e)/(sp[...,2]+e);qs=np.stack([sp[...,0]*r4,sp[...,1]*r4,m[...,0],m[...,2],m[...,1]],-1)
rk=lambda a:np.argsort(np.argsort(a.ravel()));co=lambda a,b:np.corrcoef(rk(a),rk(b))[0,1];by=np.array([[g['kb'][w][r] for w in(4,3,2)] for r in(0,1)],float)[None,:,None,:]
inc=lambda x,w:(x[...,w+1]-x[...,w])/(by[...,w]-by[...,w+1])
for w,n in enumerate(('4 > 3','3 > 2')): print(f'{n}: rank of increments a byte, price against measured {co(inc(A.mean(0),w),inc(M.mean(0),w)):.3f}, halves of the measurement {co(inc(M[::2].mean(0),w),inc(M[1::2].mean(0),w)):.3f}, negative measured {np.mean(inc(M.mean(0),w)<0):.2f}')
OS=S.queue(g,sp,k);P_={'MK':S.queue(g,sp,kk),'MA':S.queue(g,qs,kk)};out={};pos=lambda O:{(o[2],o[3]):i for i,o in enumerate([o for o in O if o[1]=='k'])}
a=pos(OS)
for n,O in P_.items(): b=pos(O);c=sorted(set(a)&set(b));print(n,'KV cuts',len(b),'(SP',len(a),') order against SP rank %.3f'%co(np.array([a[x] for x in c]),np.array([b[x] for x in c])),'| place of KV cuts in the whole queue, mean share %.3f against %.3f'%tuple(np.mean([i for i,o in enumerate(q) if o[1]=='k'])/len(q) for q in(O,OS)))
for i in range(8):
    J=json.load(open(D+f'E-0191/specs/rq328_h1r7_a50_{i}.json'));x=J['rows'][0];P=len(x['prompt_ids']);T=J['T'];cap=.5*S.full(g,P+T);p0=S.plan(g,OS,P,T,cap);R={y['name']:y for y in J['arms']};assert p0['ev']==R['SP']['ev'] and p0['state']==R['SP']['state'],'SP plan not rebuilt'
    p={n:S.plan(g,O,P,T,cap) for n,O in P_.items()};assert all(S.check(g,y,P,T,cap)<=0 for y in p.values());out[x['rid']]=dict(reach={n:y['reach'] for n,y in p.items()},end={n:y['end'] for n,y in p.items()});print(x['rid'],'reach SP',p0['reach'],out[x['rid']]['reach'],'end',p['MK']['end'])
    if 'write' in sys.argv: json.dump(dict(J,arms=[dict(name='exact')]+[dict(name=n,**{v:p[n][v] for v in('state','kv','ev')}) for n in p]),open(D+f'E-0191/specs/rq337_h1r7_a50_{i}.json','x'))
if 'write' in sys.argv: json.dump(out,open('../plan337_h1r7_a50.json','x'))
