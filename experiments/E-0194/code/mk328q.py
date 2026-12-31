"""mk328q.py = mk323q.py on the prices taken again with the embedding factor (pr328_KEY_0..7, step 325 d); texts, arms and rules unchanged.
mk323q.py KEY T CAP TAG [show] (host): round i21 (2), step 323 Q: REAL gradual queues with the stored-path price on another hybrid (KEY h1r7 | tinyr), 8 unseen texts of >= T tokens, cap CAP; specs rq323_KEY_TAG_i (hy322n.py), plans ../plan323_KEY_TAG.json. Prices = pr322l_KEY_0..3 (sets A and B, 16 texts, 8 draws)
TEXTS no text of sets A, B; tasks in turn (counters, KOR logic, maths, puzzles), those of set C first, fixed seed
ARMS exact | SP stored-path price, one queue | SPf the same, folds squared apart (owed 27) | G2 GGA's head cost at SP's state bytes at every moment, SP's KV cuts (the head choice alone) | Gf the same at SPf's state bytes with SPf's KV cuts (p166) | J old price, one queue | FQ FisherQuant's form (error of the exact state, summed before squaring) | SR every head rotated, stored-path price of that codec | P4 P5 P6 PM-KVQ on a fixed GGA+PW state of mean 4, 5, 6 bit | PF on the GGA+PW state with the most bits that lasts to T (left out where none does)
FROZEN 12-31 07:4x before any stored-path price of these models was read: KL summed over tokens to the SHORTEST reach of the arms compared, 8 texts, bootstrap over texts. better of SP / G2 and SPf / Gf, each against GGA's order on its OWN schedule (p166), <= .90 with the interval below 1 = the score carries to this model; interval holding 1 = it does not, look why before answers. SPf / SP: interval below 1 = squares apart, above 1 = the sum is credited, else the simpler (SPf) by choice. SR / SP below 1 = this model's basis is the rotated one. SP / P4 told
Forecast (lead): h1r7 SP / G2 .8 to .9, SR / SP .8 to 1.1; tinyr SP / G2 .85 to 1"""
import json,sys,numpy as np,sol322c as S
D=S.D;K,T,CAP,TAG=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]),sys.argv[4];HF=dict(h1r7='tiiuae/Falcon-H1R-7B',tinyr='tiiuae/Falcon-H1-Tiny-R-0.6B',nemo4b='nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16')[K]
g=S.geo(HF);I=json.load(open(f'../info322_{K}.json'));NM=[f'pr328_{K}_{i}' for i in range(8)];s,k,c=(x.mean(0) for x in S.rates(NM));P_={a:[] for a in('sp','spf','fq')}
for n in NM:
    z=np.load(D+f'E-0194/b/{n}.jsonl.price.npz')
    for q in z.files:
        if q[:3] not in('sp_','st_'): continue
        x=z[q].astype(float);t=x.shape[-1]*9
        if q[:3]=='sp_': P_['sp'].append(.5*x.sum(-1)**2/(t-9));P_['spf'].append(.5*(x**2).sum(-1)/(t-9))
        if q[:3]=='st_': P_['fq'].append(.5*x.sum(-1)**2/t)
sp,spf,fq=(np.mean(P_[a],0) for a in('sp','spf','fq'));print(K,'draws',len(P_['sp']),'whole state a token at 8 6 4 3 2 bit: old',s.sum((0,1)).round(4),'stored',sp[:,:,0].sum((0,1)).round(4),'folds apart',spf[:,:,0].sum((0,1)).round(4),'rotated',sp[:,:,1].sum((0,1)).round(4),'KV at 4 3 2',k.sum((0,1,2)).round(5))
rk=lambda a:np.argsort(np.argsort(a.ravel()));print('rank of heads at 2 bit: SP with SPf %.3f, with old %.3f, with GGA %.3f'%tuple(np.corrcoef(rk(sp[:,:,0,4]),rk(y))[0,1] for y in(spf[:,:,0,4],s[:,:,4],c[:,:,4])))
Q=dict(J=S.queue(g,s,k),SP=S.queue(g,sp[:,:,0],k),SPf=S.queue(g,spf[:,:,0],k),SR=S.queue(g,sp[:,:,1],k),FQ=S.queue(g,fq,k));QG=S.queue(g,c,0*k);w4={b:S.gga(g,c,b) for b in(4,5,6)}
X={r['rid']:r for r in json.load(open(D+f'E-0191/specs/gate322_{K}.json'))['rows']};O={q['rid']:q['gen'] for q in map(json.loads,open(D+f'E-0194/b/gate322_{K}.jsonl'))};u=set(I['A'])|set(I['B']);rng=np.random.default_rng(323);R=[t for t in I['C'] if len(O[t])>=T]+[t for t in rng.permutation(sorted(O)) if len(O[t])>=T and t not in u and t not in I['C']]
by={a:[t for t in R if t.startswith(a)] for a in('cnt','kor','math','zebra')};C=[]
while len(C)<8:
    for a in by:
        if by[a] and len(C)<8: C.append(by[a].pop(0))
out={}
for i,t in enumerate(C):
    P=len(X[t]['prompt_ids']);cap=CAP*S.full(g,P+T);p={a:S.plan(g,q,P,T,cap) for a,q in Q.items()};p['G2']=S.follow(g,QG,p['SP']);p['Gf']=S.follow(g,QG,p['SPf']);p.update({f'P{b}':S.plan(g,Q['SP'],P,T,cap,w4[b],True) for b in w4});wf=S.gga(g,c,0,cap-g['win']-(P+T)//128*g['A']*g['Hk']*sum(g['kb'][2]));f=S.plan(g,Q['SP'],P,T,cap,wf,True)
    if f['reach']==T: p['PF']=f
    assert all(S.check(g,q,P,T,cap)<=0 for q in p.values()),t;out[t]=dict(reach={a:q['reach'] for a,q in p.items()},end={a:q['end'] for a,q in p.items()});print(i,t,'prompt',P,out[t]['reach'],'SP end',p['SP']['end'])
    if len(sys.argv)<6: json.dump(dict(model='/dev/shm/aqrl_hyb/'+K,T=T,arms=[dict(name='exact')]+[dict(name=a,**{v:p[a][v] for v in('state','kv','ev')},**({'basis':1} if a=='SR' else {})) for a in p],rows=[dict(rid=t,prompt_ids=X[t]['prompt_ids'],gen=O[t][:T])]),open(D+f'E-0191/specs/rq328_{K}_{TAG}_{i}.json','x'))
if len(sys.argv)<6: json.dump(out,open(f'../plan328_{K}_{TAG}.json','x'))
