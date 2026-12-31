"""read362.py h1r7|nemo4b (host): step 360, rules frozen in mk362.py; written before output. Changed 12-31 18:1x on p176, before any main output was read: (0) failing = no verdict and nothing goes on; fresh also takes away errors that come from OTHER layers, so (2) says build-up only with rs16: KL in the 144-token cycle, just before a reset against just after, over B at the same places; width alone = b10 / fs; a twin level with B does not show independent noise; share of the state error by layer told"""
import json,sys,numpy as np
m=sys.argv[1];D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/';pl=json.load(open('../plan328_h1r7_a50.json')) if m=='h1r7' else None;W=np.random.default_rng(0).multinomial(8,[1/8]*8,20000);X=[];ids=[];C=[];N=None
for i in range(8):
    z=np.load(D+f'rq362_{m}_{i}.jsonl.kl.npz');t=str(z['rids'][0]);N=json.loads(str(z['names'][0]));v=np.nan_to_num(z['kl'][0]).astype(float);r=pl[t]['reach']['SP'] if pl else v.shape[1];X.append(v[:,:r].sum(1));ids.append(t);C.append([v[:,k:k+1000].mean(1)*1e3 for k in range(0,v.shape[1]-900,1000)]);print(t[:40],r,dict(zip(N,X[-1].round(2).tolist())))
X=np.array(X);C=np.array(C);k=np.array([t[:3]=='cnt' for t in ids]);ix={n:a for a,n in enumerate(N)};S=W@X;R={}
for a,n in enumerate(N):
    if n!='exact': print(f'{n:6} m nats a token by 1,000 tokens, natural',C[~k].mean(0)[:,a].round(2).tolist(),'counters',C[k].mean(0)[:,a].round(2).tolist())
def ra(n,b,f=None,q=(2.5,97.5)):
    g=lambda x:(x[...,ix[n]]-(x[...,ix[f]] if f else 0))/(x[...,ix[b]]-(x[...,ix[f]] if f else 0));lo,hi=np.percentile(g(S),q);return g(X.sum(0)),lo,hi,g(X[k].sum(0)),g(X[~k].sum(0))
sh=lambda t,v:print(f'{t:14} {v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}] | counters {v[3]:.3f} natural {v[4]:.3f}')
be=ra('B','E8');fl=ra('b16','B');nx=ra('NX','E8');sh('B / E8',be);sh('floor / B',fl);sh('NX / E8',nx);ok=.9<=be[0]<=1.1 and fl[0]<=.2;print('(0) readable:',ok)
cy=[]
for i in range(8):
    z=np.load(D+f'rq362_{m}_{i}.jsonl.kl.npz');v=np.nan_to_num(z['kl'][0]).astype(float);T=v.shape[1]//144*144;v=v[:,1:1+T-144].reshape(len(v),-1,144);cy.append(v[:,2:].mean(1))
cy=np.array(cy);h=lambda a,s:cy[:,ix[a]][:,s].mean(1);A_,Z_=slice(0,36),slice(108,144)
for nm,q in(('just after a reset',A_),('just before the next',Z_)):
    x=np.stack([h('rs16',q)-h('b16',q),h('B',q)-h('b16',q)],1);b=W@x;b=b[:,0]/b[:,1];print(f'rs16 / B {nm}: {x[:,0].sum()/x[:,1].sum():.3f} [{np.percentile(b,2.5):.3f}, {np.percentile(b,97.5):.3f}]')
x=np.stack([(h('rs16',Z_)-h('b16',Z_))-(h('rs16',A_)-h('b16',A_)),h('B',slice(0,144))-h('b16',slice(0,144))],1);b=W@x;b=b[:,0]/b[:,1];gr=(x[:,0].sum()/x[:,1].sum(),np.percentile(b,2.5));print(f'rs16: growth inside the cycle (before - after a reset), share of B: {gr[0]:.3f}, lower end {gr[1]:.3f} (above 0 = error grows again)')
e=[];
for i in range(8): q=np.load(D+f'rq362_{m}_{i}.jsonl.err0.npz');e.append(q['err'].sum(0));nme=q['names'].tolist()
e=np.array(e).sum(0);b_=e[:,nme.index('B')];l=b_.sum(1)/b_.sum();o=np.argsort(-l);k_=np.sort(b_.ravel())[::-1].cumsum()/b_.sum();print('state error of B: layers with most',[(int(j),round(float(l[j]),3)) for j in o[:5]],'| heads for half / 90 % of it',int((k_<.5).sum()+1),int((k_<.9).sum()+1),'of',b_.size)
for n in N[4:]:
    if n!='b16': R[n]=ra(n,'B','b16');sh('r '+n,R[n])
w_=ra('b10','fs','b16');sh('width b10 / fs',w_)
v1=('(1) write rule of the harness is the loss:',nx[0]<=.5 and nx[2]<1);F=R['fresh'];v2=('(2)','BUILD-UP, seen inside the cycle too' if F[0]<=.5 and F[2]<1 and gr[1]>0 else 'fresh helps, but not shown to be build-up in the head (other layers or attention)' if F[0]<=.5 and F[2]<1 else 'ONE ROUNDING IS ENOUGH' if F[1]>=.7 else 'open')
c=[w for w,q in(('FP16 scales',R['fs'][0]<=.5),('scale feedback',R['ysc'][0]<=.5),('refit / clipping',min(R['noref'][0],R['row'][0])<=.5),('one-sided bias',R['twin'][0]<=.3 and R['sr'][0]<=.5)) if q];v3=('(3) under build-up:',c or 'none of the named')
if ok: print(*v1);print(*v2);print(*v3)
else: print('NOT READABLE by (0): sizes above are told, NO VERDICT, nothing goes on')
for n,b in(('NX','E8'),('noref','B'),('row','B'),('sr','B')): v=ra(n,b,None,(.625,99.375));sh(f'(4) {n} / {b}',v);print('    goes to the real queue' if ok and v[0]<=.9 and v[2]<1 else '    no')
