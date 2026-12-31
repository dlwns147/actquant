"""read362.py h1r7|nemo4b (host): step 360, rules frozen in mk362.py; written before output"""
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
be=ra('B','E8');fl=ra('b16','B');nx=ra('NX','E8');sh('B / E8',be);sh('floor / B',fl);sh('NX / E8',nx);print('(0) readable:',.9<=be[0]<=1.1 and fl[0]<=.2)
for n in N[4:]:
    if n!='b16': R[n]=ra(n,'B','b16');sh('r '+n,R[n])
print('(1) write rule of the harness is the loss:',nx[0]<=.5 and nx[2]<1);F=R['fresh'];print('(2)','BUILD-UP' if F[0]<=.5 and F[2]<1 else 'ONE ROUNDING IS ENOUGH' if F[1]>=.7 else 'open')
c=[w for w,q in(('FP16 scales',R['fs'][0]<=.5),('scale feedback',R['ysc'][0]<=.5),('refit / clipping',min(R['noref'][0],R['row'][0])<=.5),('one-sided bias',R['twin'][0]<=.3 and R['sr'][0]<=.5),('independent noise',.5<=R['twin'][0]<=2)) if q];print('(3) under build-up:',c or 'none of the named')
for n,b in(('NX','E8'),('noref','B'),('row','B'),('sr','B')): v=ra(n,b,None,(.625,99.375));sh(f'(4) {n} / {b}',v);print('    goes to the real queue' if v[0]<=.9 and v[2]<1 else '    no')
