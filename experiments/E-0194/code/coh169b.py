"""coh169b.py (host): coh169.py for the KV heads too: S of a KV unit = signed sum over all its tokens' errors, squared. Same rows; no constant fitted"""
import numpy as np,refit164 as Q,sys
P4,F=Q.P4,Q.F;O=F.D+'E-0191/out/f/';z=[np.load(O+f'p164h_s0_{p}.npz') for p in P4.PARTS];cat=lambda k:np.concatenate([x[k] for x in z])
w=np.array(F.units()['width']);ix=np.array([{2:0,3:1,4:2,6:3,8:4}[int(v)] for v in w]);pick=lambda a:a.reshape(32,3,768,5)[:,:,np.arange(768),ix]
KI=lambda a:a.transpose(0,1,3,2,4,5).reshape(32,3,64,5)[...,[1,0]]
c=1/4096;I,S2=pick(cat('st_I').sum(-1)),pick(cat('st_S1'))**2;I[:,:,w==8]=0;S2[:,:,w==8]=0;kI,kS=KI(cat('kv_I').sum(-1)),KI(cat('kv_S1'))**2;kW=KI(cat('kv_IW').sum(-1))
m=lambda a:c*a.mean((0,1));ast,akv,_=Q.prices(False);assert np.allclose(akv,m(kI));b=Q.bands()
print('KV S/I: 4>3 total %.2f, 3>2 total %.2f'%tuple(m(kS).sum(0)/m(kI).sum(0)),'| IW/I',(m(kW).sum(0)/m(kI).sum(0)).round(2))
A=dict(I=(m(I),m(kI)),S=(m(S2),m(kS)),R=(np.maximum(m(I),m(S2)),np.maximum(m(kI),m(kS))),W=(m(S2),m(kW)))
if __name__=='__main__':
  for role in('fit','test'):
    T={k:Q.rows(role,a,k2,b) for k,(a,k2) in A.items()};print('\n'+role,'measured / forecast over the 2,048 tokens priced, no constant');L=np.array([y-x for x,y in Q.WINS[:4]]);M={k:[] for k in A};rng=np.random.default_rng(3);B={k:[] for k in A};idx=rng.integers(0,16,(2000,16))
    for n in T['I']:
        D=np.array([x[0][:4]@L for x in T['I'][n][0]]);d=D.mean();r={k:d/(T[k][n][1].sum()*2048) for k in A};print(f'  {n:14}',{k:round(float(v),2) for k,v in r.items()},'nats',round(float(d),2))
        if d>.2: [(M[k].append(abs(np.log(v))),B[k].append(np.log(np.maximum(D[idx].mean(1),1e-3)/(T[k][n][1].sum()*2048)))) for k,v in r.items()]
    g={k:np.median(np.abs(np.array(v)),0) for k,v in B.items()}
    print('  typical miss x',{k:round(float(np.exp(np.median(v))),2) for k,v in M.items()},'mean |log| x',{k:round(float(np.exp(np.mean(v))),2) for k,v in M.items()},'largest',{k:round(float(np.exp(max(v))),2) for k,v in M.items()},'| P(typical miss S < I)',round(float((g['S']<g['I']).mean()),3),'R < I',round(float((g['R']<g['I']).mean()),3))
