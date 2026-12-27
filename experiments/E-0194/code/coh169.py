"""coh169.py (host): is the under-pricing of slow state heads the reinforcement of successive writes' rounding errors? Price per head = 1/2 x: I = squares per write (now), S = signed sum over writes squared, R = max(I, S) = reinforcement counted, cancellation NOT (step 111: cancelled errors still act by curvature). No constant fitted; f161 / f164 rows, both used before (post hoc)"""
import numpy as np,refit164 as Q
P4,F=Q.P4,Q.F;O=F.D+'E-0191/out/f/';z=[np.load(O+f'p164h_s0_{p}.npz') for p in P4.PARTS]
w=np.array(F.units()['width']);ix=np.array([{2:0,3:1,4:2,6:3,8:4}[int(v)] for v in w]);cat=lambda k:np.concatenate([x[k] for x in z])
pick=lambda a:a.reshape(32,3,768,5)[:,:,np.arange(768),ix]
I=pick(cat('st_I').sum(-1));S2=pick(cat('st_S1'))**2;I[:,:,w==8]=0;S2[:,:,w==8]=0
ast,akv,src=Q.prices(False);b=Q.bands();c=np.nansum(ast)/np.nansum(I.mean((0,1)));print('scale of price to I',c,np.nanmax(abs(ast-c*I.mean((0,1)))),'(1/2/2048 =',1/4096,')')
mi,ms=I.mean((0,1)),S2.mean((0,1));A=dict(I=c*mi,S=c*ms,R=c*np.maximum(mi,ms))
ok=(w<8)&(mi>0)
for k in range(3): s=ok&(b==k);print(Q.BN[k],'heads',s.sum(),'S/I total %.2f median %.2f'%(ms[s].sum()/mi[s].sum(),np.median(ms[s]/mi[s])),'| by width',{int(x):round(ms[s&(w==x)].sum()/mi[s&(w==x)].sum(),2) for x in np.unique(w[s])})
for role in('fit','test'):
    T={k:Q.rows(role,a,akv,b) for k,a in A.items()};print('\n'+role,'measured / forecast over the 2,048 tokens priced, no constant');L=np.array([y-x for x,y in Q.WINS[:4]]);M={k:[] for k in A}
    for n in T['I']:
        if not(n[0]=='g' or n.startswith('state')): continue
        d=np.mean([x[0][:4]@L for x in T['I'][n][0]]);r={k:d/(T[k][n][1].sum()*2048) for k in A};print(f'  {n:14}',{k:round(float(v),2) for k,v in r.items()},'nats',round(float(d),2))
        if d>.1: [M[k].append(abs(np.log(v))) for k,v in r.items()]
    print('  typical miss x',{k:round(float(np.exp(np.median(v))),2) for k,v in M.items()},'largest',{k:round(float(np.exp(max(v))),2) for k,v in M.items()})
