"""mk117.py (container, CPU): step 117: widths of I7 and HX1017 exchanged in two groups of heads. Q55 = I7 and G7 both below every one of HX1017, A2, DB7, U4S, G8; Q57 = the other heads where I7 < HX1017. I55 / I57 = I7 with HX1017's widths in the group, H55 / H57 = HX1017 with I7's. Constants from the uniform maps (as P103 / P110); the 128 whole texts of step 114 (b) -> specs t117_ARM_{0,1}"""
import json,os,sys,numpy as np,torch
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import mk103 as M,dp110 as DP
A,SD,CD,W=M.A,M.SD,M.CD,M.W;b_=lambda f:(lambda q:np.stack([np.asarray(q[j][0]) for j in sorted(q)]).astype(int))(torch.load(A+f,map_location='cpu',weights_only=False)['plan'])
b={p:b_(M.PL[p]) for p in('HX1017','A2','DB7')};b.update({p:b_(f'E-0194/{p}.pt') for p in('I7','G7','G8','U4S')})
q55=np.maximum(b['I7'],b['G7'])<np.min([b[p] for p in('HX1017','A2','DB7','U4S','G8')],0);q57=(b['I7']<b['HX1017'])&~q55;q58=np.min([b[p] for p in('HX1017','A2','DB7')],0)>=6
print('Q55',q55.sum(),'of them I7 < HX1017',(q55&(b['I7']<b['HX1017'])).sum(),'in the 58 of step 103c',(q55&q58).sum(),'| Q57',q57.sum(),'in the 58',(q57&q58).sum());print('layers Q55',q55.sum(1).tolist(),'Q57',q57.sum(1).tolist())
U={w:np.load(CD+f'U{w}u_cmp.npz') for w in W};np.savez(A+'E-0194/q117.npz',q55=q55,q57=q57,q58=q58)
for n,(x,y,q) in dict(I55=('I7','HX1017',q55),I57=('I7','HX1017',q57),H55=('HX1017','I7',q55),H57=('HX1017','I7',q57)).items():
    v=np.where(q,b[y],b[x]);z=torch.load(A+M.PL['U4'],map_location='cpu',weights_only=False)
    for i,j in enumerate(sorted(z['plan'])): o=z['plan'][j][0];z['plan'][j]=(torch.as_tensor(v[i]).to(o.dtype) if torch.is_tensor(o) else v[i].astype(np.asarray(o).dtype),)+tuple(z['plan'][j][1:])
    f=A+f'E-0194/{n}.pt';assert not os.path.exists(f);torch.save(z,f);np.savez(CD+f'P117_{n}_cmp.npz',**{k:sum(np.where(v==w,U[w][k],0) for w in W).astype(np.float32) for k in('ah','bh','ch')},kap=.5,tau=.05,plan=n)
    print(n,'bytes',DP.size(np.searchsorted(DP.W,v.ravel())),'widths',dict(zip(*[x.tolist() for x in np.unique(v,return_counts=True)])))
    for i in(0,1):
        d=json.load(open(SD+f't96_{i}.json'));json.dump(dict(plan=n,cmp='P117_'+n,rows=[dict(x,sched=[[1,['rsr']]]) for x in d['rows']]),open(SD+f't117_{n}_{i}.json','w'))
