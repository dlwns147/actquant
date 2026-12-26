"""mk121.py go NAME PRICE TAG (container, CPU): step 121: 7 MB state plan NAME by the integer program (dp110.dp) on price103's PRICE (G | I) with the files p103_KIVI_s0_{0-8,8-16}TAG.npz (mean over texts and s); constants from the uniform maps; specs of step 114 (b)'s 128 whole texts -> t117_NAME_{0,1}. Nothing is read from HX1017 or any accuracy"""
import json,os,sys,numpy as np,torch
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import mk103 as M,dp110 as DP
_,n,k,t=sys.argv[1:5];A,SD,CD,W=M.A,M.SD,M.CD,M.W;assert k in'GI' and n not in('I55','I57','H55','H57')
c=np.nanmean(np.concatenate([np.load(A+f'E-0191/out/f/p103_KIVI_s0_{g}{t}.npz')['st_'+k].sum(-1) for g in('0-8','8-16')]),(0,1)).reshape(768,5);o=DP.dp(c,6997856);b=DP.W[o].reshape(24,32);assert DP.size(o)<=6997856
z=torch.load(A+M.PL['U4'],map_location='cpu',weights_only=False)
for i,j in enumerate(sorted(z['plan'])): q=z['plan'][j][0];z['plan'][j]=(torch.as_tensor(b[i]).to(q.dtype) if torch.is_tensor(q) else b[i].astype(np.asarray(q).dtype),)+tuple(z['plan'][j][1:])
f=A+f'E-0194/{n}.pt';assert not os.path.exists(f),f;torch.save(z,f);U={w:np.load(CD+f'U{w}u_cmp.npz') for w in W};np.savez(CD+f'P121_{n}_cmp.npz',**{x:sum(np.where(b==w,U[w][x],0) for w in W).astype(np.float32) for x in('ah','bh','ch')},kap=.5,tau=.05,plan=n)
for i in(0,1): d=json.load(open(SD+f't96_{i}.json'));json.dump(dict(plan=n,cmp='P121_'+n,rows=[dict(x,sched=[[1,['rsr']]]) for x in d['rows']]),open(SD+f't117_{n}_{i}.json','w'))
q=np.load(A+'E-0194/q117.npz')['q55'];b_=lambda f:(lambda q:np.stack([np.asarray(q[j][0]) for j in sorted(q)]).astype(int))(torch.load(A+f,map_location='cpu',weights_only=False)['plan']);R={p:b_(M.PL[p]) for p in('HX1017','A2','DB7')};R['I7']=b_('E-0194/I7.pt')
print(n,'bytes',DP.size(o),'widths',np.bincount(o,minlength=5).tolist(),'of the 55 at HX width or more',int((b[q]>=R['HX1017'][q]).sum()),'| same width as',{p:round(float((b==v).mean()),2) for p,v in R.items()})
