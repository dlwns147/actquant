"""mk126.py (container, CPU): step 125: W32 V32 (32 WikiText windows), W16b (windows 16 to 31); from mk124.py: step 124: = mk121.py for the four plans O7 W7 C7 V7: 7 MB by the integer program on price103's G with own labels; text = maths thinking (p103 _own) or WikiText-2 (p122 own), error = conversion + writes, or the conversion alone -> E-0194/NAME.pt, P124_NAME_cmp.npz, specs t117_NAME_{0,1}"""
import json,os,sys,numpy as np,torch
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import mk103 as M,dp110 as DP
A,SD,CD,W=M.A,M.SD,M.CD,M.W;q55=np.load(A+'E-0194/q117.npz')['q55'];b_=lambda f:(lambda q:np.stack([np.asarray(q[j][0]) for j in sorted(q)]).astype(int))(torch.load(A+f,map_location='cpu',weights_only=False)['plan']);hx=b_(M.PL['HX1017']);db7=b_(M.PL['DB7'])
F=dict(m=[f'p103_KIVI_s0_{g}_own' for g in('0-8','8-16')],w=[f'p122_own_{g}' for g in('0-8','8-16')]+[f'p125_own_{g}' for g in('0-8','8-16')],b=[f'p125_own_{g}' for g in('0-8','8-16')]);U={w:np.load(CD+f'U{w}u_cmp.npz') for w in W}
for n,t,e in(('W32','w',2),('V32','w',1),('W16b','b',2)):
    c=np.nanmean(np.concatenate([np.load(A+f'E-0191/out/f/{f}.npz')['st_G'][...,:e].sum(-1) for f in F[t]]),(0,1)).reshape(768,5);o=DP.dp(c,6997856);b=DP.W[o].reshape(24,32);assert DP.size(o)<=6997856
    z=torch.load(A+M.PL['U4'],map_location='cpu',weights_only=False)
    for i,j in enumerate(sorted(z['plan'])): q=z['plan'][j][0];z['plan'][j]=(torch.as_tensor(b[i]).to(q.dtype) if torch.is_tensor(q) else b[i].astype(np.asarray(q).dtype),)+tuple(z['plan'][j][1:])
    f=A+f'E-0194/{n}.pt';assert not os.path.exists(f),f;torch.save(z,f);np.savez(CD+f'P124_{n}_cmp.npz',**{x:sum(np.where(b==w,U[w][x],0) for w in W).astype(np.float32) for x in('ah','bh','ch')},kap=.5,tau=.05,plan=n)
    for i in(0,1): d=json.load(open(SD+f't96_{i}.json'));json.dump(dict(plan=n,cmp='P124_'+n,rows=[dict(x,sched=[[1,['rsr']]]) for x in d['rows']]),open(SD+f't117_{n}_{i}.json','w'))
    print(n,'bytes',DP.size(o),'widths',np.bincount(o,minlength=5).tolist(),'of the 55 at HX width or more',int((b[q55]>=hx[q55]).sum()),'same width as HX1017',round(float((b==hx).mean()),2),'DB7',round(float((b==db7).mean()),2))
