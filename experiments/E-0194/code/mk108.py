"""mk108.py [OPEN]: step 108, causal arm (container, CPU), after read108.py wrote E-0194/heads108_OPEN.json (raw). From all heads 4 bit: U4A = only the runaway heads at 6 bit; U4B = as many heads of the 58 protected ones that do not run away at 6 bit.
Constants from the uniform maps as mk103.py. Specs n108_{U4A,U4B} = rows of mk103c.py: E, F and the lane without KV narrowing, 32 texts, s 2,048 / 4,096 / 6,144. Reference on record: n103_U4_none. An existing plan file must be equal"""
import json,os,sys,numpy as np,torch
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import mk103 as M
A,SD,CD,W=M.A,M.SD,M.CD,M.W;O=os.environ.get('R108_ROOT',A);op=(sys.argv+['raw'])[1];L=json.load(open(O+f'E-0194/heads108_{op}.json'));q0=torch.load(A+M.PL['U4'],map_location='cpu',weights_only=False);k=sorted(q0['plan']);b_=lambda q:np.stack([np.asarray(q['plan'][j][0]) for j in k]).astype(int);assert (b_(q0)==4).all()
a,b=L['runaway'],L['quiet'];assert a and len(set(map(tuple,a+b)))==len(a)+len(b),'no runaway heads, or a head twice';print('open-loop error',op,': runaway heads',len(a),', quiet ones of the 58',len(b),'' if len(a)==len(b) else '-- UNEQUAL ARMS')
src=json.load(open(SD+'n103_U4.json'));keep=[r for r in src['rows'] if r['meta']['lane'] in('E','F')];F=[r for r in keep if r['meta']['lane']=='F'];assert len(F)==32;U={w:np.load(CD+f'U{w}u_cmp.npz') for w in W}
for p,hs in dict(U4A=a,U4B=b).items():
    if not hs: print(p,'left out: no such heads');continue
    B=np.full((24,32),4);B[tuple(np.array(hs).T)]=6;q=dict(q0,plan={})
    for i,j in enumerate(k): o=q0['plan'][j][0];q['plan'][j]=(torch.as_tensor(B[i]).to(o.dtype) if torch.is_tensor(o) else B[i].astype(np.asarray(o).dtype),)+tuple(q0['plan'][j][1:])
    f=O+f'E-0194/{p}.pt'
    if not os.path.exists(f): torch.save(q,f)
    o=torch.load(f,map_location='cpu',weights_only=False);assert (b_(o)==B).all() and all(np.array_equal(np.asarray(o['plan'][j][1]),np.asarray(q0['plan'][j][1])) for j in k),(f,'exists with other widths')
    c={x:sum(np.where(B==w,U[w][x],0) for w in W).astype(np.float32) for x in('ah','bh','ch')};np.savez(O+f'E-0191/out/coef/P108_{p}_cmp.npz',**c,kap=.5,tau=.05,plan=p)
    rows=keep+[dict(r,rid=f"{r['group']}_none",meta=dict(r['meta'],lane='none',kv=[],null=0)) for r in F];json.dump(dict(plan=p,cmp='P108_'+p,s=src['s'],hor=src['hor'],end=src['end'],rows=rows),open(O+f'E-0191/specs/n108_{p}.json','w'));print(f'n108_{p}',len(rows),'rows, 6-bit heads',len(hs),'by layer',(B==6).sum(1).tolist(),', state bytes',sum(int(v)*2048+256+256 for v in B.ravel())+8*264*768+96)
