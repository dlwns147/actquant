"""mk110.py: step 110 (container, CPU): plans from the prices G, I, H (dp110.py), constants from the uniform maps as mk103c.py, 32 fresh exact-state texts; specs n110_PLAN: rows E, F and the lane without KV narrowing"""
import json,os,sys,numpy as np,torch
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import mk103 as M, dp110 as DP
A,SD,CD,W=M.A,M.SD,M.CD,M.W;b_=lambda f:(lambda q:np.stack([np.asarray(q[j][0]) for j in sorted(q)]).astype(int))(torch.load(A+f,map_location='cpu',weights_only=False)['plan'])
Q=np.stack([b_(M.PL[p]) for p in('HX1017','A2','DB7')]).min(0)>=6;assert Q.sum()==58;c0={k:v.mean((0,1,2)) for k,v in DP.P.items()};B7,B8=6997856,8544352
def plan(k,B,g=False): c=c0[k].copy();c[Q,:3]+=1e9*g;o=DP.dp(c,B);assert DP.size(o)<=B;return DP.W[o].reshape(24,32)
PL={'G7':plan('G',B7),'I7':plan('I',B7),'H7':plan('H',B7),'H7g':plan('H',B7,1),'G8':plan('G',B8),'H8':plan('H',B8),'H8g':plan('H',B8,1)};OLD={'HX1017':'P103_HX1017','A2':'P103_A2','U4S':'P103_U4S'}
U={w:np.load(CD+f'U{w}u_cmp.npz') for w in W}
used={r['group'] for i in(0,1) for r in json.load(open(SD+f'rep_HX1017_{i}.json'))['rows']}|{r['group'] for i in(0,1) for r in json.load(open(SD+f'r104_{i}.json'))['rows']}
T=sorted((r for r in map(json.loads,open(A+'E-0190/out/d/EE_0.jsonl')) if len(r['prompt_ids'])+len(r['gen'])>8192 and r['group'] not in used and len(r['prompt_ids'])<=1792),key=lambda r:r['group']);print('fresh texts',len(T));T=[T[i] for i in sorted(np.random.default_rng(110).choice(len(T),32,False))];print([t['group'] for t in T],{t['meta']['task'] for t in T})
def row(r,lane): k=8192-len(r['prompt_ids'])+1;return dict(rid=f"{r['group']}_{lane}",group=r['group'],prompt_ids=r['prompt_ids'],hist=r['gen'][:k],kind='Q',t_b=k,actions=[],after='forced',seed=r['seed'],n_end=k,klref=None,sched=[[1,['exact']],[1<<30,['rsr']]],meta=dict(lane=lane,kv=[],null=0,task=r['meta']['task'],item=r['meta']['item']))
R=[row(r,l) for l in('E','F','none') for r in T]
for p,b in PL.items():
    q=torch.load(A+M.PL['U4'],map_location='cpu',weights_only=False)
    for i,j in enumerate(sorted(q['plan'])): o=q['plan'][j][0];q['plan'][j]=(torch.as_tensor(b[i]).to(o.dtype) if torch.is_tensor(o) else b[i].astype(np.asarray(o).dtype),)+tuple(q['plan'][j][1:])
    f=A+f'E-0194/{p}.pt'
    if os.path.exists(f): assert (b_(f'E-0194/{p}.pt')==b).all(),(f,'exists and differs')
    else: torch.save(q,f)
    np.savez(CD+f'P110_{p}_cmp.npz',**{x:sum(np.where(b==w,U[w][x],0) for w in W).astype(np.float32) for x in('ah','bh','ch')},kap=.5,tau=.05,plan=p)
    print(p,'bytes',DP.size(np.searchsorted(DP.W,b.ravel())),'widths',dict(zip(*[x.tolist() for x in np.unique(b,return_counts=True)])),'of the 58 at 4 bit or less',int((b[Q]<=4).sum()))
for p in list(PL)+list(OLD): json.dump(dict(plan=p,cmp=OLD.get(p,'P110_'+p),s=[2048,4096,6144],hor=2048,end=8192,rows=R),open(SD+f'n110_{p}.json','w'))
print('specs',len(PL)+len(OLD))
