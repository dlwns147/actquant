"""mk141.py (container, CPU): step 141, plans, constants, specs.
Plans S141{S,F,N}.pt = 8 bit everywhere, 256 heads at 3 bit: slow / fast third inside each layer, NP = drawn from the heads outside the 58 (grp141.py). Fit weights as in U8.pt. Constants S141x_cmp.npz: per head those of the uniform map of its width (U8u, U3u), as in steps 103, 124.
m = number of oldest KV blocks whose 3 -> signed 2 bit frees nearest to 256 x 10,240 B.
Specs: j141S_{0,1,2}, j141F_{0,1,2}, j141N_{0,1}: 10 or 11 (N 16) texts each of the 32 of step 104, read to token 7,808; s 4,096, 5,760; S has the rows of the oldest KV blocks too (8 rows a text), F those of the m blocks after a prefix of 14 (7), N 5. s141 (smoke, 2 texts to 1,600 tokens, s 640, 1,152, m 2, prefix 1, plan S), s141u / s141p: the same batch for plain cmp191.py, all rows plan U8 / plan S141S. c141: CPU test, 1 text"""
import json,os,copy,numpy as np,torch
import grp141 as G
A=G.R;SD=A+'E-0191/specs/';CD=A+'E-0191/out/coef/';HB=lambda b:b*2048+256+(1024 if b==2 else 256);UB=768*HB(8)+8*264*768+96;assert UB==14598240
a=G.keep();S,F=G.groups(a);P=G.prot();N=G.np_(P);U8=torch.load(A+'E-0194/U8.pt',map_location='cpu',weights_only=False);U3=torch.load(A+'E-0194/U3.pt',map_location='cpu',weights_only=False);C={w:np.load(CD+f'U{w}u_cmp.npz') for w in(3,8)};assert all(float(C[w]['kap'])==.5 and float(C[w]['tau'])==.05 for w in C)
for n,m in(('S',S),('F',F),('N',N)):
    q=copy.deepcopy(U8);nm='S141'+n;b=np.where(m,3,8)
    for l,k in enumerate(sorted(q['plan'])):
        o=q['plan'][k];assert (np.asarray(o[0])==8).all() and np.array_equal(np.asarray(o[1]),np.asarray(U3['plan'][k][1])),'fit weights differ between widths';x=torch.as_tensor(b[l]).to(o[0].dtype) if torch.is_tensor(o[0]) else b[l].astype(np.asarray(o[0]).dtype);q['plan'][k]=(x,)+tuple(o[1:])
    f=A+f'E-0194/{nm}.pt';c={x:np.where(m,C[3][x],C[8][x]).astype(np.float32) for x in('ah','bh','ch')};g=CD+nm+'_cmp.npz'
    if os.path.exists(f): z=torch.load(f,map_location='cpu',weights_only=False)['plan'];assert all((np.asarray(z[k][0])==b[l]).all() for l,k in enumerate(sorted(z)));y=np.load(g);assert all(np.array_equal(y[x],c[x]) for x in c)
    else: torch.save(q,f);np.savez(g,**c,kap=.5,tau=.05,plan=nm)
    print(nm,'heads at 3 bit',m.sum(),'a layer',sorted(set(m.sum(1).tolist())),'of the 58:',(m&P).sum(),'| median memory',round(float(np.median(1/(1-a[m]))),1),'| state bytes',UB-256*10240)
free=256*(HB(8)-HB(3));kb=851968-598016;M=round(free/kb);PB=UB-free;assert free==2621440;print(f'freed by a state group {free} B; a KV block {kb} B; {M} blocks = {M*kb} B, {M*kb/free-1:+.2%}')
T=[x for i in(0,1) for x in json.load(open(SD+f'r104_{i}.json'))['rows'][::5]];assert len({x['group'] for x in T})==32;print('longest prompt',max(len(x['prompt_ids']) for x in T))
def rows(x,ar,end):
    p=len(x['prompt_ids']);h=x['hist'][:end-p+1];assert len(h)==end-p+1 and p<=255
    return [dict(x,rid=f"{x['group']}_{j}",hist=h,t_b=len(h),n_end=len(h),actions=[],sched=[[1,['exact' if j=='E' else 'rsr']]],meta=dict(j=j,arm=j,M=1<<40,task=x['meta']['task'],item=x['meta']['item'],**(dict(x=1) if j=='E' else {}))) for j in ar]
def out(n,R,pl='S',m=M,pre=14,**k): json.dump(dict(plan='U8',cmp='U8u',plan2='S141'+pl,cmp2='S141'+pl,ub=UB,pb=PB,ledger_state=PB,mode='replay',m=m,pre=pre,kv2='signed',cvt='slope',rows=R,**k),open(SD+n+'.json','w'));print(n,len(R),'rows')
arm=lambda s,kv,c=0:['E','U']+[f'S{x}' for x in s]+['S0']+([f'K{x}' for x in s]+['K0'])*kv+[f'C{x}' for x in s]*c
PT=dict(S=3,F=3,N=2)      # parts: at most 88 rows, for a 48 GB card
for n in 'SFN':
    for i in range(PT[n]): out(f'j141{n}_{i}',[y for x in T[i::PT[n]] for y in rows(x,arm((4096,5760),n=='S',n=='F'),7808)],n)
q=[y for x in(T[0],T[1]) for y in rows(x,arm((640,1152),1,1),1600)];out('s141',q,m=2,pre=1);out('c141',[y for y in rows(T[0],arm((640,768),1,1),1100)],m=2,pre=1)
pl=lambda n,p,c:(json.dump(dict(plan=p,cmp=c,mode='gen',rows=[dict(y,rid=y['rid']+n,sched=[[1,['rsr']]],meta=dict(arm='p',task=y['meta']['task'])) for y in q]),open(SD+n+'.json','w')),print(n,len(q),'rows'));pl('s141u','U8','U8u');pl('s141p','S141S','S141S')
