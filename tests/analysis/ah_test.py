# REGISTERED 11-20 06:5x (A held-out): answer-span JSD A vs search J on the 53 basin representatives + S0 (all ours), within-budget clear pair-families
import glob,csv,json,sys,types,numpy as np
exec(open('/home1/leesangjun/SJ/actquant/search/tests/analysis/h12_judge.py').read().split('for m,res in HP.items()')[0])
import scipy.stats; sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0,'.')
from utils.func import get_net_info
OUT=sys.argv[2] if len(sys.argv)>2 else '2611200700_dsheld'
for m,cf_ in [('Qwen3-8B','qwen3'),('Llama-3.1-8B-Instruct','llama')]:
    if len(sys.argv)>1 and sys.argv[1]!='both' and sys.argv[1]!=m: continue
    cfg=json.load(open(f'config/{cf_}.json'))[m]; mem=lambda a: get_net_info(a,cfg,{'w':128,'k':128,'v':128},n_token=16384,residual_length=128,attn_sink=8)['memory']/2**30
    RA={}
    for f in glob.glob(f'save/awq_table/{OUT}/{m}/shard*.jsonl'):
        for x in map(json.loads,open(f)): RA[x['id']]=float(np.mean([r['jsd'] for r in x['rows']]))
    BD=glob.glob(f'save/awq_table/2611190900_{m}_{TAG}_basins')[0]; S0D=glob.glob(f'save/awq_table/2611030000_{m}_{TAG}_p2sel_moo4_keep')[0]
    BR=list(csv.DictReader(open(BD+'/archs.csv'))); SR=list(csv.DictReader(open(S0D+'/archs.csv')))
    C=[]
    for r in BR:
        i=f"bas:{r['idx']}"
        if i in RA: C.append(dict(id=i,b=r['budget'],J=np.log(float(r['J'])),A=np.log(RA[i]),mem=mem(json.loads(r['arch_json'])),X=load(BD,H,L,int(r['idx']))))
    for b,si in sorted({(r['budget'],int(r['s0_idx'])) for r in BR}):
        i=f'S0:{b}'
        if i in RA: C.append(dict(id=i,b=b,J=np.log(float(SR[si]['search_j'])),A=np.log(RA[i]),mem=mem(json.loads(SR[si]['arch_json'])),X=load(S0D,H,L,si)))
    S0s=sorted([c for c in C if c['id'].startswith('S0:')],key=lambda c:c['mem'])
    def slope(k,b):
        xs=[c['mem'] for c in S0s]; j=[c['b'] for c in S0s].index(b); lo,hi=max(j-1,0),min(j+1,len(S0s)-1)
        return (S0s[hi][k]-S0s[lo][k])/(S0s[hi]['mem']-S0s[lo]['mem'])
    CL=[]
    for b in sorted({c['b'] for c in C},key=float):
        R=[c for c in C if c['b']==b]; sl={k:slope(k,b) for k in 'JA'}
        for x in range(len(R)):
            for y in range(x+1,len(R)):
                a,c=R[x],R[y]; Pd=per(a['X'],c['X'])
                for f,Pp in Pd.items():
                    e=np.mean([p.mean() for p in Pp]); bs=[np.mean([p[rg.integers(len(p),size=len(p))].mean() for p in Pp]) for _ in range(1000)]
                    lo,hi=np.percentile(bs,[2.5,97.5])
                    if lo>0 or hi<0:
                        dm=a['mem']-c['mem']; CL.append(dict(b=b,f=f,d=e,r={k:a[k]-c[k]-sl[k]*dm for k in 'JA'},s0=a['id'].startswith('S0') or c['id'].startswith('S0')))
    ok=lambda k:np.array([.5 if c['r'][k]==0 else float((c['r'][k]<0)==(c['d']>0)) for c in CL])
    A={k:ok(k) for k in 'JA'}; Bc=np.array([c['b'] for c in CL])
    out=[]
    for _ in range(4000):
        ix=np.concatenate([rg.choice(np.where(Bc==b)[0],size=(Bc==b).sum()) for b in np.unique(Bc)]); out.append(A['A'][ix].mean()-A['J'][ix].mean())
    lo,hi=np.percentile(out,[2.5,97.5]); thr=0 if m.startswith('Qwen') else -0.05
    fam={f:((np.array([c['f']==f for c in CL])).sum(),A['J'][[c['f']==f for c in CL]].mean(),A['A'][[c['f']==f for c in CL]].mean()) for f in FAM if any(c['f']==f for c in CL)}
    harm=[f for f,(n,j,z) in fam.items() if j>=.75 and z<j-.10]
    print(f"== {m}: {len(C)} configs, {len(CL)} clear pair-families; share J {A['J'].mean():.3f}  A {A['A'].mean():.3f}  A-J [{lo:+.3f}, {hi:+.3f}] (need lower > {thr})  harmed {harm} -> {'PASS' if lo>thr and not harm else 'FAIL'}")
    for f,(n,j,z) in fam.items(): print(f'   {f:14s} n {n:3d}  J {j:.2f}  A {z:.2f}')
    s0=np.array([c['s0'] for c in CL]); print(f"   pairs with S0: n {s0.sum()} J {A['J'][s0].mean():.2f} A {A['A'][s0].mean():.2f}; rep-vs-rep: n {(~s0).sum()} J {A['J'][~s0].mean():.2f} A {A['A'][~s0].mean():.2f}")
