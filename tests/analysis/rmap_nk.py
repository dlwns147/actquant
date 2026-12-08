# READING PRICE MAP AT THE FRONTIER: on the same frontier configs, the per-axis x depth price of each reading (ridge of -reading difference on
# bit differences, within budget) next to the benchmark's (macro and per family); cosine between the two price vectors, budget bootstrap.
import glob,csv,json,sys,numpy as np
exec(open('/home1/leesangjun/SJ/actquant/search/tests/analysis/h12_judge.py').read().split('for m,res in HP.items()')[0])
exec(open('/home1/leesangjun/SJ/actquant/search/tests/analysis/frontier_map.py').read().split('for m in')[0].split('def feats')[1].join(['def feats','']) if False else '')
def feats(a):
    w=a['q']['w']; L=len(w['mlp.up_proj']); th=[range(0,L//3),range(L//3,2*L//3),range(2*L//3,L)]
    att=np.mean([w[k] for k in w if 'self_attn' in k],0); mlp=np.mean([w[k] for k in w if 'mlp' in k],0)
    return np.array([att[list(t)].mean() for t in th]+[mlp[list(t)].mean() for t in th]+[np.mean([x[0] for x in a['q']['k']]),np.mean([x[0] for x in a['q']['v']]),np.mean(a['p']['k']),np.mean(a['p']['v'])])
FN=['attnE','attnM','attnL','mlpE','mlpM','mlpL','Kbit','Vbit','Kprune','Vprune']
def rd(pat):
    o={}
    for f in glob.glob(pat):
        for x in map(json.loads,open(f)): o[x['id']]=x
    return o
def ds(x,sub):
    v=[]
    for r in x['rows']:
        if r['fam']!='SELF' or (sub!='all' and sub not in r['task']): continue
        pos=[k for k,p in enumerate(r['p1']) if p<0.95]
        if pos: v.append(r['gap'][pos[0]]>1e-6)
    return float(np.mean(v)) if v else np.nan
for m in sys.argv[1:]:
    J=rd(f'save/awq_table/2611130200_logitP/{m}/shard*.jsonl')|rd(f'save/awq_table/2611182100_sensJ/{m}/shard*.jsonl'); DS=rd(f'save/awq_table/2611201800_dsread/{m}/shard*.jsonl')
    C=[]
    def add(D,rows,idf):
        for r in rows:
            i=idf(r)
            if i not in J or i not in DS: continue
            X=load(D,H,L,int(r['idx']))
            if not all(t in X for ts in FAM.values() for t in ts): continue
            C.append(dict(kn=('knap' in i),b=r['budget'],x=feats(json.loads(r['arch_json'])),X=X,R={'lnJ':-np.log(np.mean(J[i]['J'])),**{f'DS_{s}':-ds(DS[i],s) for s in ['all','qa_gov','summ_gov','code_gov']},'jsd_ans':-np.mean([r_['jsd'] for r_ in DS[i]['rows']])}))
    P5=glob.glob(f'save/awq_table/2611130100_{m}_{TAG}_top5')[0]; add(P5,list(csv.DictReader(open(P5+'/archs.csv'))),lambda r:'top5:'+r['who'])
    PS=glob.glob(f'save/awq_table/2611182100_{m}_{TAG}_sens')[0]; add(PS,list(csv.DictReader(open(PS+'/archs.csv'))),lambda r:f"sens:{r['budget']}:{r['move']}")
    S0=glob.glob(f'save/awq_table/2611030000_{m}_{TAG}_p2sel_moo4_keep')[0]; add(S0,list(csv.DictReader(open(S0+'/archs.csv'))),lambda r:f"S0:{r['budget']}")
    B=sorted({c['b'] for c in C},key=float); P=[]
    for b in B:
        cs=[c for c in C if c['b']==b]
        for i in range(len(cs)):
            for k in range(i+1,len(cs)):
                if cs[i]['kn'] or cs[k]['kn']: continue
                Pd=per(cs[i]['X'],cs[k]['X'])
                if len(Pd)<8: continue
                fam={f:float(np.mean([p.mean() for p in Pp])) for f,Pp in Pd.items()}; fam['macro']=float(np.mean(list(fam.values())))
                P.append((b,cs[i]['x']-cs[k]['x'],fam,{n:cs[i]['R'][n]-cs[k]['R'][n] for n in cs[i]['R']}))
    DX=np.array([p[1] for p in P]); sd=DX.std(0)+1e-9; Bp=np.array([p[0] for p in P]); rg=np.random.default_rng(0)
    def fit(y,ix): Xs=DX[ix]/sd; return np.linalg.solve(Xs.T@Xs+10*np.eye(len(FN)),Xs.T@y[ix])   # standardized price (per SD of bit difference)
    TG={f:np.array([p[2][f] for p in P]) for f in ['macro']+list(FAM)}; RS={n:np.array([p[3][n] for p in P]) for n in P[0][3]}
    cos=lambda a,b:float(a@b/np.linalg.norm(a)/np.linalg.norm(b))
    BS=[]
    for _ in range(300):
        bb=rg.choice(B,len(B)); BS.append(np.concatenate([np.where(Bp==b)[0] for b in bb]))
    allix=np.arange(len(P))
    print(f'== {m}: {len(C)} frontier configs with readings + 8-family rows, {len(P)} within-budget pairs, {len(B)} budgets; standardized prices (per SD of bit difference), sign: + = more bits predicted better')
    print(f"{'':14s} "+' '.join(f'{n:>7s}' for n in FN))
    for n,y in list(TG.items())[:1]+list(RS.items()):
        w=fit(y,allix); w=w/np.abs(w).max()
        print(f'{n:14s} '+' '.join(f'{v:+7.2f}' for v in w))
    print('cosine(reading price, benchmark price) [95% budget bootstrap]; columns = macro and each family')
    print(f"{'':10s} "+' '.join(f'{f[:9]:>16s}' for f in TG))
    for n,y in RS.items():
        out=[]
        for f,t in TG.items():
            c=cos(fit(y,allix),fit(t,allix)); cb=[cos(fit(y,ix),fit(t,ix)) for ix in BS[:150]]; lo,hi=np.percentile(cb,[2.5,97.5])
            out.append(f'{c:+.2f}[{lo:+.2f},{hi:+.2f}]')
        print(f'{n:10s} '+' '.join(f'{o:>16s}' for o in out))
