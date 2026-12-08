# DS v2 frontier gate (registered 11-20 18:3x): over the 46 sensitivity moves, does DS rank middle-third attention-up moves better than late-third attention-up and MLP-up moves (memory-neutral delta, as the frontier map), on both models
import glob,csv,sys,json,numpy as np
from scipy.stats import spearmanr
exec(open('/home1/leesangjun/SJ/actquant/search/tests/analysis/h12_judge.py').read().split('for m,res in HP.items()')[0])
SUBS=['all','qa_gov','summ_gov','code_gov','_4096','_16384']
def ds(x,sub):
    v=[]
    for r in x['rows']:
        if r['fam']!='SELF' or (sub!='all' and sub not in r['task']): continue
        pos=[k for k,p in enumerate(r['p1']) if p<0.95]
        if pos: v.append(r['gap'][pos[0]]>1e-6)
    return float(np.mean(v)) if v else np.nan
for m in sys.argv[1:]:
    RD={}
    for f in glob.glob(f'save/awq_table/2611201800_dsread/{m}/shard*.jsonl'):
        for x in map(json.loads,open(f)): RD[x['id']]=x
    RJ={}
    for f in glob.glob(f'save/awq_table/2611182100_sensJ/{m}/shard*.jsonl'):
        for x in map(json.loads,open(f)): RJ[x['id']]=x
    S0P=glob.glob(f'save/awq_table/2611030000_{m}_{TAG}_p2sel_moo4_keep')[0]; P=glob.glob(f'save/awq_table/2611182100_{m}_{TAG}_sens')[0]
    R=list(csv.DictReader(open(P+'/archs.csv'))); rows=[]
    for b in sorted({r['budget'] for r in R},key=float):
        if f'S0:{b}' not in RD: continue
        s0=load(S0P,H,L,int([r for r in R if r['budget']==b][0]['s0_idx']))
        for r in [r for r in R if r['budget']==b]:
            i=f"sens:{b}:{r['move']}"
            if i not in RD: continue
            x=load(P,H,L,int(r['idx'])); Pd=per(x,s0)
            mac_=float(np.mean([np.mean([p.mean() for p in Pp]) for Pp in Pd.values()])) if len(Pd)==8 else np.nan
            d={s:ds(RD[i],s)-ds(RD[f'S0:{b}'],s) for s in SUBS}
            dJ=np.log(np.mean(RJ[i]['J']))-np.log(np.mean(RJ[f'S0:{b}']['J'])) if i in RJ and f'S0:{b}' in RJ else np.nan
            rows.append(dict(b=b,mv=r['move'],dm=float(r['dmem_gib']),mac=mac_,d=d,J=dJ))
    print('==',m,len(rows),'moves with DS')
    grp=lambda mv:'attnM' if mv=='attn_up_M' else 'attnL' if mv=='attn_up_L' else 'mlp' if mv.startswith('mlp_up') else None
    for s in SUBS+['J']:
        g={}
        for x in rows:
            k=grp(x['mv'])
            if k: g.setdefault(k,[]).append((x['J'] if s=='J' else x['d'][s]))
        mn={k:np.nanmean(v) for k,v in g.items()}
        gate=mn.get('attnM',np.nan)<mn.get('attnL',np.nan) and mn.get('attnM',np.nan)<mn.get('mlp',np.nan)
        ok=[x for x in rows if not np.isnan(x['mac'])]
        yv=[(x['J'] if s=='J' else x['d'][s]) for x in ok]; rho=spearmanr([-v for v in yv],[x['mac'] for x in ok])[0]
        neu={x['b']+x['mv']:(x['J'] if s=='J' else x['d'][s]) for x in rows if x['mv'] in('mlp2attn_M','mlp2attn_L')}
        print(f"{s:8s} memory-neutral delta: attn_up_M {mn.get('attnM',np.nan):+.3f} (n{len(g.get('attnM',[]))})  attn_up_L {mn.get('attnL',np.nan):+.3f}  mlp_up {mn.get('mlp',np.nan):+.3f} -> gate {'PASS' if gate else 'FAIL'} | rho(-d, macro bench effect) {rho:+.2f} n{len(ok)} | neutral "+' '.join(f'{k} {v:+.3f}' for k,v in sorted(neu.items())))
    print('macro bench effect memory-neutral delta: '+' '.join(f"{k} {np.nanmean([x['mac'] for x in rows if grp(x['mv'])==k]):+.2f}" for k in ['attnM','attnL','mlp']))
    # C_ds = z(ln J) + z(DS): z over the moves + picks of this model (sensJ readings exist only there)
    ids=[i for i in RD if i in RJ]; jv=np.array([np.log(np.mean(RJ[i]['J'])) for i in ids]); dv=np.array([ds(RD[i],'all') for i in ids])
    sj,sd=jv.std(),dv.std(); g={}
    for x in rows:
        k=grp(x['mv'])
        if k: g.setdefault(k,[]).append(x['J']/sj+x['d']['all']/sd)
    mn={k:np.mean(v) for k,v in g.items()}; ok=[x for x in rows if not np.isnan(x['mac'])]
    print(f"C_ds     delta: attn_up_M {mn['attnM']:+.3f} attn_up_L {mn['attnL']:+.3f} mlp_up {mn['mlp']:+.3f} -> gate {'PASS' if mn['attnM']<min(mn['attnL'],mn['mlp']) else 'FAIL'} | rho(-d, macro) {spearmanr([-(x['J']/sj+x['d']['all']/sd) for x in ok],[x['mac'] for x in ok])[0]:+.2f}")
