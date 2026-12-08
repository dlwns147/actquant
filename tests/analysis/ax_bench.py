# REGISTERED 11-21 01:3x + 03:3x: axis-alone configs on HELMET 32K vs the readings of the SAME configs (ax32 route mode), per cell and per GiB saved.
import os,sys,json,csv,glob,types,numpy as np
from scipy.stats import spearmanr
import scipy.stats; sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0,'.')
from utils.func import get_net_info
os.chdir('/home1/leesangjun/SJ/actquant/search'); T='awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; rg=np.random.default_rng(0)
FAM={'Recall':['json_kv'],'RAG':['kilt_nq','kilt_triviaqa','kilt_hotpotqa','kilt_popqa'],'Re-rank':['msmarco_rerank_psg'],'ICL':['icl_trec_coarse','icl_trec_fine','icl_banking77','icl_clinic150']}
def load(D,idx):
    o={}
    for ts in FAM.values():
        for t in ts:
            f=f'{D}/m_helmet50_32768_h200/helmet_{idx}_len32768/{t}.jsonl'
            if not os.path.exists(f): continue
            R=[json.loads(l) for l in open(f)]
            if R and all('score' in x for x in R): o[t]={x['input_sha256']:100*float(x['score'])/(100 if t=='msmarco_rerank_psg' and float(x['score'])>1 else 1) for x in R}
    return o
def fam(x): return {f:np.mean([np.mean(list(x[t].values())) for t in ts]) for f,ts in FAM.items() if all(t in x for t in ts)}
def stats(x):
    nl=len(x['LG'][0]); out={'J':float(np.mean(x['J']))}
    for nm,(num,den,lay) in {'Edec':(7,8,range(0,2*nl//3)),'Fdec':(6,8,range(nl)),'noise':(0,5,range(nl)),'Fexp':(9,5,range(nl))}.items():
        a=b=0.0
        for d in x['LG']:
            for l in lay:
                if d[l] is None: continue
                s=np.array(d[l]); a+=s[num].sum(); b+=s[den].sum()
        out[nm]=a/max(b,1e-9)
    return out
for m,cf_ in [('Qwen3-8B','qwen3'),('Llama-3.1-8B-Instruct','llama')]:
    cfg=json.load(open(f'config/{cf_}.json'))[m]; mem=lambda a: get_net_info(a,cfg,{'w':128,'k':128,'v':128},n_token=32768,residual_length=128,attn_sink=8)['memory']/2**30
    D=f'save/awq_table/2611210130_{m}_{T}_axisalone'; A=list(csv.DictReader(open(D+'/archs.csv')))
    R={}
    for f in glob.glob(f'save/awq_table/2611210100_axis32/{m}/L32768/shard*.jsonl'):
        for x in map(json.loads,open(f)): R[x['id']]=x
    H={r['who']:load(D,int(r['idx'])) for r in A}; F=fam(H['FP16']); mF=mem(json.loads(A[0]['arch_json'])); SF=stats(R['FP16'])
    cells=[]
    for r in A[1:]:
        h=fam(H[r['who']])
        if len(h)<4 or r['who'] not in R: continue
        dm=mF-mem(json.loads(r['arch_json'])); s=stats(R[r['who']])
        cells.append(dict(c=r['who'],dmac=np.mean([F[f]-h[f] for f in FAM]),drec=F['Recall']-h['Recall'],gib=dm,**{k:s[k]-SF[k] for k in SF}))
    print(f'== {m}: {len(cells)} / 21 cells with HELMET 32K; FP16 HELMET macro {np.mean(list(F.values())):.1f}')
    if len(cells)<21 and "--partial" not in sys.argv: print("   (incomplete)"); continue
    for c in sorted(cells,key=lambda c:-c['dmac']/max(c['gib'],1e-9)): print(f"   {c['c']:10s} macro dmg {c['dmac']:+6.1f} recall {c['drec']:+6.1f}  GiB saved {c['gib']:.3f}  per GiB {c['dmac']/max(c['gib'],1e-9):+7.1f}  dJ {c['J']:+.4f} dEdec {c['Edec']:+.3f}")
    for k in ['J','noise','Fdec','Edec','Fexp']:
        r1=spearmanr([c[k] for c in cells],[c['dmac'] for c in cells])[0]; r2=spearmanr([c[k]/max(c['gib'],1e-9) for c in cells],[c['dmac']/max(c['gib'],1e-9) for c in cells])[0]
        print(f'   {k:6s} Spearman with HELMET damage: per cell {r1:+.2f}, per GiB {r2:+.2f}')
    g=lambda nm:[c for c in cells if c['c']==nm][0]; pg=lambda c,key='dmac': c[key]/max(c['gib'],1e-9)
    p1=all(pg(g(f'qk2_{t}'))>pg(g(f'mlp2_{t}')) for t in 'EM'); p2=np.mean([pg(g(f'kc2_{t}'),'drec')>pg(g(f'vc2_{t}'),'drec') for t in 'EML'])
    p3=all(pg(g(f'{a}2_L'))<=min(pg(g(f'{a}2_E')),pg(g(f'{a}2_M'))) for a in ('qk','vo'))
    print(f'   P1 qk > mlp per GiB in early and middle: {p1} | P2 K cache > V cache on recall per GiB in {p2*3:.0f} / 3 thirds | P3 late third cheapest for qk and vo: {p3}')
