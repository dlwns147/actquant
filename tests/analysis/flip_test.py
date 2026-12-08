import glob,csv,json,sys,numpy as np
from scipy.stats import spearmanr, norm
exec(open('/home1/leesangjun/SJ/actquant/search/tests/analysis/h12_judge.py').read().split('for m,res in HP.items()')[0])
SH={'Qwen3-8B':'qwen3','Llama-3.1-8B-Instruct':'llama'}
FAMOF={'qasper':'Single-doc QA','trec':'Few-shot','triviaqa':'Few-shot','samsum':'Few-shot','qmsum':'Summarization','lcc':'Code','json_kv':'Recall','kilt_nq':'RAG','msmarco_rerank_psg':'Re-rank','icl_trec_coarse':'ICL','icl_banking77':'ICL'}
def gt(a):   # bit x param mass per (group, third)
    w=a['q']['w']; L=len(w['mlp.up_proj']); out={}
    for g in ('attn','mlp'):
        for t,rng in enumerate([range(0,L//3),range(L//3,2*L//3),range(2*L//3,L)]):
            out[f'{g}_{"EML"[t]}']=sum(N[k]*w[k][l] for k in w if (('self_attn' in k)==(g=='attn')) for l in rng)
    for kv in ('k','v'): out[kv.upper()]=sum(x[0] for x in a['q'][kv])
    return out
for m in ['Qwen3-8B','Llama-3.1-8B-Instruct']:
    cfg=json.load(open(f'config/{SH[m]}.json'))[m]; N={k:v[0]*v[1]/1e6 for k,v in cfg['linear_shape'].items()}
    R={}
    for f in glob.glob(f'save/awq_table/2611191600_axprice/{m}/shard*.jsonl'):
        for x in map(json.loads,open(f)): R[x['id']]={(r['task'],str(r['key'])):r for r in x['rows']}
    RJ={}
    for f in glob.glob(f'save/awq_table/2611191600_axpriceJ/{m}/shard*.jsonl'):
        for x in map(json.loads,open(f)): RJ[x['id']]=float(np.log(np.mean(x['J'])))
    plan={c['id']:c['arch'] for c in json.load(open(f'../twin/axprice_plan_{m}.json'))['configs']}
    S=glob.glob(f'save/awq_table/2611182100_{m}_{TAG}_sens')[0]; SR=list(csv.DictReader(open(S+'/archs.csv')))
    S0P=glob.glob(f'save/awq_table/2611030000_{m}_{TAG}_p2sel_moo4_keep')[0]
    preds=[];predJ=[];meas=[];fam_rows=[]
    for b in sorted({k.split(':')[1] for k in R if k.startswith('S0:')},key=float):
        s0=R[f'S0:{b}']; g0=gt(plan[f'S0:{b}'])
        # per family z-scale and phi weights
        fams={}
        for k,r in s0.items():
            fams.setdefault(FAMOF[k[0]],[]).append(k)
        price={};priceJ={};DM={}
        for ax in ['attn_E','attn_M','attn_L','mlp_E','mlp_M','mlp_L','K','V']:
            cid=f'dn:{b}:{ax}'
            if cid not in R: continue
            dg=gt(plan[cid])[ax]-g0[ax]
            if dg==0: continue
            pe={}
            for fe,ks in fams.items():
                m0=np.array([s0[k]['mg'][0] for k in ks]); sd=m0.std()+1e-6; z=m0/sd
                dm=np.array([R[cid][k]['mg'][0]-s0[k]['mg'][0] for k in ks])/sd
                pe[fe]=float(np.mean(norm.pdf(z)*dm))/dg
            price[ax]=pe; priceJ[ax]=(RJ[cid]-RJ[f'S0:{b}'])/dg; DM[ax]={k:(R[cid][k]['mg'][0]-s0[k]['mg'][0])/dg for k in s0}
        if False: print('==',m,b,'per-family price (z-units per unit bit-mass x1e3; >0 = more bits helps):')
        for ax,pe in ([] if True else price.items()): print(f'  {ax:7s} '+' '.join(f'{fe[:6]} {-1e3*v:+6.2f}' for fe,v in pe.items())+f' | J {-1e3*priceJ[ax]:+6.3f}')
        s0p=int([r for r in SR if r['budget']==b][0]['s0_idx']); ref=load(S0P,H,L,s0p)
        for r in [r for r in SR if r['budget']==b]:
            x=load(S,H,L,int(r['idx'])); Pd=per(x,ref)
            if len(Pd)<8: continue
            d=gt(json.loads(r['arch_json'])); dd={ax:d[ax]-g0[ax] for ax in price}
            fam_eff={f:np.mean([p.mean() for p in Pp]) for f,Pp in Pd.items()}
            preds.append(np.mean([np.mean([float((s0[k]['mg'][0]+sum(DM[ax][k]*dd[ax] for ax in DM))<0)-float(s0[k]['mg'][0]<0) for k in ks]) for fe,ks in fams.items()])*-1); predJ.append(sum(priceJ[ax]*dd[ax] for ax in price)); meas.append(np.mean(list(fam_eff.values())))
    print(m,'moves',len(meas),'Spearman(predicted, measured macro): 4b price',round(spearmanr(preds,meas)[0],2),'| J price',round(spearmanr([-v for v in predJ],meas)[0],2))
