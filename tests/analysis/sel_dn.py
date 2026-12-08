# REGISTERED 11-21 15:4x: end-to-end selection by the HELMET noise-power map D_n. Per model x budget: the 50 lowest-J archive configs in the memory box
# (|M - M_S0| <= 0.02 GiB at 16K, as basins.py), pick argmin D_n; write archs.csv for benchmarking (HELMET 50 @16K + LongBench 16K = 8-family verdict).
import os,sys,json,csv,types,numpy as np
import scipy.stats; sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0,'.')
from utils.func import get_net_info
exec(open('tests/analysis/approach1n.py').read().split("for m in ['Qwen3-8B'")[0])
out={}
for m,cf_ in [('Qwen3-8B','qwen3'),('Llama-3.1-8B-Instruct','llama')]:
    cfg=json.load(open(f'config/{cf_}.json'))[m]; mem=lambda a: get_net_info(a,cfg,{'w':128,'k':128,'v':128},n_token=16384,residual_length=128,attn_sink=8)['memory']/2**30
    AD=f'save/awq_table/2611210130_{m}_{T}_axisalone'; AA=list(csv.DictReader(open(AD+'/archs.csv'))); globals()['FAM']=HFAM; F=fam(load(AD,0,'m_helmet50_32768_h200'))
    DMG={r['who']:np.mean([F[f]-v for f,v in fam(load(AD,int(r['idx']),'m_helmet50_32768_h200')).items()]) for r in AA[1:]}
    if os.environ.get('COMBINED'):   # 11-21 registered: predicted 8-family macro = mean of the HELMET-map and LongBench-map damages (each predicts its own 4 families)
        LBF={'Single-doc QA':['qasper'],'Few-shot':['trec','triviaqa','samsum'],'Summarization':['qmsum','multi_news'],'Code':['lcc','repobench-p']}
        md='m_lb16k_h200' if m.startswith('Qwen') else 'm_lb16k_pro'
        def lbl(i):
            o={}
            for ts in LBF.values():
                for tt in ts:
                    f=f'{AD}/{md}/longbench_{i}/pred/{tt}.jsonl'
                    if os.path.exists(f): o[tt]={x['input_sha256']:100*float(x['score']) for x in map(json.loads,open(f))}
            return o
        fl=lambda x:{f:np.mean([np.mean(list(x[tt].values())) for tt in ts]) for f,ts in LBF.items() if all(tt in x for tt in ts)}
        FL=fl(lbl(0)); DL={r['who']:np.mean([FL[f]-v for f,v in fl(lbl(int(r['idx']))).items()]) for r in AA[1:]}
        Dn=lambda a: 0.5*sum(DMG[k]*v for k,v in cells_n(a).items())+0.5*sum(DL[k]*v for k,v in cells_n(a).items())
    else:
        Dn=lambda a: sum(DMG[k]*v for k,v in cells_n(a).items())
    A=json.load(open(f'save/awq_table/bo3/{m}_eps_moo4_keep/iter_200.stats'))['archive']; M=np.array([mem(e[0]) for e in A])
    S0=list(csv.DictReader(open(f'save/awq_table/2611030000_{m}_{T}_p2sel_moo4_keep/archs.csv')))
    rows=[]
    for i in range(10):
        s=json.loads(S0[i]['arch_json']); ms=mem(s); box=sorted([j for j in np.where((M<=ms+1e-6)&(M>=ms-0.02))[0]],key=lambda j:A[j][1])[:50]   # never more memory than our pick
        pick=min(box,key=lambda j:Dn(A[j][0])); same=json.dumps(A[pick][0],sort_keys=True)==json.dumps(s,sort_keys=True)
        rows.append(dict(budget=S0[i]['budget'],arch=A[pick][0],jrank=box.index(pick)+1,J=A[pick][1],Dn=Dn(A[pick][0]),Dn_S0=Dn(s),mem=M[pick],same=same))
        print(f"{m[:5]} {S0[i]['budget']} S0 mem {ms:.3f} pick J-rank {box.index(pick)+1:2d} J {A[pick][1]:.4f} D_n {Dn(A[pick][0]):.2f} (S0 {Dn(s):.2f}) mem {M[pick]:.3f} same-as-S0 {same}")
    d=f'save/awq_table/2611211600_{m}_{T}_dnpick' if not os.environ.get('COMBINED') else f'save/awq_table/2611211930_{m}_{T}_dn8pick'; os.makedirs(d,exist_ok=True)
    with open(d+'/archs.csv','w',newline='') as f:
        w=csv.writer(f); w.writerow(['idx','arch_json','budget','jrank','J','Dn','memory_gib'])
        for i,r in enumerate(rows): w.writerow([i,json.dumps(r['arch']),r['budget'],r['jrank'],r['J'],r['Dn'],r['mem']])
    print(d)
