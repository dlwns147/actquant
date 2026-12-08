# REGISTERED 11-21 21:0x: axis-alone configs on LongGenBench lgb:30 - accuracy damage and loop rate per cell, per GiB; prediction: MLP cells > K-cache and q/k cells per GiB
import os,sys,json,csv,glob,types,collections,numpy as np
import scipy.stats; sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0,'.')
from utils.func import get_net_info
T='awq_kivi_think_w234k234v234_g128r128_sk8_t16384'
def rep(text,n=20):
    w=text.split()
    if len(w)<2*n: return 0.0
    g=[' '.join(w[i:i+n]) for i in range(len(w)-n)]; c=collections.Counter(g); return sum(v-1 for v in c.values() if v>1)/len(g)
for m,cf_ in [('Qwen3-8B','qwen3'),('Llama-3.1-8B-Instruct','llama')]:
    if len(sys.argv)>1 and sys.argv[1] not in m: continue
    cfg=json.load(open(f'config/{cf_}.json'))[m]; mem=lambda a: get_net_info(a,cfg,{'w':128,'k':128,'v':128},n_token=16384,residual_length=128,attn_sink=8)['memory']/2**30
    D=f'save/awq_table/2611210130_{m}_{T}_axisalone'; A=list(csv.DictReader(open(D+'/archs.csv')))
    md=[x for x in ('m_lgb_h200','m_lgb_pro') if glob.glob(f'{D}/{x}/longgen_*/*.jsonl')]
    def rows(i):
        for x in md:
            f=glob.glob(f'{D}/{x}/longgen_{i}/lgb_30*.jsonl')
            if f: return [json.loads(l) for l in open(f[0])]
        return None
    F=rows(0)
    if not F: print(m,'no FP16 row'); continue
    fa=np.mean([r['score'] for r in F]); mf=mem(json.loads(A[0]['arch_json']))
    loop=lambda R: np.mean([r['truncated'] and rep(' '.join(r['output']) if isinstance(r['output'],list) else r['output'])>0.5 for r in R])
    print(f'== {m}: FP16 lgb accuracy {100*fa:.1f} loops {100*loop(F):.0f} %; cells done {sum(rows(int(r["idx"])) is not None for r in A[1:])} / 21')
    out=[]
    for r in A[1:]:
        R=rows(int(r['idx']))
        if R is None: continue
        g=mf-mem(json.loads(r['arch_json'])); d=100*(fa-np.mean([x['score'] for x in R]))
        out.append((r['who'],d,100*loop(R),g,d/g))
    for c in sorted(out,key=lambda c:-c[4]): print(f'   {c[0]:9s} acc damage {c[1]:+6.1f}  loops {c[2]:4.0f} %  GiB {c[3]:.3f}  per GiB {c[4]:+7.1f}')
    per={c[0]:c[4] for c in out}
    grp=lambda p: [per[k] for k in per if k.startswith(p)]
    if all(grp(p) for p in ('mlp2','kc2','qk2')):
        print(f"   mean per GiB: MLP {np.mean(grp('mlp2')):+.1f} | K cache {np.mean(grp('kc2')):+.1f} | q/k {np.mean(grp('qk2')):+.1f} -> prediction MLP > K and MLP > q/k: {np.mean(grp('mlp2'))>max(np.mean(grp('kc2')),np.mean(grp('qk2')))}")
