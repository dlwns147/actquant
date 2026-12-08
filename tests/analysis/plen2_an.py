# REGISTERED 11-20 13:2x decisive-row mechanism
import json,glob,sys,numpy as np
from scipy.stats import spearmanr
exec(open('/home1/leesangjun/SJ/actquant/search/tests/analysis/hlen_an.py').read().split('for m,KN,kf,Ls in')[0])
def rd(m,L):
    o={}
    for f in glob.glob(f'save/awq_table/2611201330_plen2/{m}/L{L}/shard*.jsonl'):
        for x in map(json.loads,open(f)): o[x['id']]=x
    return o
def st(x,layers,num,den):
    a=b=0.0
    for d in x['LG']:
        for l in layers:
            if d[l] is None: continue
            s=np.array(d[l]); a+=s[num].sum(); b+=s[den].sum()
    return a/max(b,1e-9)
for m,KN,kf in [('Qwen3-8B',f'2611101700_Qwen3-8B_{T}_finals',lambda i:2*i+1),('Llama-3.1-8B-Instruct',f'2610150100_Llama-3.1-8B-Instruct_{T}_mckpfp16keep',lambda i:i)]:
    if len(sys.argv)>1 and m!=sys.argv[1]: continue
    R={L:rd(m,L) for L in (4096,32768)}
    if not R[32768]: continue
    nl=len(R[32768]['FP16']['LG'][0]); EM=range(0,2*nl//3); ALL=range(nl)
    OD=f'save/awq_table/2611030000_{m}_{T}_p2sel_moo4_keep'; KD=f'save/awq_table/{KN}'; S0=list(csv.DictReader(open(OD+'/archs.csv'))); B=[S0[i]['budget'] for i in range(10)]
    print(f'== {m}: decisive rows (FP16 far margin > 2) share of rows: '+' '.join(f"{L//1024}K {st(R[L]['FP16'],ALL,8,5):.3f}" for L in R if R[L]))
    rec={}; mac={}
    for i in range(10):
        r=diff(load(OD,'m_helmet50_32768_a100',i,32768),load(KD,'m_helmet50_32768_a100',kf(i),32768)); rec[i]=r[0]['Recall']; mac[i]=r[1]
    print('  budget  erosion/decisive row early+middle 32K: S0  knap  diff | flip/decisive S0 knap | 4K diff | HELMET32K recall macro')
    de=[]
    for i,b in enumerate(B):
        s0,kn=R[32768][f'S0:{b}'],R[32768][f'knap:{b}']
        e0,ek=st(s0,EM,7,8),st(kn,EM,7,8); f0,fk=st(s0,EM,6,8),st(kn,EM,6,8)
        d4=(st(R[4096][f'S0:{b}'],EM,7,8)-st(R[4096][f'knap:{b}'],EM,7,8)) if R[4096] else np.nan
        de.append(e0-ek); print(f'  {b:>6s}  {e0:.3f} {ek:.3f} {e0-ek:+.3f} | {f0:.3f} {fk:.3f} | {d4:+.3f} | {rec[i]:+6.1f} {mac[i]:+6.2f}')
    los=[B.index(b) for b in ('4.750','4.953','5.155','5.762') if b in B]
    if m.startswith('Qwen'): print(f"  (a) S0 erodes more than knap at the 4 losing budgets: {sum(de[i]>0 for i in los)} of {len(los)} (need >= 3)")
    print(f"  (b/c) Spearman((S0-knap) decisive erosion 32K, (ours-knap) HELMET recall 32K) {spearmanr(de,[rec[i] for i in range(10)])[0]:+.2f}; with macro {spearmanr(de,[mac[i] for i in range(10)])[0]:+.2f} (need < 0)")
