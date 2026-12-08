# REGISTERED 11-20 12:3x length mechanism: far-key argmax flips (route logit precision) at 4K / 16K / 32K on PG19
import json,glob,sys,numpy as np
from scipy.stats import spearmanr
exec(open('/home1/leesangjun/SJ/actquant/search/tests/analysis/hlen_an.py').read().split('for m,KN,kf,Ls in')[0])
LS=(4096,16384,32768)
def rd(m,L):
    o={}
    for f in glob.glob(f'save/awq_table/2611201230_plen/{m}/L{L}/shard*.jsonl'):
        for x in map(json.loads,open(f)): o[x['id']]=x
    return o
def stat(x,layers,row):   # per query rate of row (2 flips, 3 margin erosion) over docs x layers x heads
    num=den=0.0
    for d in x['LG']:
        for l in layers:
            if d[l] is None: continue
            a=np.array(d[l]); num+=a[row].sum(); den+=a[5].sum()
    return num/den
for m,KN,kf in [('Qwen3-8B',f'2611101700_Qwen3-8B_{T}_finals',lambda i:2*i+1),('Llama-3.1-8B-Instruct',f'2610150100_Llama-3.1-8B-Instruct_{T}_mckpfp16keep',lambda i:i)]:
    R={L:rd(m,L) for L in LS}; nl=len(R[4096]['FP16']['LG'][0]); th={'E':range(0,nl//3),'M':range(nl//3,2*nl//3),'L':range(2*nl//3,nl),'all':range(nl)}
    OD=f'save/awq_table/2611030000_{m}_{T}_p2sel_moo4_keep'; KD=f'save/awq_table/{KN}'; S0=list(csv.DictReader(open(OD+'/archs.csv')))
    B=[S0[i]['budget'] for i in range(10)]
    print(f'== {m}: far-key argmax flip rate per query (x1e3), S0 median over budgets [FP16 floor]')
    for t in ['E','M','L','all']:
        fl={L:[stat(R[L][f'S0:{b}'],th[t],2) for b in B] for L in LS}; fk={L:[stat(R[L][f'knap:{b}'],th[t],2) for b in B] for L in LS}
        print(f"  {t:3s} S0 "+' '.join(f'{L//1024}K {1e3*np.median(fl[L]):6.2f} [{1e3*stat(R[L]["FP16"],th[t],2):.2f}]' for L in LS)+f" | ratio 32K/4K median {np.median(np.array(fl[32768])/np.maximum(np.array(fl[4096]),1e-9)):.2f} | knap "+' '.join(f'{L//1024}K {1e3*np.median(fk[L]):6.2f}' for L in LS))
    M=th['M']; fs={L:np.array([stat(R[L][f'S0:{b}'],M,2) for b in B]) for L in LS}; fk={L:np.array([stat(R[L][f'knap:{b}'],M,2) for b in B]) for L in LS}
    print(f"  (i) middle-third flip growth 32K/4K: S0 median {np.median(fs[32768]/fs[4096]):.2f}, knapsack {np.median(fk[32768]/fk[4096]):.2f}")
    hm={}
    for i in range(10):
        for L in (16384,32768):
            sub='m_helmet50_a100' if L==16384 else f'm_helmet50_{L}_a100'; r=diff(load(OD,sub,i,L),load(KD,sub,kf(i),L)); hm[i,L]=r
    dmac=np.array([hm[i,32768][1]-hm[i,16384][1] for i in range(10)]); g=(fk[32768]-fs[32768])-(fk[4096]-fs[4096])
    print(f"  (ii) (knap - S0) middle flip growth 4K->32K vs (ours - knap) HELMET macro change 16K->32K: Spearman {spearmanr(g,dmac)[0]:+.2f} (n 10)")
    print('     budget  flipdiff4K flipdiff32K  macro16K macro32K')
    for i in range(10): print(f'     {B[i]:>6s}  {1e3*(fs[4096][i]-fk[4096][i]):+8.2f} {1e3*(fs[32768][i]-fk[32768][i]):+8.2f}   {hm[i,16384][1]:+6.2f} {hm[i,32768][1]:+6.2f}')
    for L in LS:
        dj=np.array([np.log(np.mean(R[L][f'S0:{b}']['J']))-np.log(np.mean(R[L][f'knap:{b}']['J'])) for b in B])
        clr=[i for i in range(10) if hm[i,32768][2][0]>0 or hm[i,32768][2][1]<0]
        agree=np.mean([np.sign(-dj[i])==np.sign(hm[i,32768][1]) for i in clr]) if clr else np.nan
        print(f"  (iii) J at {L//1024}K: ln J(S0) - ln J(knap) median {np.median(dj):+.3f}; sign agreement with clear HELMET 32K budgets {agree:.2f} (n {len(clr)}); all budgets {np.mean([np.sign(-dj[i])==np.sign(hm[i,32768][1]) for i in range(10)]):.2f}")
