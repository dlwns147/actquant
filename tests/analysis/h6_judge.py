# H6 registered 8-family verdict: H6 pick vs knapsack (and current pick S0 vs knapsack), both models
import os,sys,io,contextlib,csv,glob,json,numpy as np
os.chdir('/home1/leesangjun/SJ/actquant/search'); sys.path.insert(0,'/home1/leesangjun/SJ/actquant/twin')
with contextlib.redirect_stdout(io.StringIO()): from keepfix import FAM, load
TAG='awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; H,L='m_helmet50_a100','m_lb16k_a100'; rg=np.random.default_rng(0)
HP=json.load(open('/home1/leesangjun/SJ/actquant/search/tests/analysis/h6_picks.json'))
def per(a,b): return {f:[np.array([a[t][k]-b[t][k] for k in sorted(set(a[t])&set(b[t]))]) for t in ts] for f,ts in FAM.items() if all(t in a and t in b for t in ts)}
def mac(P,idx=None): return np.mean([np.mean([(p if idx is None else p[idx[f][j]]).mean() for j,p in enumerate(Pp)]) for f,Pp in P.items()])
def verdict(a,b):
    P=per(a,b)
    if len(P)<8: return 'INC',f'{len(P)} fam'
    bad=any(np.percentile([np.mean([p[rg.integers(len(p),size=len(p))].mean() for p in Pp]) for _ in range(500)],97.5)<0 for Pp in P.values())
    bs=[mac(P,{f:[rg.integers(len(p),size=len(p)) for p in Pp] for f,Pp in P.items()}) for _ in range(500)]; lo,hi=np.percentile(bs,[2.5,97.5])
    return ('WIN' if (not bad and lo>0) else 'LOSS' if (bad and hi<0) else 'ND'), f'{mac(P):+.2f} [{lo:+.2f},{hi:+.2f}]'
for m,res in HP.items():
    Q=m.startswith('Qwen'); S0P=glob.glob(f'save/awq_table/2611030000_{m}_{TAG}_p2sel_moo4_keep')[0]
    KN=glob.glob(f'save/awq_table/2611101700_{m}_{TAG}_finals')[0] if Q else glob.glob(f'save/awq_table/2610150100_{m}_{TAG}_mckpfp16keep')[0]
    SR=glob.glob(f'save/awq_table/2611140600_{m}_{TAG}_srpick')[0]; NP=glob.glob(f'save/awq_table/2611170300_{m}_{TAG}_h6pick')[0]
    rows={d:{r['budget']:int(r['idx']) for r in csv.DictReader(open(d+'/archs.csv'))} for d in (SR,NP)}
    print('==',m)
    for i,r in enumerate(res):
        b=r['budget']; kn=load(KN,H,L,2*i+1 if Q else i); s0=load(S0P,H,L,i); v0=verdict(s0,kn)
        if r['h6']==r['cur']: x,src=s0,'=cur'
        elif r['h6']==r['srpick']: x,src=load(SR,H,L,rows[SR][b]),'srpool'
        else: x,src=load(NP,H,L,rows[NP][b]),'h6pool'
        v1=verdict(x,kn)
        print(f"{b} cur {v0[0]:4s} {v0[1]:22s} | H6 {r['h6']:9s} {src:6s} {v1[0]:4s} {v1[1]}")
