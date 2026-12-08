# registered 8-family verdict (WIN / LOSS / ND) for the Qwen3 H4b-J picks vs the corrected knapsack, next to the current pick S0
import os,sys,io,contextlib,csv,glob,numpy as np
os.chdir('/home1/leesangjun/SJ/actquant/search'); sys.path.insert(0,'/home1/leesangjun/SJ/actquant/twin')
with contextlib.redirect_stdout(io.StringIO()): from keepfix import FAM, load
m='Qwen3-8B'; TAG='awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; H,L='m_helmet50_a100','m_lb16k_a100'; rg=np.random.default_rng(0)
B=['4.548','4.750','4.953','5.155','5.357','5.559','5.762','5.964','6.165','6.368']
S0P=glob.glob(f'save/awq_table/2611030000_{m}_{TAG}_p2sel_moo4_keep')[0]; FIN=glob.glob(f'save/awq_table/2611101700_{m}_{TAG}_finals')[0]; HP=glob.glob(f'save/awq_table/2611162100_{m}_{TAG}_h4bj')[0]
def per(a,b): return {f:[np.array([a[t][k]-b[t][k] for k in sorted(set(a[t])&set(b[t]))]) for t in ts] for f,ts in FAM.items() if all(t in a and t in b for t in ts)}
def mac(P,idx=None): return np.mean([np.mean([(p if idx is None else p[idx[f][j]]).mean() for j,p in enumerate(Pp)]) for f,Pp in P.items()])
def verdict(a,b):
    P=per(a,b)
    if len(P)<8: return None,None,len(P)
    bad=any(np.percentile([np.mean([p[rg.integers(len(p),size=len(p))].mean() for p in Pp]) for _ in range(500)],97.5)<0 for Pp in P.values())
    bs=[mac(P,{f:[rg.integers(len(p),size=len(p)) for p in Pp] for f,Pp in P.items()}) for _ in range(500)]; lo,hi=np.percentile(bs,[2.5,97.5])
    return ('WIN' if (not bad and lo>0) else 'LOSS' if (bad and hi<0) else 'ND'), f'{mac(P):+.2f} [{lo:+.2f},{hi:+.2f}]', 8
for r in csv.DictReader(open(HP+'/archs.csv')):
    b=r['budget']; i=B.index(b); kn=load(FIN,H,L,2*i+1); s0=load(S0P,H,L,i); x=load(HP,H,L,int(r['idx']))
    v0=verdict(s0,kn); v1=verdict(x,kn)
    print(b, 'S0 vs knap', v0[0], v0[1], '| H4bJ vs knap', v1[0] if v1[0] else f'incomplete ({v1[2]} fam)', v1[1] or '')
