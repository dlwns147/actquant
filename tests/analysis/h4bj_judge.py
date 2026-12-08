# Registered SR rule (PROJECT 11-14 05:11): at budgets where SR != S0', SR adopted iff it removes >= 1 LOSS of S0' or turns >= 1 ND into WIN
# vs the corrected knapsack, adds no LOSS, and SR - S0' 8-family macro over those budgets is not significantly negative (CI upper >= 0).
import csv,sys,os,numpy as np
exec(open("priceaudit.py").read().split("CF={")[0])
m=sys.argv[1] if len(sys.argv)>1 else 'Llama-3.1-8B-Instruct'; A='save/awq_table/'; H,L='m_helmet50_a100','m_lb16k_a100'; rg=np.random.default_rng(0)
Q=not m.startswith('Llama')
B=['4.168','4.347','4.527','4.706','4.886','5.065','5.245','5.424','5.603','5.783'] if not Q else ['4.548','4.750','4.953','5.155','5.357','5.559','5.762','5.964','6.165','6.368']
S0P=A+f'2611030000_{m}_{TAG}_p2sel_moo4_keep'; SRP=A+f'2611162100_{m}_{TAG}_h4bj'
FIN=A+f'2611101700_{m}_{TAG}_finals'; KN=A+f'2610150100_{m}_{TAG}_mckpfp16keep'
# 11-14 08:1x: S0' (lowest measured J = plan candidate 0) is the rule's reference; Llama's deployed final (p2sel) differs from it at
# 4.886 / 5.065 / 5.424 / 5.603 -> those S0' rows are measured in the s0prime pool
S0X=A+f'2611140800_{m}_{TAG}_s0prime'; S0XB={r['budget']:int(r['idx']) for r in csv.DictReader(open(S0X+'/archs.csv'))} if os.path.isdir(S0X) else {}
knap=lambda i: load(FIN,H,L,2*i+1) if Q else load(KN,H,L,i)
def per(a,b): return {f:[np.array([a[t][k]-b[t][k] for k in sorted(set(a[t])&set(b[t]))]) for t in ts] for f,ts in FAM.items() if all(t in a and t in b for t in ts)}
def mac(P,idx=None): return np.mean([np.mean([(p if idx is None else p[idx[f][j]]).mean() for j,p in enumerate(Pp)]) for f,Pp in P.items()])
def verdict(a,b):
    P=per(a,b)
    if len(P)<8: return None,None
    bad=any(np.percentile([np.mean([p[rg.integers(len(p),size=len(p))].mean() for p in Pp]) for _ in range(500)],97.5)<0 for Pp in P.values())
    bs=[mac(P,{f:[rg.integers(len(p),size=len(p)) for p in Pp] for f,Pp in P.items()}) for _ in range(500)]; lo,hi=np.percentile(bs,[2.5,97.5])
    return ('WIN' if (not bad and lo>0) else 'LOSS' if (bad and hi<0) else 'ND'), mac(P)
rows=list(csv.DictReader(open(SRP+'/archs.csv'))); rem=add=up=0; diffs=[]; complete=True
for r in rows:
    b=r['budget']; i=B.index(b); s0=load(S0X,H,L,S0XB[b]) if b in S0XB else load(S0P,H,L,i); sr=load(SRP,H,L,int(r['idx'])); kn=knap(i)
    v0,m0=verdict(s0,kn); v1,m1=verdict(sr,kn)
    if v1 is None or v0 is None: print(b,'incomplete', len(per(sr,kn))); complete=False; continue
    rem+=(v0=='LOSS' and v1!='LOSS'); up+=(v0=='ND' and v1=='WIN'); add+=(v1=='LOSS' and v0!='LOSS'); diffs.append(per(sr,s0))
    fam=' '.join(f"{f} {np.mean([p.mean() for p in Pp]):+.1f}" for f,Pp in per(sr,s0).items())
    print(f'{b}: S0 vs knap {v0} {m0:+.2f} | SR vs knap {v1} {m1:+.2f} | SR - S0 by family: {fam}')
if diffs and complete:
    e=np.mean([mac(P) for P in diffs]); bs=[np.mean([mac(P,{f:[rg.integers(len(p),size=len(p)) for p in Pp] for f,Pp in P.items()}) for P in diffs]) for _ in range(500)]
    lo,hi=np.percentile(bs,[2.5,97.5]); ok=(rem+up)>=1 and add==0 and hi>=0
    print(f'removed LOSS {rem}, ND->WIN {up}, added LOSS {add}; SR - S0 macro {e:+.2f} [{lo:+.2f}, {hi:+.2f}] -> {"H4bJ PASS (this model)" if ok else "H4bJ NOT PASS"}')
