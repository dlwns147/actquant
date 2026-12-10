"""Phase-A-only (fp, kv4, kv3, kv2 x 200) tables from results/per_unit_A200.jsonl + raw rows -> results/phaseA_tables.md"""
import json, collections, random, statistics as st
R='/SSD/actquant_rloop/E-0090/raw'; A=['fp','kv4','kv3','kv2']
M=collections.defaultdict(dict); BY={}
for l in open('results/per_unit_A200.jsonl'):
    d=json.loads(l); M[(d['group'],d['metric'])][d['unit']]=d['value']; BY[d['unit']]=d['by']
U=sorted(BY); out=[]
def g(a,m,u): return M[(a,m)][u]
def boot(x,n=4000):
    rr=random.Random(7); k=len(x); s=sorted(sum(x[rr.randrange(k)] for _ in range(k))/k for _ in range(n)); return s[int(.025*n)],s[int(.975*n)]
def sign(b,c):
    from math import comb
    n=b+c
    if n==0: return 1.0
    k=min(b,c); return min(1.0,2*sum(comb(n,i) for i in range(k+1))/2**n)
# arm table
mem={'fp':32.0,'kv4':10.02,'kv3':8.03,'kv2':6.03}
out.append('# E-0090 phase A (no-rotation hybrid KV reference), 200 items, cap 32K, capped = 0. Payload KiB/token is the formula value (not a measured peak).\n')
out.append('| arm | n | acc | finish | cap 32K | acc given finish (post-treatment) | tokens mean / median | KV KiB/token | wrong answer | cap_or_open (no answer) |\n|---|---|---|---|---|---|---|---|---|---|')
for a in A:
    acc=[g(a,'acc',u) for u in U]; fin=[g(a,'finish',u) for u in U]; cap=[g(a,'cap32k',u) for u in U]; tk=[g(a,'tokens',u) for u in U]
    nf=sum(fin); wr=sum(1 for u in U if g(a,'finish',u)==1 and g(a,'acc',u)==0)
    out.append(f'| {a} | {len(U)} | {100*sum(acc)/len(U):.1f} | {100*sum(fin)/len(U):.1f} | {100*sum(cap)/len(U):.1f}% | {100*sum(acc)/max(1,nf):.1f} ({nf}) | {st.mean(tk):.0f} / {st.median(tk):.0f} | {mem[a]} | {wr} | {len(U)-nf} |')
out.append('\n## Paired differences in accuracy (row - column, points; bootstrap 95%; row-only/col-only; two-sided sign test)\n\n| row | vs | diff [CI] | b/c | p |\n|---|---|---|---|---|')
for i,a in enumerate(A):
    for b in A[:i]:
        d=[g(a,'acc',u)-g(b,'acc',u) for u in U]; lo,hi=boot(d); r=sum(x>0 for x in d); c=sum(x<0 for x in d)
        out.append(f'| {a} | {b} | {100*sum(d)/len(d):+.1f} [{100*lo:+.1f}, {100*hi:+.1f}] | {r}/{c} | {sign(r,c):.3g} |')
out.append('\n## Failure split by level (acc / finish / cap32K / no-answer-uncapped; n)\n\n| level | n | '+' | '.join(A)+' |\n|---|---|'+'---|'*4)
for lv in sorted({BY[u]['level'] for u in U}):
    V=[u for u in U if BY[u]['level']==lv]; row=[]
    for a in A:
        f=lambda m: 100*sum(g(a,m,u) for u in V)/len(V)
        row.append(f"{f('acc'):.0f} / {f('finish'):.0f} / {f('cap32k'):.0f}% / {100*sum(1 for u in V if g(a,'finish',u)==0 and g(a,'cap32k',u)==0)/len(V):.0f}%")
    out.append(f'| {lv} | {len(V)} | '+' | '.join(row)+' |')
out.append('\n## By output-length bin (generated tokens; acc / finish; n) — bins by the arm\'s own length; capped rows fall in the last bin\n\n| bin | '+' | '.join(A)+' |\n|---|'+'---|'*4)
bins=[(0,4000),(4000,8000),(8000,16000),(16000,32768),(32768,10**9)]
for lo,hi in bins:
    row=[]
    for a in A:
        V=[u for u in U if lo<=g(a,'tokens',u)<hi]
        row.append(f"{100*sum(g(a,'acc',u) for u in V)/len(V):.0f} / {100*sum(g(a,'finish',u) for u in V)/len(V):.0f} (n {len(V)})" if V else '- (n 0)')
    out.append(f'| {lo}-{hi if hi<10**9 else "cap"} | '+' | '.join(row)+' |')
out.append('\n## Per subject (acc, n)\n\n| subject | '+' | '.join(A)+' |\n|---|'+'---|'*4)
for s in sorted({BY[u]['subject'] for u in U}):
    V=[u for u in U if BY[u]['subject']==s]
    out.append(f'| {s} | '+' | '.join(f"{100*sum(g(a,'acc',u) for u in V)/len(V):.1f} (n {len(V)})" for a in A)+' |')
# examples where arms disagree
raw={}
for a in A:
    for s in range(4):
        for l in open(f'{R}/{a}_s{s}.jsonl'):
            r=json.loads(l); raw[(a,r['id'])]=r
out.append('\n## Examples where arms disagree (3 per arm: the arm wrong/capped while fp correct, or the arm right while another quantized arm fails); tail 250 chars; median margin, mean log-prob from the raw rows\n')
rr=random.Random(3)
def sig(r):
    m=sorted(r['margins']); return f"{len(r['gen_ids'])} tokens, median margin {m[len(m)//2]:.2f}, mean lp {sum(r['lps'])/len(r['lps']):.2f}"
for a in A:
    if a=='fp': c=[u for u in U if g('fp','acc',u)==1 and all(g(b,'acc',u)==0 for b in A[1:])]; c2=[u for u in U if g('fp','acc',u)==0 and any(g(b,'acc',u)==1 for b in A[1:])]
    else: c=[u for u in U if g('fp','acc',u)==1 and g(a,'acc',u)==0]; c2=[u for u in U if g(a,'acc',u)==1 and any(g(b,'acc',u)==0 for b in A if b!=a)]
    pick=rr.sample(c,min(2,len(c)))+rr.sample(c2,min(1,len(c2)))
    for u in pick:
        r=raw[(a,u)]; tag='arm wrong/capped, fp correct' if u in c else 'arm correct, another arm fails'
        out.append(f"- **{a}** {u} ({BY[u]['level']}) [{tag}] acc {g(a,'acc',u)} finish {g(a,'finish',u)} · {sig(r)} · all arms acc: "+', '.join(f"{b}={g(b,'acc',u)}" for b in A)+f"\n  - tail: {r['text'][-250:]!r}")
open('results/phaseA_tables.md','w').write('\n'.join(out)+'\n')
