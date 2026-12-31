"""pick356.py [DIR] (host, numpy; step 356): the table of grid356.py (g356_0..2.jsonl in DIR) beside the old one (g173_0..2.jsonl, no PW, the paper's own codecs), and the choice of 2611.38968 from each.
loss = mean over the 60 windows of NLL(cell) - NLL(exact, exact), paired, [paired bootstrap 95 %]. Choice at cap ratio r, class N: least loss among KV {4,3,2} x state {8,6,4,3,2} with
state bytes 96 + 768 c(b) + 4 MiB window + (tokens / 128) blocks of 64 x KV[w] <= sched179.cap(r, N, 0) (mkS196.py's rule). Arm on file: specs q179<class><r>S0, else G0 where its state plan is uniform"""
import os,sys,json,glob,numpy as np
H=os.path.dirname(os.path.abspath(__file__));sys.path.append(H);import sched179 as S
D0='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';OLD=D0+'E-0194/b';SP=D0+'E-0191/specs';D=sys.argv[1] if len(sys.argv)>1 else OLD
KV,SB,SEEDS=(16,4,3,2),(16,8,6,4,3,2),(0,1,2);by=lambda b:96+768*S.K9.c(b)
def table(d,pre):
    R={}
    for s in SEEDS:
        for x in map(json.loads,open(f'{d}/{pre}_{s}.jsonl')):
            assert (x['n_docs'],x['prefill'],x['decode'],x['seed'])==(20,256,256,s) and not x['error_feedback'],(pre,s,'not a row of the full run');R[x['kv_bits'],x['state_bits'],s]=np.array(x['per_doc_nll'])
    miss=[(k,b,s) for k in KV for b in SB for s in SEEDS if (k,b,s) not in R];assert not miss,(pre,'not complete, nothing is read',len(miss),miss[:6])
    N={(k,b):np.concatenate([R[k,b,s] for s in SEEDS]) for k in KV for b in SB};return {q:v-N[16,16] for q,v in N.items()},N[16,16]
V,E=table(D,'g356');V0,E0=table(OLD,'g173');W=np.random.default_rng(1).integers(0,60,(10000,60));ci=lambda d:f'{d.mean():+.3f} [{np.percentile(d[W].mean(1),2.5):+.3f}, {np.percentile(d[W].mean(1),97.5):+.3f}]'
n=lambda w:'exact' if w==16 else str(w)
print(f'exact / exact NLL: new {E.mean():.4f}, old {E0.mean():.4f}; same windows and model: largest per-window difference {np.abs(E-E0).max():.2e}\n\n{"KV":>5} {"state":>5}   {"new (PW, arm codecs)":28s}   old (no PW)')
for k in KV:
    for b in SB: print(f'{n(k):>5} {n(b):>5}   {ci(V[k,b]):28s}   {ci(V0[k,b])}')
def arm(c,rr):
    for a in 'SG':
        f=f'{SP}/q179{c}{rr}{a}0.json'
        if not os.path.exists(f): continue
        d=json.load(open(f));w=[b for b in SB[1:] if by(b)==d['pb']];kv={x['meta']['kvw'] for x in d['rows']}
        if w and len(kv)==1: return (kv.pop(),w[0]),os.path.basename(f)
    return None,'no uniform spec'
print('\nchoice at each cap (KV bit, state bit); arm = the pair on file')
for r in(.5,.6,.7,.8):
    for k in('N4','N8','N16'):
        cap=S.cap(r,k,0);q=S.LIM[k]//128;F=[(w,b) for w in KV[1:] for b in SB[1:] if by(b)+S.WIN+q*64*S.K9.KV[w]<=cap];a,f=arm(S.CL[k],int(round(100*r)))
        if not F: print(f'r {r:.2f} {k}: no pair holds the full length in {cap} B (the smallest, (2, 2), reaches farthest); arm {a} ({f})'+('' if a in(None,(2,2)) else ' DIFFERS'));continue
        p=min(F,key=lambda x:V[x].mean());o=min(F,key=lambda x:V0[x].mean());used=(by(p[1])+S.WIN+q*64*S.K9.KV[p[0]])/cap
        t=f'r {r:.2f} {k}: new {p} loss {ci(V[p])}, {used:.3f} of the cap | old table picks {o} | arm {a} ({f})'
        if a!=p: t+=' | DIFFERS from the arm'+('' if a is None else f', arm - new pick {ci(V[a]-V[p])}'+('' if a in F else ', arm does not fit by this rule'))
        else: t+=' | same as the arm'
        near=sorted((x for x in F if x!=p),key=lambda x:V[x].mean())[:2];print(t+('; next: '+', '.join(f'{x} {ci(V[x]-V[p])} above' for x in near) if near else ''))
