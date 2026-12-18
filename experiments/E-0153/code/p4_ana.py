"""p4 steps 1-4. Reads results/p3_lock.json (sha checked) + results/p1_scores.json (existing scores). Writes results/p4_ana.json, results/p4_ana.txt"""
import sys; sys.path.insert(0,'code')
from p4_common import *
d=build(); out={}; T=[]
def P(*a): s=' '.join(str(x) for x in a); T.append(s); print(s)
P('lock sha256 verified:',d.sha); n=120
U21=d.U21; pairs=[p for p in d.pairs if p[0] in U21 and p[1] in U21]
# ---- step 1 triangles
adj=collections.defaultdict(set)
for a,b in d.pairs: adj[a].add(b); adj[b].add(a)
tri=[t for t in itertools.combinations(d.pp,3) if t[1] in adj[t[0]] and t[2] in adj[t[0]] and t[2] in adj[t[1]]]
def dps(a,b): k=sorted(d.cs[a]&d.cs[b]); return dmean(item_means(d.cells[a],d.cells[b],k,d.ii))
c3=[];sp=[];sc=[]
for A,B,C in tri:
    k=sorted(d.cs[A]&d.cs[B]&d.cs[C]); c3.append(len(k))
    sp.append(dps(A,B)+dps(B,C)+dps(C,A))
    sc.append(dmean(item_means(d.cells[A],d.cells[B],k,d.ii))+dmean(item_means(d.cells[B],d.cells[C],k,d.ii))+dmean(item_means(d.cells[C],d.cells[A],k,d.ii)))
sp=np.array(sp); sc=np.array(sc)
P(f'1. triangles in the locked pair graph: {len(tri)}; cells shared by all three: min {min(c3)}, median {int(np.median(c3))}, max {max(c3)}; distribution {dict(collections.Counter(c3))}')
P(f'   sum d_AB+d_BC+d_CA (accuracy points) on pair-specific cells: max |sum| {np.abs(sp).max():.3f}, nonzero (>1e-9) in {(np.abs(sp)>1e-9).sum()} triangles; on the three-way common cells: max |sum| {np.abs(sc).max():.2e} (algebra check passed: {np.abs(sc).max()<1e-9})')
out['tri']=dict(n=len(tri),common3=dict(collections.Counter(c3)),max_abs_pair_specific=float(np.abs(sp).max()),n_nonzero=int((np.abs(sp)>1e-9).sum()),max_abs_common=float(np.abs(sc).max()))
if (np.abs(sp)>1e-9).any(): P(f'   nonzero triangles: median |sum| {np.median(np.abs(sp)[np.abs(sp)>1e-9]):.3f}, 90th pct {np.percentile(np.abs(sp)[np.abs(sp)>1e-9],90):.3f}')
# ---- step 2 cell sets
P('2. cells per plan:',{d.name[p]:len(d.cs[p]) for p in d.pp})
ov=collections.Counter(len(d.cs[a]&d.cs[b]) for a,b in d.pairs); P('   cells per pair (count of pairs):',dict(ov))
P('   cells common to all 22 plans: 0 (A7k3 shares cells only with G7k3). Common to 21 plans (all but A7k3): 480 = 120 items x 4 seeds. Cells held by exactly 8 plans: 480 (second seed batch). Pair graph without A7k3: 210 pairs.')
P('   plan-subset / cell trade-off: 22 plans / 0 cells; 21 plans / 480; 8 plans / 960 (28 pairs); 2 plans (P138A, P69HG7) / 1440 (1 pair); A7k3-G7k3: 1 pair / 480 own cells.')
idx={p:i for i,p in enumerate(U21)}
Mc=np.array([item_means(d.cells[a],d.cells[b],d.C21,d.ii) for a,b in pairs])           # common cells, pair x item
Mp=np.array([item_means(d.cells[a],d.cells[b],sorted(d.cs[a]&d.cs[b]),d.ii) for a,b in pairs]) # pair-specific
assert not np.isnan(Mc).any() and not np.isnan(Mp).any()
dc=Mc.mean(1)*100; dpp=Mp.mean(1)*100
chg=np.where(np.abs(dc-dpp)>1e-9)[0]
rho_all=spearmanr(dpp,dc)[0]; rho_chg=spearmanr(dpp[chg],dc[chg])[0]
P(f'   pairs {len(pairs)}; pairs whose cells differ from the common 480: {len(chg)} (27 with 960 cells in the 8-plan group, 1 with 1440 cells)')
P(f'   Spearman pair-specific vs common-cell difference: all {len(pairs)} pairs {rho_all:.3f}; on the {len(chg)} changed pairs {rho_chg:.3f}; sign flips {int((np.sign(dpp)!=np.sign(dc)).sum())}')
rng=np.random.default_rng(0); B=2000; W=rng.multinomial(n,[1/n]*n,size=B).astype(float)  # item-cluster resample weights (seeds kept inside items)
def wm(M,W): return (M@W.T)/W.sum(1)*100   # pair x B  (all items present)
Bc=wm(Mc,W); Bp=wm(Mp,W)
sec=Bc.std(1,ddof=1); sep=Bp.std(1,ddof=1); sed=(Bp-Bc).std(1,ddof=1)
rb=np.array([spearmanr(Bp[:,b],Bc[:,b])[0] for b in range(0,B,4)]); rbc=np.array([spearmanr(Bp[chg,b],Bc[chg,b])[0] for b in range(0,B,4)])
P(f'   item-cluster bootstrap 95% of that Spearman: all [{np.percentile(rb,2.5):.3f},{np.percentile(rb,97.5):.3f}]; changed pairs [{np.nanpercentile(rbc,2.5):.3f},{np.nanpercentile(rbc,97.5):.3f}]')
out['cells']=dict(rho_all=rho_all,rho_changed=rho_chg,n_changed=int(len(chg)))
P('   pair-specific vs common-cell (accuracy points A-B; item-cluster SE); changed pairs sorted by |change|:')
ordr=chg[np.argsort(-np.abs(dpp[chg]-dc[chg]))]
rev=[]
for i in ordr[:12]:
    a,b=pairs[i]; flip=np.sign(dpp[i])!=np.sign(dc[i]); pf=float((np.sign(Bp[i])!=np.sign(Bc[i])).mean())
    P(f'     {d.name[a]:9s}-{d.name[b]:9s} ps {dpp[i]:+6.2f} (se {sep[i]:.2f}) common {dc[i]:+6.2f} (se {sec[i]:.2f}) change {dpp[i]-dc[i]:+.2f} (se {sed[i]:.2f}) sign flip {flip} P(flip over resamples) {pf:.2f}')
for i in chg:
    if np.sign(dpp[i])!=np.sign(dc[i]): a,b=pairs[i]; rev.append((d.name[a],d.name[b],float(dpp[i]),float(dc[i])))
P('   all sign reversals (changed pairs):',rev if rev else 'none')
# rank reversals: pairs whose rank among all changes by >=10 positions
rp=rankdata(dpp); rc=rankdata(dc); sh=np.abs(rp-rc); P(f'   rank shift between the two orders (of {len(pairs)}): max {sh.max():.0f}, median {np.median(sh):.1f}, pairs shifting >=10: {(sh>=10).sum()}')
# decisive pairs (|z|>2) common cells
z=dc/sec; P(f'   common-cell decisive pairs (|d|/SE>2): {(np.abs(z)>2).sum()} of {len(pairs)}  (p3 pair-specific: 158 of 211)')
out['decisive_common']=int((np.abs(z)>2).sum())
# ---- scores
def sdiff(a,b,key,sg): return (d.score[a][key]-d.score[b][key])*sg
RIV={'Eq8_2K':('eq8_2k',-1),'worst_head_Eq8':('eq8_worst',-1),'longmem_width':('logmem_width',+1),'n_2bit_heads':('n2bit',-1)}
def riv_rho(sel,y):
    return {nm:float(spearmanr([sdiff(pairs[i][0],pairs[i][1],k,sg) for i in sel],y[sel])[0]) for nm,(k,sg) in RIV.items()}
allsel=np.arange(len(pairs)); noeq=np.array([i for i,(a,b) in enumerate(pairs) if not(d.eq8built(a) or d.eq8built(b))])
P('   rival Spearman on common cells (all 210 pairs):',{k:round(v,3) for k,v in riv_rho(allsel,dc).items()})
P('   same on pair-specific cells, 210 pairs:',{k:round(v,3) for k,v in riv_rho(allsel,dpp).items()})
P(f'   without Eq8-built plans: {len(noeq)} pairs, plans {len({q for i in noeq for q in pairs[i]})}; common:',{k:round(v,3) for k,v in riv_rho(noeq,dc).items()})
out['riv_common_all']=riv_rho(allsel,dc); out['riv_ps_all']=riv_rho(allsel,dpp); out['riv_common_noeq8']=riv_rho(noeq,dc); out['n_pairs_noeq8']=int(len(noeq))
# ---- step 3 repeatability
rs=np.random.default_rng(1); NS=400
def half_stats(M,sel=None):
    r=[];sg=[];
    for _ in range(NS):
        pm=rs.permutation(n); h1,h2=pm[:60],pm[60:]
        a=M[:,h1].mean(1); b=M[:,h2].mean(1)
        if sel is not None: a,b=a[sel],b[sel]
        r.append(spearmanr(a,b)[0]); dec=(np.abs(a)>0)&(np.abs(b)>0); sg.append(float((np.sign(a)==np.sign(b)).mean()))
    return np.array(r),np.array(sg)
def sb(r): return 2*r/(1+r)
res={}
for nm,M in (('common',Mc),('pair-specific',Mp)):
    r,sg=half_stats(M); res[nm]=r.mean()
    P(f'3. item halves (60/60 items, {NS} random splits), {nm} cells, 210 pairs: Spearman between halves mean {r.mean():.3f} (5-95% {np.percentile(r,5):.3f}-{np.percentile(r,95):.3f}); sign agreement {sg.mean():.3f}; Spearman-Brown to full data {sb(r.mean()):.3f}')
    out[f'item_half_{nm}']=dict(rho=float(r.mean()),lo=float(np.percentile(r,5)),hi=float(np.percentile(r,95)),sign=float(sg.mean()),sb=float(sb(r.mean())))
r,sg=half_stats(Mc,noeq); P(f'   item halves, common cells, without Eq8-built ({len(noeq)} pairs): Spearman {r.mean():.3f} ({np.percentile(r,5):.3f}-{np.percentile(r,95):.3f}), sign {sg.mean():.3f}'); out['item_half_noeq8']=dict(rho=float(r.mean()),lo=float(np.percentile(r,5)),hi=float(np.percentile(r,95)))
# seed halves on common cells: item x seed-rank array
X=np.zeros((len(U21),n,4)); cnt=np.zeros((n,),int); keys_by_item=collections.defaultdict(list)
for k in d.C21: keys_by_item[split(k)[0]].append(k)
assert all(len(v)==4 for v in keys_by_item.values())
for a,ks in keys_by_item.items():
    for r_,k in enumerate(sorted(ks,key=lambda k:split(k)[1])):
        for p in U21: X[idx[p],d.ii[a],r_]=d.cells[p][k]
PA=np.array([idx[a] for a,b in pairs]); PB=np.array([idx[b] for a,b in pairs])
def dseeds(rs_): m=X[:,:,rs_].mean(2).mean(1)*100; return m[PA]-m[PB]
ss=[];sgn=[]
for s1 in ((0,1),(0,2),(0,3)):
    s2=tuple(x for x in range(4) if x not in s1); a,b=dseeds(list(s1)),dseeds(list(s2)); ss.append(spearmanr(a,b)[0]); sgn.append((np.sign(a)==np.sign(b)).mean())
P(f'   seed halves (2+2 seeds inside every item, 3 splits, common cells): Spearman {np.mean(ss):.3f} (range {min(ss):.3f}-{max(ss):.3f}), sign agreement {np.mean(sgn):.3f}, Spearman-Brown {sb(np.mean(ss)):.3f}')
out['seed_half']=dict(rho=float(np.mean(ss)),lo=float(min(ss)),hi=float(max(ss)),sign=float(np.mean(sgn)))
# batch replicate: 8 plans, common 480 cells (C21) vs other 480 (C8): same items, different seeds
p8=[i for i,(a,b) in enumerate(pairs) if a in d.U8 and b in d.U8]
M8=np.array([item_means(d.cells[pairs[i][0]],d.cells[pairs[i][1]],d.C8,d.ii) for i in p8]); d8=M8.mean(1)*100; d21=dc[p8]
rb8=spearmanr(d21,d8)[0]; P(f'   seed-batch replicate (8 plans, {len(p8)} pairs; 480 base cells vs 480 other cells, same items, new seeds): Spearman {rb8:.3f}, sign agreement {(np.sign(d21)==np.sign(d8)).mean():.3f}, Pearson {np.corrcoef(d21,d8)[0,1]:.3f}; Spearman-Brown {sb(rb8):.3f}')
rh=[]
for _ in range(NS):
    pm=rs.permutation(n); rh.append(spearmanr(Mc[p8][:,pm[:60]].mean(1),Mc[p8][:,pm[60:]].mean(1))[0])
P(f'   same 28 pairs, item halves on base cells only: {np.mean(rh):.3f}')
out['batch']=dict(n_pairs=len(p8),rho=float(rb8),sign=float((np.sign(d21)==np.sign(d8)).mean()),pearson=float(np.corrcoef(d21,d8)[0,1]),rho_item_halves_same_pairs=float(np.mean(rh)))
P('   jobs: the lock stores no job id per cell and each (item, seed) cell once (first job file in sorted order wins). It holds NO job-level duplicates; job files per plan are listed only as plan metadata. A job-to-job random effect cannot be estimated from it; the seed-batch replicate above is the nearest thing (the 8 plans with a second batch come from the s10 job files).')
# ---- step 4 ceiling
Bm=np.zeros((len(pairs),len(U21)))
for i,(a,b) in enumerate(pairs): Bm[i,idx[a]]=1; Bm[i,idx[b]]=-1
def fit(M,sel):
    y=M[:,sel].mean(1); s=np.linalg.lstsq(Bm,y,rcond=None)[0]; return Bm@s
fp=fit(Mp,np.arange(n)); r_in_p=spearmanr(fp,dpp)[0]; r_in_c=spearmanr(fit(Mc,np.arange(n)),dc)[0]
P(f'4. single-score ceiling, in-sample (score fitted to the SAME differences; an upper bound, not a candidate cost): pair-specific cells {r_in_p:.3f}; common cells {r_in_c:.3f} (1 by algebra)')
sp_=[];sc_=[];sp2=[]
for _ in range(NS):
    pm=rs.permutation(n); h1,h2=pm[:60],pm[60:]
    for a,b in ((h1,h2),(h2,h1)):
        sp_.append(spearmanr(fit(Mp,a),Mp[:,b].mean(1))[0]); sc_.append(spearmanr(fit(Mc,a),Mc[:,b].mean(1))[0])
sp_=np.array(sp_); sc_=np.array(sc_)
P(f'   split-half (score fitted on 60 items, tested on the other 60 items): pair-specific {sp_.mean():.3f} (5-95% {np.percentile(sp_,5):.3f}-{np.percentile(sp_,95):.3f}); common {sc_.mean():.3f} ({np.percentile(sc_,5):.3f}-{np.percentile(sc_,95):.3f})')
rel=sb(sc_.mean()); P(f'   noiseless-score extrapolation (Spearman treated as a correlation): reliability of the full-data common-cell differences {rel:.3f}; a perfect score would reach sqrt(reliability) = {np.sqrt(rel):.3f} against them (p3 simulation 0.984). Seed-half version: {np.sqrt(sb(np.mean(ss))):.3f}; seed-batch version: {np.sqrt(sb(rb8)):.3f} (28 pairs)')
rel_p=sb(sp_.mean()); P(f'   pair-specific: reliability {rel_p:.3f}, perfect-score ceiling {np.sqrt(rel_p):.3f}')
e8=riv_rho(allsel,dc)['Eq8_2K']; ceilc=float(np.sqrt(rel)); 
P(f'   ceiling - Eq8_2K on common cells: {ceilc:.3f} - {e8:.3f} = {ceilc-e8:.3f}   (using split-half-in-sample bound {sc_.mean():.3f}: {sc_.mean()-e8:.3f})')
out['ceiling']=dict(in_sample_ps=float(r_in_p),in_sample_common=float(r_in_c),split_ps=float(sp_.mean()),split_common=float(sc_.mean()),reliability_common=float(rel),perfect_common=ceilc,perfect_ps=float(np.sqrt(rel_p)),perfect_seed=float(np.sqrt(sb(np.mean(ss)))),perfect_batch=float(np.sqrt(sb(rb8))),eq8_common=e8)
json.dump(out,open('results/p4_ana.json','w'),indent=1,default=float); open('results/p4_ana.txt','w').write('\n'.join(T)+'\n')
