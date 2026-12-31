"""read380.py [PREFIX ..] [folder=DIR] (host, python3 + numpy): step 380, stored-path price under stochastic / nearest rounding from E-0194/b/PREFIX_<part>.jsonl.price.npz, beside the measured KL ratios. No PREFIX = the three models (pr363_h1r7 parts 0-7, pr380_nemo4b 0-3, pr380_q35 0-3); mk380.py's frozen rule is read only when all parts of all three are there
READS  sp_<text>_<draw> [layer, head, 0 nearest | 1 stochastic, width 8 6 4 3 2, fold] = rule 9 (once in 9 writes); price380.py also: sp1_ (rule 1, every write, sums over 9 writes), sq1_ (sum of the squares of the single writes), red_<text> [rule 9 | 1, coherent | folds apart | writes apart, layer, head, rounding, width] = the same already reduced (used if there)
price  coherent 1/2 (sum over folds)^2, folds apart 1/2 sum of squares, writes apart 1/2 sum of squares of single writes (rule 1); mean over label draws
ratio  sum over heads (and texts) stochastic / the same nearest. 95 % = texts resampled, 10,000 times. 'without 5' = without the 5 heads dearest at that width in nearest + stochastic, all texts together
"""
import glob,os,re,sys,numpy as np
from concurrent.futures import ThreadPoolExecutor
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b';W=(8,6,4,3,2);KIND=('coherent','folds apart','writes apart')
NEED={'pr363_h1r7':8,'pr380_nemo4b':4,'pr380_q35':4}
KL={('pr363_h1r7',9):(.067,.076,.348,.644,.846),('pr380_nemo4b',9):(.88,1.04,2.24,1.23,1.15),('pr380_q35',9):(1.142,1.236,1.397,2.276,3.681),('pr380_q35',1):(1.583,2.637,23.906,25.888,12.922)}
DEC={('pr380_nemo4b',9):(4,3),('pr380_q35',9):(6,4,3,2),('pr380_q35',1):(8,6,4,3,2)}          # decided cells, mk380.py
def one(f):
    """-> [(rid, {rule: [kind, unit, rounding, width]})]"""
    z=np.load(f);k=set(z.files);o=[]
    for i,r in enumerate(z['rids'].tolist()):
        if f'red_{i}' in k: a=z[f'red_{i}'];a=a.reshape(2,3,-1,2,5);o.append((r,{9:a[0],1:a[1]}));continue
        s=0;n=0
        while f'sp_{i}_{n}' in k: x=z[f'sp_{i}_{n}'].astype(np.float64);s=s+np.stack([.5*x.sum(-1)**2,.5*np.einsum('...f,...f->...',x,x)]);n+=1
        assert n,(f,i,'no sp_');s=(s/n).reshape(2,-1,2,5);o.append((r,{9:np.concatenate([s,np.full_like(s[:1],np.nan)])}))
    return o
def load(p,D):
    fs=sorted(f for f in glob.glob(f'{D}/{p}_*.jsonl.price.npz') if re.fullmatch(re.escape(p)+r'_\d+\.jsonl\.price\.npz',os.path.basename(f)))
    with ThreadPoolExecutor(4) as e: L=sum(e.map(one,fs),[])
    r=[a for a,_ in L];assert len(set(r))==len(r),('a text twice',r);return len(fs),r,{q:np.stack([b[q] for _,b in L]) for q in ((9,1) if L and 1 in L[0][1] else (9,))} if L else {}
f3=lambda v:' '.join(f'{x:7.3f}' for x in v)
def show(p,D):
    n,rid,A=load(p,D);out={}
    if not n: print(f'\n=== {p}: no file');return False,out
    full=n==NEED.get(p,n);print(f'\n=== {p}: {n} files, {len(rid)} texts'+('' if full else f' (PART: {NEED[p]} files wanted)'))
    for q,a in A.items():
        name={9:'once in 9 writes',1:'every write'}[q];bad=~np.isfinite(a[:,:2]).all((1,2,3,4))
        if bad.any(): print('NOT FINITE, left out:',[r for r,b in zip(rid,bad) if b])
        a=a[~bad];ids=[r for r,b in zip(rid,bad) if not b];m=KL.get((p,q));print(f'\n-- {name}: stochastic / nearest at 8 6 4 3 2 bit')
        if m: print(f'  {"measured KL":34s}',f3(m))
        for k,t in enumerate(KIND):
            x=a[:,k]                                             # [text, head, rounding, width]
            if not np.isfinite(x).all(): continue
            s=x.sum(1);P=s[:,1].sum(0)/s[:,0].sum(0);w=np.random.default_rng(0).multinomial(len(s),[1/len(s)]*len(s),10000);B=np.einsum('bt,trw->brw',w,s);lo,hi=np.percentile(B[:,1]/B[:,0],[2.5,97.5],0);e=s[:,1]/s[:,0];tot=x.sum((0,2))
            c=[]
            for i in range(5): u=np.argsort(tot[:,i])[:-5];y=x[:,u,:,i].sum((0,1));c.append(y[1]/y[0])
            top=np.sort(tot,0)[-5:].sum(0)/tot.sum(0);print(f'  {t+", pooled":34s}',f3(P));print(f'  {"   95 % over texts, from":34s}',f3(lo));print(f'  {"   to":34s}',f3(hi));print(f'  {"   median over texts":34s}',f3(np.median(e,0)));print(f'  {"   without the 5 dearest heads":34s}',f3(c),'  (their share of the price',f3(top)+')')
            print(f'  {"   texts with ratio below 1":34s}',' '.join(f'{int(v):7d}' for v in (e<1).sum(0)),'of',len(e))
            if k==0:
                out[q]=P
                if p=='pr363_h1r7' and len(s)==16: v=s[:8,1].sum(0)/s[:8,0].sum(0);print(f'  {"   first 8 texts (parts 0 to 3)":34s}',f3(v),'  = the .069 .063 .344 .966 .584 in mk380.py and the log, which call them 16 texts' if np.allclose(v,(.069,.063,.344,.966,.584),atol=6e-4) else '  NOT the numbers in mk380.py')
                for r,v in zip(ids,e): print(f'      {r[:30]:30s}',f3(v))
            else: print('      by text, '+' | '.join(f'{b} bit: '+' '.join(f'{v:.2f}' for v in e[:,i]) for i,b in enumerate(W)))
        print('  pooled coherent price a text, nats: nearest',f3(a[:,0,:,0].sum((0,1))/len(a)),'| stochastic',f3(a[:,0,:,1].sum((0,1))/len(a)))
    return full,out
def verdict(R):
    print("\n=== FROZEN RULE of mk380.py (pooled coherent ratio)");C=[]
    for key in KL:
        p,q=key
        for i,b in enumerate(W):
            if q in R[p]: C.append((p,q,b,float(R[p][q][i]),KL[key][i],b in DEC.get(key,())))
    print('Falcon-H1R: all 16 texts (seen before, no decided cell)')
    if ('pr380_q35',1) not in {c[:2] for c in C}: print('Qwen at every write not priced: its 5 cells do not count')
    right=lambda c:(c[3]<1)==(c[4]<1);lg=lambda c:abs(np.log2(c[3]/c[4]))
    for c in C: print(f"  {c[0]:13s} {'once in 9  ' if c[1]==9 else 'every write'} {c[2]} bit  predicted {c[3]:7.3f} measured {c[4]:7.3f}  side {'right' if right(c) else 'WRONG'}  |log2| {lg(c):.2f}  {'DECIDED' if c[5] else 'seen before' if c[0]=='pr363_h1r7' else 'open cell, told only'}")
    d=[c for c in C if c[5]];wrong=sum(not right(c) for c in d);nem=sum(right(c) for c in d if c[0]=='pr380_nemo4b');med=float(np.median([lg(c) for c in d]));ok=wrong<=2 and nem>=1 and med<=1
    print(f"wrong {wrong} of {len(d)} decided cells (at most 2) | Nemotron right {nem} of 2 (at least 1) | median |log2 (predicted / measured)| {med:.2f} (at most 1)");print('VERDICT:','PASS' if ok else 'FAIL: the state code stays nearest + PW')
    e=[c for c in C if c[5] or c[0]=='pr363_h1r7'];g=sum(map(right,e));s=sum(c[4]<1 for c in e);n=len(e)-s;print(f"BESIDE, trivial rules, decided cells + Falcon-H1R's five: price {g}, always nearest {n}, always stochastic {s} of {len(e)}: price right in more cells than either: {'yes' if g>max(n,s) else 'NO'}\n        (on the decided cells alone nearest is right everywhere: only Falcon-H1R, seen before, lets a rule win here). The published decay mask is not computed in this file")
if __name__=='__main__':
    a=[x for x in sys.argv[1:] if '=' not in x] or list(NEED);k=dict(x.split('=',1) for x in sys.argv[1:] if '=' in x);D=k.get('folder',D);R={};F=[]
    for p in a: f,o=show(p,D);R[p]=o;F.append(f and p in NEED)
    if set(a)>=set(NEED) and all(F): verdict(R)
    else: print('\nNO VERDICT: all parts of',', '.join(NEED),'are needed in one call')
