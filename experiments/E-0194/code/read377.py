"""read377.py [v | c | all | L] [folder] (host): step 377 from E-0194/b/rq377_*.jsonl.kl.npz; v = verdict texts 0 .. 7 (default), c = the others 8 .. 15, L = the long set rq377L_0 .. 7. 'v' and 'c' print the frozen rule (mk377.py) and what it says; from 'v' the other half is read for the direction only
ratio  KL summed over texts and tokens, arm / arm; texts resampled (multinomial, seed 0, 20,000). 95 % = percentile; simultaneous = largest |t| of the log ratios over the cells of that table at 95 %. By text, by kind (2 texts each: no interval), by quarter of each text's own length (the widths fall along the text: the last quarter is mostly 2 bit)
DEAD   an arm whose KL is not finite inside any text has no ratio, in any table; it is named, and texts are named
With 8 texts of 4 kinds an interval says how the ratio moves with the choice of THESE texts. KL on given texts: no answers, one model"""
import json,os,sys,numpy as np
RULE='a 2-bit code replaces the dither in arm X if its KL / O\'s (rule 1) is <= .90 with the simultaneous interval below 1 on the 8 verdict texts, and the direction holds on the 8 others; else X stays as it is. Rule 9 is told beside. KL only, no answers.'
CODE=dict(P='nearest | nearest',Q='nearest | dither',D='RSR | dither',N='RSR | nearest',R='RSR | RSR',O='RSR | dither + RSR',X='O + write correction',U='8 bit, never cut');KIND=lambda r:'puzzle' if r.startswith('bbeh') else 'maths' if r.startswith('math') else 'KOR logic' if r.startswith('kor') else 'counter'
def load(D,h):
    I=[f'rq377L_{i}' if h=='L' else f'rq377_{i}' for i in dict(v=range(8),c=range(8,16),all=range(16),L=range(8))[h]];Z=[];ids=[];N=None;miss=[];ref=[];wb=[]
    for n in I:
        f=f'{D}/{n}.jsonl.kl.npz'
        if not os.path.exists(f): miss.append(n);continue
        z=np.load(f);a=json.loads(str(z['names'][0]));N=N or a;assert a==N;T=int(np.isfinite(z['wbar'][0]).sum());Z.append(z['kl'][0].astype(float)[:,:T]);ids.append(str(z['rids'][0]));ref.append(float(np.nanmean(z['ref'][0])));wb.append(z['wbar'][0][:T])
    dead={N[k]:[ids[t] for t,z in enumerate(Z) if not np.isfinite(z[k]).all()] for k in range(len(N or []))};return Z,ids,N,{a:v for a,v in dead.items() if v},miss,ref,wb
def table(title,cells,X,S,ix,by=True):
    """cells [(label, arm, arm)] of living arms -> {label: (ratio, lo, hi) simultaneous}"""
    print('\n'+title);out={};n=len(X)
    if not cells: print('  no living arm');return out
    P=np.array([X[:,ix[a]].sum()/X[:,ix[b]].sum() for _,a,b in cells]);B=np.log(np.stack([S[:,ix[a]]/S[:,ix[b]] for _,a,b in cells],1));se=B.std(0).clip(1e-9);q=np.quantile((abs(B-np.log(P))/se).max(1),.95)
    for k,(t,a,b) in enumerate(cells):
        lo,hi=np.exp(np.percentile(B[:,k],[2.5,97.5]));l,u=P[k]*np.exp([-q*se[k],q*se[k]]);e=X[:,ix[a]]/X[:,ix[b]];out[t]=(P[k],l,u);v='LOWER' if u<1 else 'HIGHER' if l>1 else 'open'
        print(f'  {t:12s} {CODE[a[0]]:22s} {P[k]:.3f}  95 % [{lo:.3f}, {hi:.3f}]  simultaneous [{l:.3f}, {u:.3f}] {v:6s} by text {(e<1).sum()} of {n} below 1, geometric mean {np.exp(np.log(e).mean()):.3f}, {np.round(e,2).tolist()}')
    return out
def main(h,D):
    Z,ids,N,dead,miss,ref,wb=load(D,h);print(f'STEP 377, set {h}: RULE FROZEN BEFORE ANY OUTPUT (mk377.py): "{RULE}"')
    if miss: print('MISSING',miss,'- no verdict from a part')
    if not Z: sys.exit('nothing to read')
    n=len(Z);ix={a:i for i,a in enumerate(N)};live=[a for a in N if a not in dead and a!='exact'];print('COLLAPSED (KL not finite inside a text), no ratio:',dead or 'none');X=np.stack([z.sum(1) for z in Z]);T=[z.shape[1] for z in Z];W=np.random.default_rng(0).multinomial(n,[1/n]*n,20000);S=W@X
    print(n,'texts, tokens',T,'; exact row against the model itself, mean KL',np.round(ref,5).tolist());qu=lambda z,k:slice(z.shape[-1]*k//4,z.shape[-1]*(k+1)//4);print('mean state width in quarters 1 .. 4, texts together',[round(float(np.concatenate([w[qu(w,k)] for w in wb]).mean()),2) for k in range(4)]);print('m nats a token')
    for r in '19': print('  rule',r,'every write' if r=='1' else 'once in 9  ',{a:round(1e3*float(X[:,ix[a]].sum())/sum(T),3) for a in live if a.split('/')[1][0]==r})
    if 'N/1' in live and 'N/1+' in live: print('DUPLICATE N/1+ / N/1:',round(float(X[:,ix['N/1+']].sum()/X[:,ix['N/1']].sum()),5),'(the same numbers twice: bounds the arithmetic of the batch only)')
    ok=lambda *a:all(x in live for x in a);main_=[a for a in live if a not in('N/1+','U/1')];o={};C=[]
    for b in('O/1','X/1'):
        if not ok(b): print('\nno table against',b,': it collapsed or was not run');continue
        c=[(a,a,b) for a in main_ if a!=b];t1=[x for x in c if x[0].endswith('/1')];t9=[x for x in c if x[0].endswith('/9')];r=table(f'RULE 1, ARM / {b} (code at 8 6 4 3 bit | at 2 bit)',t1,X,S,ix);table(f'RULE 9, ARM / {b} (write rule and code differ)',t9,X,S,ix);C+=[t1,t9]
        if b=='O/1': o=r
    if ok('O/9'): table('RULE 9, ARM / O/9 (same rule)',[(a,a,'O/9') for a in main_ if a.endswith('/9') and a!='O/9'],X,S,ix)
    for r in '19':
        if ok(f'P/{r}'): c=[(a,a,f'P/{r}') for a in main_ if a.endswith('/'+r) and a[0]!='P'];table(f'RULE {r}, ARM / P/{r} (the rivals\' code, same rule)',c,X,S,ix)
    if ok('U/1'): print('\nUNCUT, how much of an arm\'s KL is there without any cut: U/1 / arm',{a:round(float(X[:,ix['U/1']].sum()/X[:,ix[a]].sum()),3) for a in main_ if a.endswith('/1')})
    kd=[KIND(i) for i in ids];den=[(r,b) for r in '19' for b in((f'O/{r}',f'P/{r}')+(('X/1',) if r=='1' else ())) if ok(b)]
    print('\nBY KIND, pooled inside a kind, no interval')
    for r,b in den:
        for k in dict.fromkeys(kd): m=[i for i,x in enumerate(kd) if x==k];print(f'  / {b} {k:10s} ({len(m)} texts)',{a:round(float(X[m,ix[a]].sum()/X[m,ix[b]].sum()),3) for a in main_ if a.endswith('/'+r) and a!=b})
    print('\nBY QUARTER of the text, pooled, no interval; in brackets m nats a token of the arm below the line')
    for r,b in den:
        for k in range(4): s=lambda a:sum(z[ix[a],qu(z,k)].sum() for z in Z);c=sum(z[:,qu(z,k)].shape[1] for z in Z);print(f'  / {b} quarter {k+1} ({1e3*s(b)/c:.2f})',{a:round(float(s(a)/s(b)),3) for a in main_ if a.endswith('/'+r) and a!=b} if s(b)>0 else '-')
    return o,miss,dead
if __name__=='__main__':
    h=sys.argv[1] if len(sys.argv)>1 else 'v';D=sys.argv[2] if len(sys.argv)>2 else '/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b';o,miss,dead=main(h,D)
    if h=='v':
        print(f'\nVERDICT by the frozen rule: "{RULE}"');Z,ids,N,d2,m2,_,_=load(D,'c');X=np.stack([z.sum(1) for z in Z]) if Z else None;ix={a:i for i,a in enumerate(N or [])}
        if miss or not o: print('  none: a verdict text is missing, or O/1 collapsed')
        else:
            for a in('D/1','N/1','R/1'):
                if a not in o: print(f'  {a}: collapsed, cannot replace');continue
                p,l,u=o[a];first=p<=.9 and u<1
                if m2: second=None
                elif a in d2 or 'O/1' in d2: second=False
                else: e=float(X[:,ix[a]].sum()/X[:,ix['O/1']].sum());second=e<1
                print(f"  {a} ({CODE[a[0]]}): {p:.3f} [{l:.3f}, {u:.3f}] {'meets' if first else 'does not meet'} the first half; other 8 texts:",f'not all there ({len(m2)} missing)' if second is None else 'an arm collapsed there' if a in d2 or 'O/1' in d2 else f'{e:.3f}','->','REPLACES the dither' if first and second else 'open until the others are read' if first and second is None else 'does not replace it')
