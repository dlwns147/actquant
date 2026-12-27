"""read182.py (step 182): measured damage of R, Q, A on 25 fresh fixed texts. QUESTIONS AND READINGS FROZEN BEFORE ANY OUTPUT (margin of question 3: see there)
MEASURE   cumulative KL(REF || path) in nats a text, full vocabulary; REF = the same text with nothing lowered (8-bit state, KV 4 bit). Counted from the cap's first lowering (the same token for R, Q, A): the first 256 and 2,048 reads, and END = to the last token that R, Q and A all hold at that cap. One text = one value; 95 % = t interval over texts, paired
FLOOR     any change costs some nats once the numbers move (1.8 in 2,048 tokens in f164f, f169). F = heads recoded at 8 bit at the same token, no byte freed. It cancels in Q - R and A - Q; the forecast does not hold it, so question 1 takes it off
1 FORECAST  measured (minus F) over forecast (prices of 32 other texts, summed over the same reads), per path and cap. CALIBRATED: ratio of the means within 1/1.5 to 1.5 and its interval (texts resampled) within 1/2 to 2 (rule of fresh164.py F3).
            RANK: Spearman over the 6 paths (3 x 2 caps) inside a text at END, mean over texts; PASS if its interval is above 0. Beside it, told: rank over texts inside a path (the forecast of a path differs between texts only by the prompt's length, so little can be expected), and how often the forecast's order of R, Q, A at a cap is right pair by pair
2 Q BELOW R?     Q - R at END, r = .60 (primary) and r = .50 (second): BELOW if the upper end is under 0, ABOVE if the lower end is over 0, else NOT SHOWN
3 A NOT WORSE THAN Q?   A - Q at END, both caps: NOT WORSE if the upper end is under DELTA, WORSE if the lower end is over DELTA, else OPEN. The limit on cells may go only if both caps say NOT WORSE
            DELTA = 1.0 nat a text -- PROPOSED, TO BE FIXED WITH CODEX BEFORE READING. Reason: the forecast gain of Q over R at END is about 1.5 (.60) and 2.3 nats (.50), so a harm of 1.0 would leave Q's gain over R in part; on record 5 points of accuracy went with 20 to 45 nats, so 1.0 nat is about .1 to .25 points, far under the 3 points of the frozen accuracy margin; and it is about the half-width 25 texts give, so a smaller one could not be shown
TOLD      256 reads: the queue takes the cheapest steps first, its forecast there is 0.00 nats, so this horizon shows only the floor and decides nothing. Weight S (share of N4 answers longer than t), as in forecast179. Reach of each path. Conversion error by width from OUT.s159.npz
LIMITS    given texts, one model, damage and not accuracy; written by other state plans, not by these paths; REF is not the original model. A pays for cells whose write law is off, and pays it here for real
usage     read182.py [--dir B] | test DIR (synthetic records)"""
import os,sys,json,glob,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(HERE);DELTA=1.0
import mk182 as M,mk179 as K9
CP=[str(round(100*c)) for c in M.CAPS];HZ=(256,2048,'END');PT=[a+c for c in CP for a in M.PATHS]
def ci(d): from scipy.stats import t as q;n=len(d);h=q.ppf(.975,n-1)*d.std(ddof=1)/n**.5;return d.mean(),d.mean()-h,d.mean()+h
f3=lambda v:f'{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]'
def rank(v): from scipy.stats import rankdata;return rankdata(v)
def rho(a,b): a,b=rank(a),rank(b);return np.corrcoef(a,b)[0,1] if a.std() and b.std() else 0.
def load(B):
    """{group: {arm: KL by position}}, forecast; every part must be there"""
    F=json.load(open(M.FF))['texts'];D={};E=[]
    for f in sorted(glob.glob(K9.SP+'/f182_[0-9][0-9].json')):
        X=json.load(open(f))['rows'];o=os.path.join(B,os.path.basename(f)+'l');z=np.load(o+'.r157.npz');k=z['kl'];assert z['rids'].tolist()==[x['rid'] for x in X],f
        for r,x in enumerate(X): p=len(x['prompt_ids']);v=k[r,:p+x['n_end']-1].astype(float);assert np.isfinite(v[p-1:]).all();D.setdefault(x['group'],{})[x['meta']['arm']]=v;D[x['group']]['p']=p
        if os.path.exists(o+'.s159.npz'): E.append((X,np.load(o+'.s159.npz')))
    assert set(D)==set(F) and all(set(d)==set(M.ARMS)|{'p'} for d in D.values()),'parts missing: nothing is read';return D,F,E
def read(B):
    print(__doc__+'\n'+'='*100);D,F,E=load(B);G=sorted(D);n=len(G);from sched179 import PR;SU=np.append(PR.surv(M.K,M.T),0.);I=np.random.default_rng(182).integers(0,n,(10000,n));V={};C={};ok={}
    for c in CP:
        for h in HZ:
            for a in 'F'+M.PATHS:
                v=[];w=[];s=[];sw=[]
                for g in G:
                    f=F[g][a+c];n0=f['n0'];p=D[g]['p'];end=min(F[g][b+c]['last'] for b in M.PATHS);e=end if h=='END' else min(end,n0+h);k=D[g][a+c][n0:e];assert len(k)==e-n0>0;S_=SU[np.arange(n0,e)-(p-1)];v.append(k.sum());s.append((k*S_).sum())
                    if a!='F': r=M.rate(f)[n0-p:e-p];assert len(r)==len(k);w.append(r.sum());sw.append((r*S_).sum())
                V[a,c,h]=np.array(v);V[a,c,h,'S']=np.array(s);C[a,c,h]=np.array(w);C[a,c,h,'S']=np.array(sw)
    for c in CP:
        en=[min(F[g][b+c]['last'] for b in M.PATHS)-D[g]['p'] for g in G];print(f"\nr = .{c}: {n} texts; first lowering after {np.mean([F[g]['R'+c]['n0']-D[g]['p'] for g in G]):.0f} new tokens; END after {np.mean(en):.0f}; reach of {M.T:,}: "+', '.join(f"{a} {np.mean([F[g][a+c]['reach'] for g in G]):.0f}" for a in M.PATHS));print('   measured nats a text (floor F included) | minus F | forecast | ratio of the means [95 %]')
        for h in HZ:
            print(f'  {h} reads: F {V["F",c,h].mean():.2f}')
            for a in M.PATHS:
                x=V[a,c,h]-V['F',c,h];y=C[a,c,h];r=x[I].mean(1)/np.maximum(y[I].mean(1),1e-9);q=np.percentile(r,(2.5,97.5));m=x.mean()/max(y.mean(),1e-9);big=y.mean()>.05;k=bool(1/1.5<=m<=1.5 and q[0]>=.5 and q[1]<=2);print(f'    {a}  {V[a,c,h].mean():6.2f} | {f3(ci(x))} | {y.mean():6.2f} | '+(f'{m:.2f} [{q[0]:.2f}, {q[1]:.2f}]' if big else 'no forecast to speak of')+(f'  1: {"CALIBRATED" if k else "NOT CALIBRATED"}' if h=='END' else '')+(f'; rank over texts, told {rho(x,y):+.2f}' if h=='END' else ''))
    x=np.array([[V[a[0],a[1:],'END'][i]-V['F',a[1:],'END'][i] for a in PT] for i in range(n)]);y=np.array([[C[a[0],a[1:],'END'][i] for a in PT] for i in range(n)]);s=ci(np.array([rho(u,v) for u,v in zip(x,y)]));pr=[(i,j) for i in range(6) for j in range(i) if PT[i][1:]==PT[j][1:]];ok['rank']=s[1]>0
    print(f'\n1 RANK over the 6 paths inside a text: Spearman {f3(s)}: {"PASS" if ok["rank"] else "NOT PASSED"}; pairs of paths at one cap in the forecast\'s order: '+', '.join(f"{PT[j]} / {PT[i]} {100*np.mean((x[:,i]<x[:,j])==(y[:,i]<y[:,j])):.0f} %" for i,j in pr))
    for q,a,b in((2,'Q','R'),(3,'A','Q')):
        for c in CP:
            for h in HZ:
                d=V[a,c,h]-V[b,c,h];v=ci(d);R=V['R',c,h].mean();z=''
                if h=='END': z='  '+(('BELOW' if v[2]<0 else 'ABOVE' if v[1]>0 else 'NOT SHOWN')+(' (primary)' if c=='60' else ' (second)') if q==2 else 'NOT WORSE' if v[2]<DELTA else 'WORSE' if v[1]>DELTA else 'OPEN');ok[a,c]=z.split(' (')[0].strip()
                print(f'{q} {a} - {b}, r .{c}, {h}: {f3(v)} nats, {100*(v[2]-v[0])/R:.0f} % of R\'s damage each way; {a} lower in {int((d<0).sum())} of {n}; forecast {(C[a,c,h]-C[b,c,h]).mean():+.2f}; weight S {f3(ci(V[a,c,h,"S"]-V[b,c,h,"S"]))}, forecast {(C[a,c,h,"S"]-C[b,c,h,"S"]).mean():+.2f}{z}')
    o={}
    for X,z in E:
        wd=[8,None]+z['wid'].tolist()
        for r,t in enumerate(X):
            for k in range(1,len(wd)): v=z['err'][k,r];o.setdefault((t['meta']['arm'][0],'A2 width' if k==1 else f'{wd[k]} bit'),[]).append(v[np.isfinite(v)])
    if o: print('\ntold, error of a head\'s matrix at a real width transition, relative squared, median (99 %), conversions: '+', '.join(f'{a} {w} {np.median(v):.5f} ({np.percentile(v,99):.4f}) {len(v)}' for (a,w),v in ((k,np.concatenate(v)) for k,v in sorted(o.items())) if len(v)))
    return V,C,ok
def test(B):
    """truth: every path = its forecast x 1.2 x a factor of the text + a floor; then A made 3 nats worse; then Q = R"""
    import contextlib,io;F=json.load(open(M.FF))['texts'];r=np.random.default_rng(3);fs=sorted(glob.glob(K9.SP+'/f182_[0-9][0-9].json'));out=[]
    for case in('as forecast','A 3 nats worse','Q = R'):
        for f in fs:
            X=json.load(open(f))['rows'];k=np.full((len(X),max(len(x['prompt_ids'])+x['n_end'] for x in X)),np.nan);t={}
            for i,x in enumerate(X):
                p=len(x['prompt_ids']);e=p-1+x['n_end'];k[i,p-1:e]=0;a=x['meta']['arm']
                if a=='REF': continue
                q=F[x['group']];n0=q[a]['n0'];u,fl=t.setdefault(x['group'],(np.exp(r.normal(0,.3)),r.exponential(1e-3)));y=np.zeros(e-n0)
                if a[0]!='F': z=q['R'+a[1:] if case=='Q = R' and a[0]=='Q' else a];y=1.2*u*M.rate(z)[n0-p:e-p]+(3/len(y) if a[0]=='A' and case[0]=='A' and case[1]==' ' else 0)
                k[i,n0:e]=(y+fl)*np.exp(r.normal(0,.3,len(y)))
            np.savez(os.path.join(B,os.path.basename(f)+'l.r157.npz'),kl=k,rids=np.array([x['rid'] for x in X]))
        s=io.StringIO()
        with contextlib.redirect_stdout(s if case!='as forecast' else sys.stdout): _,_,ok=read(B)
        print('--- TEST',case,'->',ok);out.append(ok)
    a,b,c=out;assert a['Q','60']=='BELOW' and a['A','60']==a['A','50']=='NOT WORSE' and b['A','60']==b['A','50']=='WORSE' and c['Q','60']==c['Q','50']=='NOT SHOWN' and a['rank'];print('read182 TEST PASS')
if __name__=='__main__': v=sys.argv[1:];test(v[1]) if v[:1]==['test'] else read(v[v.index('--dir')+1] if '--dir' in v else K9.OUT if os.path.isdir(K9.OUT) else '/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b')
