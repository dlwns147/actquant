"""refit164.py (host, numpy): REFIT of the price after f164 was read (POST HOC; the withheld 16 texts of f161 / f164 are used up: shown, never fitted, no verdict). Own codec's price (p164h, all 32 texts) and floor = row F8 of the SAME text and event, for f164 and f161 alike (same texts, events, reference)
MODELS   damage of a row above F8 at delay u after its event = sum over units k(class, u) x 1/2 I / 2,048
  one   no constant: k = 1 everywhere (the maths: KL = 1/2 I to second order). Its own claim is about the 2,048 tokens the price covers; later it says 'goes on at the same level'
  abc   three classes: KV 4 > 3, KV 3 > 2, state; k by window of delay
  mem   as abc, state in three classes by the head's NATIVE memory (grp194.npz, writes; thirds of the heads that lose bits, as f158 / f161 grouped them): fast heads' error stops growing at once, slow heads' goes on growing after the 2,048 tokens
FIT     k(class, window) = least squares of measured on price over the row MEANS of the 16 fit texts, each row weighted by 1 / price, k >= 0: for one class this is sum of measured over sum of price, so the total damage is kept (weights by the measured size pull k down); rows priced under .03e-3 nats a token left out. KV: f164's 4 > 3 rows; 3 > 2 = row at 2 - row at 3. State: f161's 15 groups and f164's A, B, C
  fit [--any]   -> refit164.npz (--any: also with step 103's prices, for tests of the code)          python: load(), Price(P, prompt, S, model): st(n), kv(n) as price164.Price"""
import os,sys,json,numpy as np
from scipy.optimize import nnls
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(HERE)
import price164 as P4
F,PR=P4.F,P4.PR;WINS=P4.WINS+((4097,7169),);OUT=os.path.join(HERE,'refit164.npz');BN=('fast','middle','slow');CL=('4>3','3>2')+BN;MODELS=('one','abc','mem')
win=lambda v:np.array([v[a-1:b-1].mean() if len(v)>=(a+b)/2 else np.nan for a,b in WINS])
def bands():
    w=np.array(F.units()['width']);m=np.load(F.D+'E-0194/grp194.npz')['mem'].reshape(-1);b=np.digitize(m,np.quantile(m[w<8],[1/3,2/3]));b[w==8]=0;return b
def rows(role,ast,akv,b,test=None):
    """{name: ([text: (windows above F8, weighted damage above F8, S weights by window)], price by class [5])}"""
    B=PR.D+'b/';f4=P4.forks(B,role,('f164_',));f1={t[0]:t for t in PR.load(B,role)};SV=PR.surv(H=8192,scale=12288);o={}
    def add(n,v,pr): o.setdefault(n,([],[]));o[n][0].append(v);o[n][1].append(pr)
    def cls(u): p=np.zeros(5);[p.__setitem__(2+b[int(x[1:])],p[2+b[int(x[1:])]]+ast[int(x[1:])]) if x[0]=='h' else (p.__setitem__(0,p[0]+akv[ix[x],0]),p.__setitem__(1,p[1]+(akv[ix[x],1] if w==2 else 0))) for x,w in u];return p
    ix={P4.name(i):i for i in range(64)}
    for g,h,n,p,d,_ in f4:
        f8=d['F8'][1];W=SV[np.arange(n,n+len(f8))-(p-1)];z=lambda v:(win(v),float(W@v),np.array([W[a-1:c-1].sum() for a,c in WINS]))
        D={s:v-f8 for s,(m,v) in d.items() if s not in('R','F8')};U={s:cls(d[s][0]['u']) for s in D}
        for s in D:
            q=s if s in 'ABC' or '+' in s else s[0]+s[2:]
            if q[-2:]=='.2': a=s[:-1]+'3';add(q[:-2]+' 3>2',z(D[s]-D[a]),U[s]-U[a])
            else: add(q[:-2]+' 4>3' if q[-2:]=='.3' else 'state '+q if len(q)==1 else q,z(D[s]),U[s])
        t=f1[g];assert t[2]==n
        for u in F.units()['groups']:
            if u['name'] not in t[4]: continue
            v=t[4][u['name']][1];add(u['name']+' '+u['mem_band'],z(v[:len(f8)]-f8),cls([[f'h{32*l+x}',0] for l,x in u['heads']]))
    return {k:(v[0],np.mean(v[1],0)) for k,v in o.items()}
def fitk(R,groups,pick=None):
    """[class, window]; groups = list of (class columns, row names)"""
    K=np.ones((5,len(WINS)))
    for col,nm in groups:
        for j in range(len(WINS)):
            m=np.array([np.nanmean([x[0][j] for x in (R[n][0] if pick is None else [R[n][0][i] for i in pick])]) for n in nm]);X=np.array([[R[n][1][c].sum() for c in col] for n in nm]);tot=X.sum(1);ok=tot>3e-5;s=np.sqrt(tot[ok]);k=nnls(X[ok]/s[:,None],m[ok]/s)[0]
            for c,v in zip(col,k): K[c,j]=max(v,0.)
    return K
def models(R,pick=None):
    kv=[k for k in R if k[0] in 'KV' and '+' not in k];st=[k for k in R if k[0]=='g' or k.startswith('state')];a=[([[0]],[k for k in kv if k.endswith('4>3')]),([[1]],[k for k in kv if k.endswith('3>2')])];return dict(one=np.ones((5,len(WINS))),abc=fitk(R,a+[([[2,3,4]],st)],pick),mem=fitk(R,a+[([[2],[3],[4]],st)],pick))
def show(R,M,what,nb=2000):
    r=np.random.default_rng(7);print(f'\n{what}: measured over forecast [95 %, texts resampled]; first the 2,048 tokens the price covers without any constant, then the whole damage (weights S) under each model');bad={m:[] for m in M}
    for n,(v,pr) in R.items():
        if pr.sum()<3e-5: continue
        L=np.array([b-a for a,b in WINS[:4]]);d=np.array([x[0][:4]@L for x in v]);t=np.array([x[1] for x in v]);ix=r.integers(0,len(v),(nb,len(v)));c=lambda a,b:f'{a.mean()/b.mean():5.2f} [{np.percentile(a[ix].mean(1)/b[ix].mean(1),2.5):.2f}, {np.percentile(a[ix].mean(1)/b[ix].mean(1),97.5):.2f}]';f={m:np.array([sum(pr[q]*(K[q]@x[2]) for q in range(5)) for x in v]) for m,K in M.items()};print(f'  {n:12} {c(d,np.full(len(v),pr.sum()*2047))} | '+' | '.join(f'{m} {c(t,f[m])}' for m in M)+f' | {t.mean():6.2f} nats');[bad[m].append(abs(np.log(max(t.mean(),1e-3)/f[m].mean()))) for m in M]
    print('  typical miss (median |log| over the rows, as a factor):',{m:round(float(np.exp(np.median(v))),2) for m,v in bad.items()},'largest',{m:round(float(np.exp(max(v))),2) for m,v in bad.items()})
def prices(anyp):
    assert anyp or P4.whole(),'p164h has not all 32 texts';Z=P4.prices();return Z['st'].mean((0,1)),Z['kv'].mean((0,1)),Z['src']
def fit(anyp=False,out=OUT):
    ast,akv,src=prices(anyp);b=bands();R=rows('fit',ast,akv,b);M=models(R);r=np.random.default_rng(5);h=np.arange(16);BS=[models(R,r.integers(0,16,16)) for _ in range(300)];print('source of the prices:',src,'| k by delay',[f'{a}-{c-1}' for a,c in WINS])
    for m in('abc','mem'):
        for c in range(5 if m=='mem' else 3): q=np.percentile([x[m][c] for x in BS],(2.5,97.5),axis=0);print(f'  {m} {CL[c] if c<2 or m=="mem" else "state":7}',' '.join(f'{v:.2f} [{l:.2f}, {u:.2f}]' for v,l,u in zip(M[m][c],*q)))
    show(R,M,'FIT texts');show(rows('test',ast,akv,b),M,'WITHHELD texts, used before: told only');np.savez(out,a_st=ast,a_kv=akv,band=b,width=F.units()['width'],src=src,**{'K_'+m:v for m,v in M.items()},**{'B_'+m:np.array([x[m] for x in BS]) for m in('abc','mem')})
def load(f=OUT): return dict(np.load(f))
class Price:
    def __init__(s,P,p,S,model='mem',K=None):
        s.P,s.p,s.S=P,p,np.asarray(S,float);K=P['K_'+model] if K is None else K;x=np.log2(np.arange(1,len(S)+1));m=np.log2([(a*(b-1))**.5 for a,b in WINS]);s.pr=np.array([np.interp(x,m,k) for k in K])
    def G(s,n): v=s.S[n-s.p+1:];return s.pr[:,:len(v)]@v
    def st(s,n): return s.P['a_st']*s.G(n)[2+s.P['band']]
    def kv(s,n): return s.P['a_kv']*s.G(n)[:2]
if __name__=='__main__': fit('--any' in sys.argv,OUT if '--any' not in sys.argv else os.path.join('/login-scratch/claude-9112/s/745504671245/scratchpad','refit_any.npz'))
