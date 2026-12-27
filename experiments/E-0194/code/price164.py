"""price164.py (host or container, numpy): the score of EVERY KV head's K or V (64 units, cuts 4 > 3 and 3 > 2) and EVERY state head (~758, 8 bit > A2's width) by itself, in one unit: nats of output KL still to come
MATHS  x = signed effect of the cut's error on log p of labels drawn from the model, summed over a window (steps 102, 103: closed loop, every write). For such labels E x^2 = e' F e with F the Fisher form of the outputs, and KL = 1/2 e' F e + O(e^3). So KL = 1/2 I: EXPONENT 1 AND CONSTANT 1, no fit, as long as the
  second order holds; writes and units add if their signed effects do not go together (step 110: S over the sum of its own squares 1.04 to 1.21). A square root would need (i) saturation: KL grows like |shift| once the shift of the logits is over 1; measured: tokens with KL > .1 hold 3 % of the damage, so no; or
  (ii) sum then square: (sum of sqrt)^2, effects all in one direction, which is MORE than the sum, not less. What f161 shows instead (fit texts): KL(row) = FLOOR + k 1/2 I, floor 1.6 to 2.0 nats in 2,048 tokens for ANY change (groups priced 0 too), paid once (pairs = sum - floor within 2 %). On log axes that looks like a small exponent
SCORE  C_x(n) = k_mem a_x G_mem(n),  a_x = 1/2 I_x / 2,048 nats a token (mean of texts, label draws and the three s),  G(n) = sum over later tokens u >= 1 of S(n - prompt + u) profile_mem(u). S = share of the class's texts that run longer. FLOOR is told apart: it is the same for all plans from their first cut on
  a_x does not depend on n: step 103's price at s = 2,048, 4,096, 6,144 does not grow with the stored tokens (exponent -.2 to -.3 for K and V, the state falls alike) and keeps its order (state heads Spearman .99, V layers the same order at all three). --timed takes a_x(n) by interpolation in log n, for the test against the fixed ranking
  k_mem, profile_mem: fitted on fit texts by window of delay. State: f161 (15 groups). KV: f164's fit sets; until they are there k and profile of the state stand in (KV = 'borrowed', told)
USE    price164.py fit [--dir B] -> price164.npz       python: P=load(); A=Price(P,prompt,S)"""
import os,sys,glob,json,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(HERE);import as161
F=as161.load('forks158');PR=as161.load('price159');OUT=os.path.join(HERE,'price164.npz');HB={4:17408,3:13312};H2=(9472,9216);PARTS=('0-8','8-16','16-24','24-32');WINS=((1,65),(65,257),(257,1025),(1025,2049),(2049,4097));REF=2048
name=lambda i:f"{'KV'[i//32]}{i%32//4}.{i%4}"
def whole():
    """p164h counts only with all 32 texts (its files grow text by text)"""
    f=[F.D+f'E-0191/out/f/p164h_s0_{p}.npz' for p in PARTS];return all(os.path.exists(x) and len(np.load(x)['rids'])==8 for x in f)
def prices():
    """a_st [s, 768], a_kv [s, 64, 2 cuts] = 1/2 I / 2,048, mean over texts and draws; per text too. Own codec by head if p164h is there, else step 103 by layer / 4"""
    O=F.D+'E-0191/out/f/';new=whole();q='p164h' if new else 'p103_KIVI';g=lambda k:np.mean([np.concatenate([np.load(O+f'{q}_s{s}_{p}.npz')[k] for p in PARTS]) for s in(0,1) if os.path.exists(O+f'{q}_s{s}_24-32.npz')],0).sum(-1)/2/2048
    z=[np.load(O+f'{q}_s0_{p}.npz') for p in PARTS];w=np.array(F.units()['width']);ix=np.array([{2:0,3:1,4:2,6:3,8:4}[int(v)] for v in w]);st=g('st_I').reshape(32,3,768,5)[:,:,np.arange(768),ix];st[:,:,w==8]=0;k=g('kv_I');k=k if new else np.repeat(k[:,:,:,:,None]/4,4,4);k=k.transpose(0,1,3,2,4,5).reshape(32,3,64,5)[...,[1,0]];return dict(st=st,kv=k,s=z[0]['s'],rids=np.concatenate([x['rids'] for x in z]),src=q)
def widths(role=None):
    """a_w [768, widths 2 3 4 6 8] = 1/2 I_w / 2,048 of every state head at EVERY width (mean of texts, s, draws); role 'fit' | 'test' = only the texts of that half (step 164 M: sets are chosen on one half). Same source rule as prices()"""
    O=F.D+'E-0191/out/f/';q='p164h' if whole() else 'p103_KIVI';I=np.mean([np.concatenate([np.load(O+f'{q}_s{s}_{p}.npz')['st_I'] for p in PARTS]) for s in(0,1) if os.path.exists(O+f'{q}_s{s}_24-32.npz')],0).sum(-1)/2/2048;r=[x[:-2] for x in np.concatenate([np.load(O+f'{q}_s0_{p}.npz')['rids'] for p in PARTS])]
    if role: k={z[0]['group']:z[1] for z in F.design()};i=[j for j,x in enumerate(r) if k[x]==role];assert len(i)==16;I=I[i]
    return I.reshape(len(I),I.shape[1],768,5).mean((0,1)),q
def level(T,I,rids,nb=2000):
    """floor and k by window of delay: measured KL of a row = floor + k x a x tokens, over the 15 groups of f161, relative errors; texts resampled"""
    U=F.units()['groups'];R={r[:-2]:i for i,r in enumerate(rids)};a=np.array([[I[R[t[0]],t[1],[32*l+h for l,h in g['heads']]].sum() for g in U] for t in T])
    M=np.array([[[t[4][g['name']][1][u-1:v-1].mean() if len(t[4][g['name']][1])>=(u+v)/2 else np.nan for u,v in WINS] for g in U] for t in T])
    def fit(i):
        o=[]
        for w in range(len(WINS)): j=[x for x in i if np.isfinite(M[x,0,w])];m,s=M[j,:,w].mean(0),a[j].mean(0);o.append(np.linalg.lstsq(np.stack([np.ones(15),s],1)/m[:,None],np.ones(15),rcond=None)[0])
        return np.array(o)
    r=np.random.default_rng(164);n=len(T);B=np.array([fit(r.integers(0,n,n)) for _ in range(nb)]);return fit(range(n)),B
def forks(B,role,pre=('f164_','f164h_'),need=True):
    """rows of the fork specs of step 164: [(group, h, event n, prompt, {set: (u, KL by delay)})]; F8 of the same spec part is taken off later. need: every record has to be there"""
    o=[]
    for q in pre:
        fs=sorted(glob.glob(F.R+q+'[0-9][0-9].json'));pa=[os.path.join(B,os.path.basename(f)[:-5]+'.jsonl.r157.npz') for f in fs]
        if not fs or not all(os.path.exists(x) for x in pa):
            if need: raise SystemExit(f'not complete, nothing is read: {q}')
            continue
        for f,x in zip(fs,pa):
            X=json.load(open(f))['rows'];z=np.load(x);assert z['rids'].tolist()==[y['rid'] for y in X];kl=z['kl']
            for g in dict.fromkeys(y['group'] for y in X):
                i=[j for j,y in enumerate(X) if y['group']==g];k=X[i[0]]['meta']['fork']
                if k['role']!=role: continue
                p=len(X[i[0]]['prompt_ids']);e=p-1+X[i[0]]['n_end'];n=k['t'];d={}
                for j in i:
                    m=X[j]['meta']['fork'];v=kl[j].astype(float);assert np.isfinite(v[p-1:e]).all() and not v[p-1:n].any(),(X[j]['rid'],'not R before its event');d[m['set']]=(m,v[n:e])
                assert not d['R'][1].any() and 'F8' in d;o.append((g,k['h'],n,p,d,q))
    return o
def vec(u,ast,akv):
    """[(name, width)] -> (state price, KV price), nats a token"""
    a=b=0.
    for x,w in u:
        if x[0]=='h': a+=ast[int(x[1:])]
        elif x[0] in 'KV': l,h=x[1:].split('.');i=32*(x[0]=='V')+4*int(l)+int(h);b+=akv[i,0]+(akv[i,1] if w==2 else 0.)
    return a,b
def fitkv(B,Z,nb=2000):
    """k of the KV by window of delay: rows with KV only, minus F8 of their text, on the price of the same rows (means of all texts); no intercept: F8 is the floor"""
    T=forks(B,'fit',need=False)
    if not T: return None
    ast,akv=Z['st'].mean((0,1)),Z['kv'].mean((0,1));w=lambda v:np.array([v[a-1:b-1].mean() if len(v)>=(a+b)/2 else np.nan for a,b in WINS]);A=[[(vec(m['u'],ast,akv)[1],w(v)-w(t[4]['F8'][1])) for s,(m,v) in t[4].items() if s[:2] in('Ka','Kb','Va','Vb','Kh','Vh') and '+' not in s] for t in T];r=np.random.default_rng(165);n=len(T);G=sorted({t[0] for t in T});ix=[[i for i,t in enumerate(T) if t[0]==g] for g in G]
    def f(q): x=np.array([y[0] for i in q for y in A[i]]);m=np.array([y[1] for i in q for y in A[i]]);ok=np.isfinite(m);return np.where(ok,m,0).sum(0)/(ok*x[:,None]).sum(0)
    return f(range(n)),np.array([f([i for j in r.integers(0,len(G),len(G)) for i in ix[j]]) for _ in range(nb)])
def fit(B,out=OUT):
    Z=prices();T=PR.load(B,'fit');assert len(T)==16;c,b=level(T,Z['st'],Z['rids']);l,u=np.percentile(b,(2.5,97.5),axis=0);print('source of the prices:',Z['src'],'| state, f161 fit texts; by delay: floor x 1,000 nats a token, k (1 = the maths)')
    for w,(x,y) in enumerate(WINS): print(f'  {x}-{y-1}: floor {1e3*c[w,0]:.3f} [{1e3*l[w,0]:.3f}, {1e3*u[w,0]:.3f}]  k {c[w,1]:.3f} [{l[w,1]:.3f}, {u[w,1]:.3f}]')
    q=fitkv(B,Z);kk=c[:,1] if q is None else q[0]
    if q is not None: l,u=np.percentile(q[1],(2.5,97.5),axis=0);print('KV, f164 fit texts, k by delay:',' '.join(f'{a:.3f} [{b:.3f}, {d:.3f}]' for a,b,d in zip(kk,l,u)))
    np.savez(out,a_st=Z['st'].mean(0),a_kv=Z['kv'].mean(0),s=Z['s'],k_st=c[:,1],k_kv=kk,floor=c[:,0],kv_from='borrowed' if q is None else 'f164',src=Z['src'],width=F.units()['width']);q is None and print('KV: k and profile borrowed from the state until f164 is in')
def load(f=OUT): return dict(np.load(f))
class Price:
    """C of all units at any n: st(n) [768], kv(n) [64, 2]. kk = factor on the KV memory's constant (sensitivity)"""
    def __init__(s,P,p,S,timed=False,kk=1.):
        s.P,s.p,s.S,s.timed=P,p,np.asarray(S,float),timed;H=len(S);x=np.log2(np.arange(1,H+1));m=np.log2([(a*(b-1))**.5 for a,b in WINS]);s.pr=[np.interp(x,m,np.maximum(P[k],0))*f for k,f in(('k_st',1.),('k_kv',kk))]
    def G(s,n): a=n-s.p+1;v=s.S[a:];return [float(v@q[:len(v)]) for q in s.pr]
    def a(s,k,n):
        A=s.P[k];A=A.reshape(len(A),-1)
        if not s.timed: return A.mean(0).reshape(s.P[k].shape[1:])
        x=np.log(np.asarray(s.P['s'],float));return np.array([np.interp(np.log(max(n,1)),x,A[:,i]) for i in range(A.shape[1])]).reshape(s.P[k].shape[1:])
    def st(s,n): return s.a('a_st',n)*s.G(n)[0]
    def kv(s,n): return s.a('a_kv',n)*s.G(n)[1]
if __name__=='__main__': v=sys.argv[1:];fit(v[v.index('--dir')+1] if '--dir' in v else PR.D+'b/')
