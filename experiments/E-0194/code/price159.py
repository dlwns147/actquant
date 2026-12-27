"""price159.py = price158.py with the amendment of 12-27 17:29 (new name because an older price158.py lies on gs14; use only this one). (host or gs14 container, numpy only): step 157b / 158, from the fork records OUT.r157.npz of specs f158_XX to prices.
  fit [--dir B] [--out F]   reads the FIT texts only -> F (default price159.npz in this code folder, so that gs14cpu.sh can push it) and prints: d by delay and unit with 95 % intervals (texts resampled), order of the units per freed byte at a few tokens, stationarity, the signed form's checks
  synth DIR [SEED [NOISE]]  writes fake records for all specs with KNOWN prices into DIR (tests)            test   recovers those prices, checks C against the plain double sum
DEFINITIONS. Event at n cached tokens; the read at position q >= n is the first under other bits: delay u = q - n + 1 = 1, 2, ..; written index of the token it predicts s = q - (prompt - 1), as read157.py. d(u) = KL(R || fork) there, nats.
  d_i(u)   mean over texts in windows of delay WINS, joined linearly in log2 u at the windows' middles, flat outside. Flat BEYOND the last measured delay (7,168 at the early event, 4,096 at the late one): an assumption wherever a schedule asks for longer delays (printed)
           A window is used only where the text fills at least half of it. State groups: one curve for both times ('pool', the frozen formula: delay only); --bytime keeps two and goes linearly in log t between them. KV: one curve for each time and age; between ages linear in log age, flat outside; then the two times averaged (or by time)
           second cut given the first = KL(b@2) - KL(b@3) of the same text; can come out below 0: then 0 is used and counted
  C_i(t) = sum over u >= 1 of S(t - prompt + u) d_i(u), to the horizon; S(s) = share of the class's originals that write more than s tokens (read157.py's S). Per freed byte: C / B. Prices are of the fork's whole unit: a group of heads; a PAIR of blocks (one block = half)
ISOLATED score (amendment 12-27 17:29, partner p84), Price(.., fixed=True): the same curves, the same KV age interpolation, only the weights S(t - prompt + u) of C replaced by ONE delay distribution q(u) for every event. q = mean over the 16 fit texts of S(t - prompt + u) / its sum at the text's own event (lengths of N8 scaled to 8,192;
         no KL enters the choice); kept as P['iso'], its weights on the windows. A unit's isolated score no longer knows how much text is left; it only ranks (its unit is a mean KL a token, not nats a text)
FORMS  plain: damage of a set = sum of d_i.   signed (step 103's (sum of signed products)^2): the records hold no gradients, but they hold log p of the text's token in every row, so x_i(token) = log p_R - log p_i is one signed number a unit and token, and for tokens drawn from R the mean of x^2 is 2 KL to second
  order. Damage of a set = 1/2 (sum x_i)^2 averaged with weight S, times KAPPA (KL over 1/2 x^2, all fit rows together). LIMITS: (1) the 32 texts were drawn by a sampler from the exact state, not from R: KAPPA shows by how much that matters; (2) cross terms are measured only between units of ONE text at ONE time;
  between units lowered at different tokens the correlation is taken as constant; between two pairs of blocks of the same age it was never measured (the mean between ages stands in)"""
import os,sys,glob,json,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(HERE)
import forks158 as F
MK=F.MK;D=F.D+'E-0194/';OUT=os.path.join(HERE,'price159.npz');LENS=json.load(open(os.path.join(HERE,'lens159.json')));WINS=((1,65),(65,257),(257,513),(513,1025),(1025,2049),(2049,4097),(4097,7169));NW=len(WINS);MID=np.array([(a*(b-1))**.5 for a,b in WINS]);NG=15;CUT={3:0,2:1};KEYS=('pool','st','kv','ages','t','bytes','iso')
def surv(c='N8',H=12288,scale=None):
    """S(s), s = 0 .. H - 1; scale = the class's own token limit when its lengths are to be shrunk to H (read157.py: N8, 12,288 -> 8,192)"""
    l=np.sort(np.array(LENS[c]['len'])*(H/scale if scale else 1.));return 1-np.searchsorted(l,np.arange(H),side='right')/len(l)
def load(B,role):
    """[(group, time, event n, prompt, {arm: (fork info, KL by delay, x by delay)}, S by delay)]; only texts of this role are looked at"""
    S=surv(H=8192,scale=12288);o=[]
    for f in sorted(glob.glob(F.R+'f158_*.json')):
        X=json.load(open(f))['rows']
        if not any(x['meta']['fork']['role']==role for x in X): continue
        q=os.path.join(B,os.path.basename(f)[:-5]+'.jsonl.r157.npz')
        if not os.path.exists(q): raise SystemExit(f'not complete: {q}')
        z=np.load(q);kl,lp=z['kl'],z['lp'];assert z['rids'].tolist()==[x['rid'] for x in X]
        for g in dict.fromkeys(x['group'] for x in X):
            r=[i for i,x in enumerate(X) if x['group']==g];k=X[r[0]]['meta']['fork']
            if k['role']!=role: continue
            p=len(X[r[0]]['prompt_ids']);e=p-1+X[r[0]]['n_end'];n=k['t'];R=next(i for i in r if X[i]['meta']['arm']=='R');a={}
            for i in r:
                assert np.isfinite(kl[i,p-1:e]).all() and not kl[i,p-1:n].any(),(X[i]['rid'],'not R before its event')
                if i!=R: a[X[i]['meta']['arm']]=(X[i]['meta']['fork'],kl[i,n:e].astype(float),lp[R,n:e].astype(float)-lp[i,n:e])
            assert len(a)==24;s=np.arange(n,e)-(p-1);o.append((g,k['h'],n,p,a,S[s]))
    return o
def wins(v): return np.array([v[a-1:b-1].mean() if len(v)>=a-1+(b-a)/2 else np.nan for a,b in WINS])
def tables(T):
    """st [text, group, window], kv [text, cut, age, window], time of each text; NaN = not measured"""
    st=np.full((len(T),NG,NW),np.nan);kv=np.full((len(T),2,F.NAGE,NW),np.nan)
    for i,(_,h,n,p,a,_) in enumerate(T):
        for f,k,_ in a.values():
            if f['b'] is None: st[i,f['g']]=wins(k)
            elif f['g'] is None and f['w']==3: kv[i,0,f['b']]=wins(k)
            elif f['g'] is None: kv[i,1,f['b']]=wins(k-a[f"b{f['b']}w3"][1])
    return st,kv,np.array([t[1] for t in T])
def nmean(v,w=None):
    """mean over texts (axis 0), weights = times a text was drawn"""
    m=np.isfinite(v);w=np.ones(len(v)) if w is None else w;w=w.reshape(-1,*[1]*(v.ndim-1));n=(m*w).sum(0);return np.where(n>0,np.where(m,v,0).__mul__(w).sum(0)/np.maximum(n,1e-9),np.nan)
def fill(d):
    """empty late windows (late event) = the last measured one"""
    d=d.copy()
    for w in range(1,NW): d[...,w]=np.where(np.isfinite(d[...,w]),d[...,w],d[...,w-1])
    return d
def curves(st,kv,h,w=None):
    g=lambda a,t:nmean(a[h==t],None if w is None else w[h==t]);e=fill(g(st,0));gr=np.clip(np.where(e[:,-2]>0,e[:,-1]/np.where(e[:,-2]>0,e[:,-2],1),1),.5,3)
    def last(d): d=fill(d);d[:,-1]=d[:,-2]*gr;return d      # delays 4,097 to 7,168 are seen only in the early texts: their growth is taken, not their level (texts differ in level)
    return dict(pool=last(nmean(st,w)),st=np.stack([e,last(g(st,1))]),kv=np.stack([fill(g(kv,t)) for t in(0,1)]))
def basis(H):
    x=np.log2(np.arange(1,H+1));m=np.log2(MID);j=np.clip(np.searchsorted(m,x)-1,0,NW-2);f=np.clip((x-m[j])/(m[j+1]-m[j]),0,1);A=np.zeros((H,NW));A[np.arange(H),j]=1-f;A[np.arange(H),j+1]+=f;return A      # d(u) = A @ windows
def iso(E,S):
    """weights of the one fixed delay distribution on the windows; E = [(event, prompt)]"""
    A=basis(len(S));o=[]
    for n,p in E: v=S[int(n)-int(p)+1:];o.append(v@A[:len(v)]/v.sum())
    return np.mean(o,0)
def prices(z): return {k:z[k] for k in KEYS}
class Price:
    """P = dict(pool [group, window], st [time, group, window], kv [time, cut, age, window], ages [time, age], t [time], bytes [group]); class of texts by S, H = its token limit"""
    def __init__(s,P,p,S,bytime=False,fixed=False):
        s.p,s.S,s.H=p,np.asarray(S,float),len(S);s.P={k:np.asarray(v,float) for k,v in P.items()};s.by=bytime;s.neg=int((s.P['kv']<0).sum()+(s.P['pool']<0).sum());s.B=s.P['bytes'];s._c={};s.fixed=fixed;s.A=basis(s.H)
    def W(s,n):
        """sum over u of S(n - prompt + u) A[u, window]: C of any curve = W @ windows. Kept"""
        if s.fixed: return s.P['iso']
        if n not in s._c: a=n-s.p+1;v=s.S[max(a,0):];s._c[n]=v@s.A[max(-a,0):max(-a,0)+len(v)] if a<s.H else np.zeros(NW)
        return s._c[n]
    def tw(s,n): a,b=np.log2(s.P['t']);f=float(np.clip((np.log2(max(n,1))-a)/(b-a),0,1)) if s.by else .5;return np.array([1-f,f])
    def state(s,n): d=np.tensordot(s.tw(n),s.P['st'],1) if s.by else s.P['pool'];return np.maximum(d,0)@s.W(n)      # [group]
    def kvd(s,n,age):
        """[2 cuts, window], one BLOCK"""
        o=0
        for t,f in enumerate(s.tw(n)):
            x=np.log2(s.P['ages'][t]);q=np.log2(max(age,1));j=int(np.clip(np.searchsorted(x,q)-1,0,len(x)-2));g=float(np.clip((q-x[j])/(x[j+1]-x[j]),0,1));o=o+f*((1-g)*s.P['kv'][t,:,j]+g*s.P['kv'][t,:,j+1])
        return np.maximum(o,0)/2
    def kv(s,n,b): return s.kvd(n,n-128*(b+1))@s.W(n)      # [first cut, second cut given the first] of block b at n
    def free(s):
        """the ranking WITHOUT horizon: mean damage a token over the measured delays (tokens alike, both times pooled), per freed byte; one number a unit: groups, [cut, age]"""
        w=np.array([b-a for a,b in WINS],float);w/=w.sum();return np.maximum(s.P['pool'],0)@w/s.B,np.maximum(s.P['kv'].mean(0),0)@w/np.array([2*(F.HB[4]-F.HB[3]),2*(F.HB[3]-F.HB[2])])[:,None]
def ages(T): return np.array([[np.mean([t[4][f'b{b}w3'][0]['age'] for t in T if t[1]==h]) for b in range(F.NAGE)] for h in(0,1)])
def gram(T):
    """second moments of x with weight S. Units of a text: 15 groups, 4 first cuts, 4 second cuts given the first (23). -> [text, 23, 23] = 1/2 mean of x_i x_j, KAPPA, KL and 1/2 x^2 of every row"""
    Q=np.full((len(T),23,23),np.nan);kk=[]
    for i,(_,h,n,p,a,S) in enumerate(T):
        V=np.full((23,len(S)),np.nan)
        for f,k,x in a.values():
            kk.append(((k*S).sum()/S.sum(),(x*x*S).sum()/S.sum()/2,(x*S).sum()/S.sum()))
            if f['b'] is None: V[f['g']]=x
            elif f['g'] is None: V[15+4*CUT[f['w']]+f['b']]=x if f['w']==3 else x-a[f"b{f['b']}w3"][2]
        Q[i]=(V*S)@V.T/S.sum()/2
    kk=np.array(kk);return Q,kk[:,0].sum()/kk[:,1].sum(),kk
def corr(Q): d=np.sqrt(np.einsum('tii->ti',Q));c=Q/(d[:,:,None]*d[:,None]);return nmean(c)
def fit(B,out,bytime=False,nb=1000,quiet=False):
    U=F.units();T=load(B,'fit');assert len(T)==16,('fit texts',len(T));st,kv,h=tables(T);c=curves(st,kv,h);Q,ka,kk=gram(T);r=np.random.default_rng(158);BS=[]
    for _ in range(nb): w=np.zeros(16);[np.add.at(w,r.choice(np.nonzero(h==t)[0],(h==t).sum()),1) for t in(0,1)];BS.append(curves(st,kv,h,w))
    P=dict(c,ages=ages(T),t=np.array([np.mean([t[2] for t in T if t[1]==k]) for k in(0,1)]),bytes=np.array([g['bytes'] for g in U['groups']],float),iso=iso([(t[2],t[3]) for t in T],surv(H=8192,scale=12288)));bs={'b_'+k:np.stack([b[k] for b in BS]) for k in c};np.savez(out,**P,**bs,corr=corr(Q),gram=nmean(Q),kappa=ka,gram_t=np.stack([nmean(Q[h==t]) for t in(0,1)]))
    if out==OUT and os.path.isdir(D): import shutil;shutil.copy(out,D+'price158.npz')      # the place mk159.py reads
    if not quiet: show(P,bs,U,ka,kk,corr(Q),st,h,bytime)
    return P
def show(P,bs,U,ka,kk,co,st,h,bytime):
    ci=lambda v:np.percentile(v,(2.5,97.5),axis=0);print('d(u) x 1,000 nats a token, by delay window (95 % interval over texts); unit, both times pooled\n  '+' '*22+'  '.join(f'{a}-{b-1:<14}' for a,b in WINS))
    row=lambda n,d,b:print(f'  {n:20} '+'  '.join(f'{1e3*x:7.3f} [{1e3*l:.2f}, {1e3*u:.2f}]' for x,l,u in zip(d,*ci(b))))
    for i,g in enumerate(U['groups']): row(f"{g['name']} {g['mem_band']} {g['price_rank']}",P['pool'][i],bs['b_pool'][:,i])
    for t in(0,1):
        for c in(0,1):
            for a in range(4): row(f"KV {('4>3','3>2|3')[c]} age {P['ages'][t][a]:.0f} t{t+1}",P['kv'][t,c,a],bs['b_kv'][:,t,c,a])
    print('windows below 0 (set to 0 in C):',int((P['kv']<0).sum()),'of',P['kv'].size);p=60;S=surv();A=Price(P,p,S,bytime);Z=[Price({k:(bs['b_'+k][j] if 'b_'+k in bs else v) for k,v in P.items()},p,S,bytime) for j in range(200)]
    for n in(1152,4096,6144,8192,10240):      # what the queue sees: the oldest and the newest block, all groups, per freed MB
        f=lambda A:np.concatenate([A.state(n)/A.B,A.kv(n,0)/[262144,253952],A.kv(n,F.blk(n)-1)/[262144,253952]])*1e6;c=f(A);l,u=ci(np.array([f(z) for z in Z]));nm=[g['name'] for g in U['groups']]+['KV old 4>3','KV old 3>2','KV new 4>3','KV new 3>2'];print(f'C per freed MB, N8 lengths, prompt {p}, at {n} cached, cheapest first: '+' < '.join(f'{nm[i]} {c[i]:.2f} [{l[i]:.2f}, {u[i]:.2f}]' for i in np.argsort(c)))
    m=np.array([nmean(st[h==t])[:,:6].mean(1) for t in(0,1)]);q=m[1]/m[0];print('stationarity: late / early event, same delays (to 4,096), by group (different texts at the two times; only the SPREAD speaks against one curve a unit):',(q/np.median(q)).round(2).tolist(),'median',round(float(np.median(q)),3))
    print(f'signed form: KAPPA = KL / half the mean square of log p differences, all rows {ka:.3f} (1 = tokens drawn from R and small damage); by row quartiles',np.percentile(kk[:,0]/kk[:,1],(25,50,75)).round(3).tolist());o=~np.eye(23,dtype=bool);b=lambda I,J:float(np.nanmean(co[np.ix_(I,J)][o[np.ix_(I,J)]]));s,k1,k2=range(15),range(15,19),range(19,23);print(f'  mean correlation of the signed effects: state x state {b(s,s):.3f}, state x first cut {b(s,k1):.3f}, state x second cut {b(s,k2):.3f}, first x second {b(k1,k2):.3f}, KV x KV {b(range(15,23),range(15,23)):.3f} (0 = the plain sum is right)')
# ---------------------------------------------------------------- synthetic records
def truth(seed=0):
    """known prices with the shapes expected: a state group builds up with delay, a KV pair does not"""
    r=np.random.default_rng(seed);a=np.exp(r.normal(-7.5,1,15));tau=np.exp(r.uniform(5,8,15));f=lambda n,g,u:a[g]*(1-np.exp(-u/tau[g]))+.1*a[g];k=np.exp(r.normal(-7.3,.3,(2,)));return f,lambda n,c,b,u:k[c]*(1.,1.2,1.5,2.2)[b]*(1+.5*np.exp(-u/300.)),a,tau
def synth(B,seed=0,noise=.5):
    """KL = (text factor) x (sum of the units' d) x (token noise of mean 1); x = signed: every unit has its own random sign path, so units add in the mean"""
    fs,fk,_,_=truth(seed);os.makedirs(B,exist_ok=True);r=np.random.default_rng(seed+1);lk={}
    for f in sorted(glob.glob(F.R+'f158_*.json')):
        X=json.load(open(f))['rows'];n_=max(len(x['prompt_ids'])+x['n_end'] for x in X);kl=np.full((len(X),n_),np.nan,np.float32);lp=np.full((len(X),n_),np.nan,np.float32)
        for i,x in enumerate(X):
            g=x['group'];p=len(x['prompt_ids']);e=p-1+x['n_end'];k=x['meta']['fork'];n=k['t'];lk.setdefault(g,(np.exp(r.normal(0,noise)-noise**2/2),r.gamma(2,.5,n_).astype(float),{}));tf,tn,eps=lk[g];u=np.arange(1,e-n+1);z=lambda k_:eps.setdefault(k_,r.normal(size=n_))[n:e];c=[]
            if x['meta']['arm']!='R':
                if k['g'] is not None: c.append((fs(n,k['g'],u),z(('g',k['g']))))
                if k['b'] is not None: c.append((fk(n,0,k['b'],u),z(('1',k['b']))))
                if k['w']==2: c.append((fk(n,1,k['b'],u),z(('2',k['b']))))
            m=tf*tn[n:e];kl[i,p-1:e]=0;lp[i,p-1:e]=-1;kl[i,n:e]=sum(d for d,_ in c)*m if c else 0;lp[i,n:e]=-1-(sum(np.sqrt(2*d*m)*q for d,q in c) if c else 0)
        np.savez(os.path.join(B,os.path.basename(f)[:-5]+'.jsonl.r157.npz'),kl=kl,lp=lp,rids=np.array([x['rid'] for x in X]))
def test(B):
    synth(B,0,0.);o=os.path.join(B,'price.npz');P=fit(B,o,nb=3,quiet=True);fs,fk,a,tau=truth(0);S=surv();A=Price(P,60,S);u=np.arange(1,12289.)
    e=np.array([P['pool'][g]/[fs(0,g,np.arange(a_,b_)).mean() for a_,b_ in WINS] for g in range(15)]);print('windows of the state groups over the truth (token noise only):',e.min().round(3),'to',e.max().round(3));assert abs(e-1).max()<.15
    e=[A.state(n)[g]/sum(S[n-60+v]*fs(0,g,v) for v in range(1,12288-n+60) if n-60+v<12288) for n in(1152,4096,8192) for g in(0,7,14)];print('C over the double loop with the true d:',np.round(e,3).tolist());assert max(abs(np.array(e)-1))<.15
    z=np.load(o);print('kappa',float(z['kappa']),', mean correlation off the diagonal',float(np.nanmean(z['corr'][~np.eye(23,dtype=bool)])));assert abs(z['kappa']-1)<.05
    q=Price({**P},60,S);n=4096;c=q.W(n)@q.P['pool'][3];d=np.interp(np.log2(u),np.log2(MID),q.P['pool'][3]);assert abs(c-sum(S[n-60+int(v)]*d[int(v)-1] for v in u if n-60+v<12288))<1e-9*abs(c)+1e-12;print('price159 TEST PASS')
if __name__=='__main__':
    v=sys.argv[1:];g=lambda k,d:v[v.index(k)+1] if k in v else d
    if v[0]=='fit': fit(g('--dir',D+'b/'),g('--out',OUT),'--bytime' in v)
    elif v[0]=='synth': synth(v[1],int((v+[0,0])[2]),float((v+[0,0,.5])[3]) if len(v)>3 else .5)
    else: test(v[1])
