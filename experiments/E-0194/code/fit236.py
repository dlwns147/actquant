"""fit236.py pack|synth (host: writes pack236.npz) then fit236.py fit OUT (gs14 CPU, beside pack236.npz): prices of every state head at 6, 4, 3, 2 bit and every KV head at 3, 2 bit from step 236's random joint cuts. For text t, row r: FK_rt = s_t * (sum of prices of what is down + f)^g; s_t free a text, g one number, prices >= 0 and rising as the width falls (increments exp(u)).
u = width mean + layer x width + forget-quarter x width + slope x log(X's own price increment) + head x width, each block with its ridge; loss = squared error of log FK, text means taken out. Ridges and forms chosen by left-out TEXTS (8 folds) only. Then, never in the fit: the 17 sets of step 235 (rule in mk236.py). -> fit236.txt, fit236.npz"""
import json,sys,os,glob,numpy as np;from scipy.optimize import minimize;from scipy.stats import spearmanr
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';W=(6,4,3,2);H=os.path.dirname(os.path.abspath(__file__));MO=sys.argv[1];rng=np.random.default_rng(0);out=[]
def say(*a): s=' '.join(map(str,a));print(s,flush=True);out.append(s)
if MO!='fit':
    import sched179 as S
    x,_=S.load(S.O+'p179h_k1');st,kv=S.prices(x,np.arange(32));st=st[:,[3,2,1,0]];gx=np.log(np.maximum(np.diff(np.c_[np.zeros(768),st],axis=1),1e-9));kv=np.asarray(kv);gk=np.log(np.maximum(kv,1e-9))
    P=lambda a:json.load(open(D+f'E-0191/specs/q179c50V_j{a}1.json'))['rows'][0]['meta']['tab'][0][1]['v'][0];SX={a:P(a) for a in 'AWGQPVDFCJKLSTUYZ'};qt=np.ones(768,int);qt[SX['A'][2]]=0;qt[SX['C'][2]]=2;qt[SX['D'][2]]=3
    def vec(E):
        c=np.zeros((768,4),bool);k=np.zeros((64,2),bool)
        for e in E:
            for b,_,h in e.get('v',[]): c[h]=[w>=b for w in W]
            for t,l,h,b in e.get('l',[]): k[32*(t=='V')+4*l+h]=[1,b<3]
        return np.r_[c.ravel(),k.ravel()]
    R=[]
    for f in sorted(glob.glob(D+'E-0191/specs/q179c50V_m[1-9]*.json')):
        j=f.split('_')[-1][:-5];o=D+f'E-0194/b/q179c50V_{j}.jsonl'
        if MO!='synth' and not os.path.exists(o+'.sx.npz'): say('missing',j);continue
        z=None if MO=='synth' else np.load(o+'.sx.npz')
        for r in json.load(open(f))['rows']:
            if r['meta']['ref']: continue
            T=r['meta']['tab'];p=len(r['prompt_ids']);N=r['n_end'];last=(p+N-1)//128*128;E=[e for t,e in T if t!=last]
            if not E: continue
            t0=T[0][0]-p;R.append((r['group'],vec(E),None if MO=='synth' else float(z[r['rid']][t0:,2].sum())))
    G=sorted({r[0] for r in R});gi=np.array([G.index(r[0]) for r in R]);C=np.array([r[1] for r in R],np.float32)
    if MO=='synth': tr=np.exp(np.r_[(gx*.3+rng.normal(0,.7,gx.shape)+np.linspace(1.5,-1.5,24).repeat(32)[:,None]).ravel(),(gk*.3-2).ravel()]);y=np.log((C@tr)**.7*np.exp(rng.normal(0,.5,len(G)))[gi]*np.exp(rng.normal(0,.2,len(R))))
    else: v=np.array([r[2] for r in R]);say(len(R),'rows',len(G),'texts; FK a row: quantiles',np.quantile(v,(0,.1,.5,.9,1)).round(1).tolist());y=np.log(np.maximum(v,.5))
    if MO=='pack': F=json.load(open('../forecast235.json'))['FK'];t=json.load(open('../truth235.json'))
    else: F=t={a:0 for a in SX}
    np.savez_compressed(H+'/pack236.npz',C=C,y=y,gi=gi,gx=gx,gk=gk,st=st,qt=qt,tr=tr if MO=='synth' else 0,A=list(SX),V=np.array([vec([dict(v=[SX[a]])]) for a in SX]),F=[F[a] for a in SX],t=[t[a] for a in SX],say=out)
    sys.exit()
Z=np.load(H+'/pack236.npz');C,y,gi,gx,gk,st,qt,tr=[Z[k] for k in('C','y','gi','gx','gk','st','qt','tr')];SY=tr.ndim>0;out=Z['say'].tolist();G=range(int(gi.max())+1);[print(l) for l in out];from multiprocessing import Pool
one=lambda i,n:np.eye(n)[i]
hs=np.arange(768).repeat(4);wi=np.tile(np.arange(4),768);ku=np.arange(64).repeat(2);kw=np.tile(np.arange(2),64)
def design(form):
    B=[one(wi,4)];lam=[np.full(4,1e-4)];K=[one(kw,2)];lk=[np.full(2,1e-4)]
    z=(gx-gx.mean(0)).ravel()[:,None]
    if form=='xprice': z=gx.ravel()[:,None]
    if form in('x','grad','full'): B.append(z*one(wi,4));lam.append(np.full(4,1e-3));K.append((gk-gk.mean(0)).ravel()[:,None]);lk.append(np.full(1,1e-3))
    if form in('layer','grad','full'): B+=[one(hs//32*4+wi,96),one(qt[hs]*4+wi,16)];lam+=[np.full(96,.3),np.full(16,.3)];K.append(one(ku//4*2+kw,32));lk.append(np.full(32,.3))
    a=np.concatenate(B,1);b=np.concatenate(K,1);X=np.zeros((3200,a.shape[1]+b.shape[1]));X[:3072,:a.shape[1]]=a;X[3072:,a.shape[1]:]=b;return X.astype(np.float32),np.concatenate(lam+lk)
def fit(form,lh,tr,it=300):
    X,lam=design(form);n=X.shape[1];hd=form=='full';c=C[tr];yy=y[tr];g=np.unique(gi[tr],return_inverse=True)[1];m=np.bincount(g);cen=lambda v:v-(np.bincount(g,v)/m)[g];yc=cen(yy)
    if form=='xprice': u0=np.r_[gx.ravel(),gk.ravel()]
    def fg(z):
        ga=np.exp(z[0]);b=z[1:1+n];e=z[1+n:];u=np.clip((X@b+(e if hd else 0)),-20,12);q=np.exp(u);s=c@q+1e-3;r=cen(ga*np.log(s))-yc;dr=cen(r);L=(r*r).sum()+(lam*b*b).sum()+.1*(z[0]+.3)**2;gs=2*dr*ga/s;gu=(c.T@gs)*q
        gz=[np.array([2*(dr*ga*np.log(s)).sum()+.2*(z[0]+.3)]),X.T@gu+2*lam*b]
        if hd: L+=lh*(e*e).sum();gz.append(gu+2*lh*e)
        return float(L),np.concatenate(gz).astype(float)
    z=np.zeros(1+n+(3200 if hd else 0));z[0]=-.3;o=minimize(fg,z,jac=True,method='L-BFGS-B',options=dict(maxiter=it));z=o.x;u=X@z[1:1+n]+(z[1+n:] if hd else 0);return np.exp(z[0]),np.exp(np.clip(u,-20,12))
def pred(m,c): return m[0]*np.log(c@m[1]+1e-3)
XP=(None,np.r_[np.exp(gx).ravel(),np.exp(gk).ravel()]);BY=np.r_[np.tile(-np.diff([19008,14912,10816,8768,7488]),768),np.full(128,4096*40.)]
fo=rng.permutation(len(G))%8
def score(name,p):
    a=[];r2=[]
    for g in range(len(G)):
        i=gi==g;a.append(spearmanr(p[i],y[i])[0]);r2.append(((y[i]-y[i].mean()-p[i]+p[i].mean())**2).sum())
    t=sum(((y[gi==g]-y[gi==g].mean())**2).sum() for g in range(len(G)));say(f'{name:24s} left-out texts: rank a text {np.mean(a):.3f}, share of log-variance {1-sum(r2)/t:.3f}, rms log error {np.sqrt(sum(r2)/len(y)):.3f}');return sum(r2)
base={}
for n,q in(('bytes',BY),("X's price",XP[1])):
    p=np.zeros(len(y))
    for f in range(8):
        te=fo[gi]==f;l=np.log(C@q+1e-9);l0=l.copy();ym=np.zeros(len(y))
        for g in range(len(G)): i=gi==g;l0[i]-=l0[i].mean();ym[i]=y[i]-y[i].mean()
        p[te]=(l0[~te]@ym[~te])/(l0[~te]@l0[~te])*l[te]
    base[n]=score(n+' (one power)',p)
best=(1e9,)
for form,lh in(('w',0),('x',0),('layer',0),('grad',0),('full',3),('full',1),('full',.3),('full',.1)):
    p=np.zeros(len(y))
    with Pool(8) as po:
        for f,m in enumerate(po.starmap(fit,[(form,lh,np.where(fo[gi]!=f)[0]) for f in range(8)])): te=fo[gi]==f;p[te]=pred(m,C[te])
    s=score(f'{form} ridge {lh}',p);best=min(best,(s,form,lh))
say('chosen',best[1:]);m=fit(best[1],best[2],np.arange(len(y)),800);q=m[1];say('power',round(float(m[0]),3));th=q[:3072].reshape(768,4).cumsum(1);tk=q[3072:].reshape(64,2).cumsum(1)
say('median price by width 6 4 3 2:',np.median(th,0).round(4).tolist(),'mean',th.mean(0).round(4).tolist());[say('layers',a,'to',a+3,'mean',th[a*32:a*32+128].mean(0).round(3).tolist()) for a in range(0,24,4)];say('KV mean 3, 2 bit: K',tk[:32].mean(0).round(3).tolist(),'V',tk[32:].mean(0).round(3).tolist())
if SY: say('synthetic: rank of true prices recovered, a width:',[round(spearmanr(th[:,i],tr[:3072].reshape(768,4).cumsum(1)[:,i])[0],2) for i in range(4)],'X itself',[round(spearmanr(st[:,i],tr[:3072].reshape(768,4).cumsum(1)[:,i])[0],2) for i in range(4)]);sys.exit()
A=Z['A'].tolist();F={'FK':dict(zip(A,Z['F']))};t=dict(zip(A,Z['t']));V=dict(zip(A,Z['V'].astype(float)))
for n,f in(('new',lambda v:v@q),("X",lambda v:v@XP[1]),('bytes',lambda v:v@BY)):
    p={a:float(f(V[a])) for a in V};U='JKLSTUYZ'
    say(f'{n:6s} 17 sets: against FK {spearmanr([p[a] for a in V],[F["FK"][a] for a in V])[0]:.3f} (unseen 8: {spearmanr([p[a] for a in U],[F["FK"][a] for a in U])[0]:.3f}), against loss of right {spearmanr([p[a] for a in V],[-t[a] for a in V])[0]:.3f} ({spearmanr([p[a] for a in U],[-t[a] for a in U])[0]:.3f}) |',' '.join(f'{a}:{p[a]:.3g}' for a in sorted(p,key=p.get)))
O=sys.argv[2];l=fit('layer',0,np.arange(len(y)),800)[1];np.savez(O+'.npz',lstate=l[:3072].reshape(768,4).cumsum(1),lkv=l[3072:].reshape(64,2).cumsum(1),state=th,kv=tk,power=m[0],form=str(best[1:]));open(O+'.txt','w').write('\n'.join(out)+'\n')
