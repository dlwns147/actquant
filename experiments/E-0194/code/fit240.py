"""fit240.py pack (host: pack240.npz) | fit OUT (gs14 CPU, 8 processes): prices of every state head at exactly 6, 4, 3, 2 bit and KV head at 3, 2 bit, from ALL paired replays at hand: 236a (crude masks), 240a (on X's path), 236b and 239 (their 40 texts count as used). log FK = log s_t + log(f + (sum of prices)^g). NOT forced to rise as the width falls (step 239)
u = log price = width mean + slope_w x log X's own RAW price (cumulative form off) [+ slope x log build-up of level241 when the files are there] + layer x width + head x width, ridges by left-out texts (8 folds; error read apart for rows below 50 nats, 50 to 300, above)"""
import json,sys,os,glob,numpy as np;from scipy.optimize import minimize;from scipy.stats import spearmanr
H=os.path.dirname(os.path.abspath(__file__));D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';W=(6,4,3,2);MO=sys.argv[1]
def vec(E):
    c=np.zeros((768,4),bool);k=np.zeros((64,2),bool)
    for e in E:
        for b,_,h in e.get('v',[]): c[h]=[w==b for w in W]
        for t,l,h,b in e.get('l',[]): k[32*(t=='V')+4*l+h]=[b==3,b==2]
    return np.r_[c.ravel(),k.ravel()]
if MO=='pack':
    import sched179 as S;x,_=S.load(S.O+'p179h_k1');f=lambda a,b:np.maximum(x[a].mean((0,1)),x[b].mean((0,1)))/2048;st=f('sI','sS')[:,[3,2,1,0]];kv=np.cumsum(f('kI','kS'),1);rows=[]
    for pre,n in(('m',16),('n',8),('o',8),('p',16)):
        for b in range(1,n+1):
            o=D+f'E-0194/b/q179c50V_{pre}{b}.jsonl.sx.npz'
            if not os.path.exists(o): print('missing',pre,b);continue
            z=np.load(o)
            for r in json.load(open(D+f'E-0191/specs/q179c50V_{pre}{b}.json'))['rows']:
                if r['meta']['ref']: continue
                T=r['meta']['tab'];p=len(r['prompt_ids']);last=(p+r['n_end']-1)//128*128;E=[e for t,e in T if t!=last]
                if E: rows.append((r['group'],pre,vec(E),float(z[r['rid']][T[0][0]-p:,2].sum())))
    G=sorted({r[0] for r in rows});L=[np.load(f)['res'] for f in sorted(glob.glob(H+'/../level240_*.npz'))]
    np.savez_compressed(H+'/pack240.npz',C=np.array([r[2] for r in rows],np.float32),v=np.array([r[3] for r in rows]),gi=np.array([G.index(r[0]) for r in rows]),src=np.array([r[1] for r in rows]),lx=np.log(np.maximum(st,1e-9)),lk=np.log(np.maximum(kv,1e-9)),lev=np.mean(L,0) if L else np.zeros(0));print(len(rows),'rows',len(G),'texts; level files',len(L));sys.exit()
from multiprocessing import Pool
Z=np.load(H+'/pack240.npz');C,v,gi,src,lx,lk,lev=[Z[k] for k in('C','v','gi','src','lx','lk','lev')];y=np.log(np.maximum(v,1));T=int(gi.max())+1;out=[]
def say(*a): s=' '.join(map(str,a));print(s,flush=True);out.append(s)
one=lambda i,n:np.eye(n)[i];hs=np.arange(768).repeat(4);wi=np.tile(np.arange(4),768);ku=np.arange(64).repeat(2);kw=np.tile(np.arange(2),64)
zx=lx-lx.mean(0);zl=None
if lev.size: zl=np.log(np.maximum(lev[:,:,3,0]/np.maximum(lev[:,:,1,0],1e-30),1e-6));zl-=zl.mean(0)
def design(form):
    B=[one(wi,4),zx.ravel()[:,None]*one(wi,4)];lam=[np.full(4,1e-4),np.full(4,1e-3)];K=[one(kw,2),(lk-lk.mean(0)).ravel()[:,None]];lk_=[np.full(2,1e-4),np.full(1,1e-3)]
    if 'v' in form and zl is not None: B.append(zl.ravel()[:,None]*one(wi,4));lam.append(np.full(4,.1))
    if 'l' in form: B.append(one(hs//32*4+wi,96));lam.append(np.full(96,.3));K.append(one(ku//4*2+kw,32));lk_.append(np.full(32,.3))
    a=np.concatenate(B,1);b=np.concatenate(K,1);X=np.zeros((3200,a.shape[1]+b.shape[1]));X[:3072,:a.shape[1]]=a;X[3072:,a.shape[1]:]=b;return X.astype(np.float32),np.concatenate(lam+lk_)
def fit(form,lh,tr,it=400):
    X,lam=design(form);n=X.shape[1];hd='h' in form;c=C[tr];g=np.unique(gi[tr],return_inverse=True)[1];m=np.bincount(g);cen=lambda q:q-(np.bincount(g,q)/m)[g];yc=cen(y[tr])
    def fg(z):
        ga,fl=np.exp(z[0]),np.exp(z[1]);b=z[2:2+n];e=z[2+n:];q=np.exp(np.clip(X@b+(e if hd else 0),-20,12));s=c@q+1e-6;pw=s**ga;d=fl+pw;r=cen(np.log(d))-yc;dr=cen(r)*2
        gs=dr*ga*pw/s/d;gu=(c.T@gs)*q;L=(r*r).sum()+(lam*b*b).sum()+.1*(z[0]+.3)**2+.01*z[1]**2;gz=[np.array([(dr*pw*np.log(s)*ga/d).sum()+.2*(z[0]+.3),(dr*fl/d).sum()+.02*z[1]]),X.T@gu+2*lam*b]
        if hd: L+=lh*(e*e).sum();gz.append(gu+2*lh*e)
        return float(L),np.concatenate(gz).astype(float)
    z=np.zeros(2+n+(3200 if hd else 0));kb=n-sum(l.size for l in [np.zeros(2),np.zeros(1)])-(32 if 'l' in form else 0);z[0]=np.log(PW0);z[1]=0;z[2:6]=lx.mean(0)-OFF;z[6:10]=1;z[2+kb:4+kb]=lk.mean(0)-OFF;z[4+kb]=1  # start = X's own price with its one power (12-29 04:26: the old start had slope 0 and stopped at a worse point than X's price, a special case)
    o=minimize(fg,z,jac=True,method='L-BFGS-B',bounds=[(-2.5,1.),(-6.,10.)]+[(-30,30)]*(len(z)-2),options=dict(maxiter=it,maxfun=4*it))  # bounds: an open power overflowed in the line search and stopped fits early (12-29 04:16)
    if not np.isfinite(o.fun): raise ValueError('fit not finite')
    CONV.append((form,o.nit,o.status));z=o.x;return np.exp(z[0]),np.exp(z[1]),np.exp(np.clip(X@z[2:2+n]+(z[2+n:] if hd else 0),-20,12))
CONV=[];_q=np.exp(np.r_[lx.ravel(),lk.ravel()]) if MO=='fit' else 0;_l=np.log(C@_q+1e-9) if MO=='fit' else 0;_c=lambda x:x-(np.bincount(gi,x)/np.bincount(gi))[gi];PW0=float((_c(_l)*_c(y)).sum()/(_c(_l)**2).sum()) if MO=='fit' else 0;OFF=0. if MO!='fit' else float(np.median(_l)-np.log(np.median(v))/PW0)
pred=lambda m,c:np.log(m[1]+(c@m[2]+1e-6)**m[0])
if __name__=='__main__':
    fo=np.random.default_rng(0).permutation(T)%8;say(len(y),'rows',T,'texts by source',{s:int((src==s).sum()) for s in 'mnop'},'KL quantiles',np.quantile(v,(0,.1,.5,.9,1)).round(1).tolist())
    def score(n,p):
        r=np.zeros(len(y))
        for g in range(T): i=gi==g;r[i]=y[i]-y[i].mean()-p[i]+p[i].mean()
        rk=np.mean([spearmanr(p[(gi==g)&(src=='p')],y[(gi==g)&(src=='p')])[0] for g in range(T) if ((gi==g)&(src=='p')).sum()>5]) if (src=='p').any() else np.nan;f=lambda i:np.sqrt((r[i]**2).mean());say(f'{n:22s} left-out texts: rms log error {f(v>0):.3f}; below 50 nats {f(v<50):.3f}, 50-300 {f((v>=50)&(v<300)):.3f}, above {f(v>=300):.3f}; on-path rows {f(src=="p") if (src=="p").any() else 0:.3f}, rank a text {rk:.3f}');return (r**2).sum()
    q=np.exp(np.r_[lx.ravel(),lk.ravel()]);l=np.log(C@q+1e-9);score("X's price (one power)",np.polyfit(l,y,1)[0]*l);best=(1e9,);F=[('x',0),('xl',0),('xlh',3),('xlh',1),('xlh',.3)]+([('xv',0),('xlv',0),('xlvh',1),('xlvh',.3)] if zl is not None else [])
    if os.environ.get('FORMS'): F=[x for x in F if ('v' in x[0])==(os.environ['FORMS']=='v')]
    for form,lh in F:
        p=np.zeros(len(y))
        with Pool(8) as po:
            for f,m in enumerate(po.starmap(fit,[(form,lh,np.where(fo[gi]!=f)[0]) for f in range(8)])): i=fo[gi]==f;p[i]=pred(m,C[i])
        s=score(f'{form} ridge {lh}',p);best=min(best,(s,form,lh))
    say('chosen',best[1:]);g,f,q=fit(best[1],best[2],np.arange(len(y)),1000);th=q[:3072].reshape(768,4);tk=q[3072:].reshape(64,2);say('power %.3f floor %.2f'%(g,f),'median price 6 4 3 2',np.median(th,0).round(3).tolist(),'mean',th.mean(0).round(2).tolist(),'| L0 heads 17, 16:',th[[17,16]].round(1).tolist(),'| heads with 4 bit above 3:',int((th[:,1]>th[:,2]).sum()),'above 2:',int((th[:,1]>th[:,3]).sum()))
    np.savez(sys.argv[2]+'.npz',state=th,kv=tk,power=g,floor=f,form=str(best[1:]));open(sys.argv[2]+'.txt','w').write('\n'.join(out)+'\n')
