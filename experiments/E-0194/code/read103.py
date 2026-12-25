"""read103.py [--out F.txt] [--seeds 0[,1..]] | test: step 103, joint panel, frozen reading (plan.md 'Step 103, the joint panel'). numpy only. Prices E-0191/out/f/p103_KIVI_s{seed}_{0-8,8-16,16-24,24-32}.npz against damage E-0194/b/n103_*.jsonl.n103.npz.
NOTHING but the list of missing parts is printed until all 20 plans x 32 texts x 3 switch times and all price parts are there and fit each other.
Unit = state head at the plan's width (exact -> width at s) or attention layer x K / V (3 -> 2 bit). Per text and s: G, I = sum over the plan's units of (conversion + later writes); S = (sum over units of S1, signs kept)^2, mean over label draws if several seeds; then the mean over texts.
Prices are shown divided by 2 x 2,048: for small errors that is the size of the mean KL per token. Damage: mean KL(exact state + KV 3 bit || plan) over the 2,048 tokens after s.
PASS: Spearman over the 20 plans >= .7 at every s AND >= 70 % of the exchange pairs ordered right (all s together; per s beside it). Exchange pair = one plan holds fewer KV bytes, the other fewer state bytes; the three 7.0 MB plans count as equal (state bytes within 1 %).
Default: the simplest of G, I, S that passes; a more complex one only if its Spearman (mean over s) is better by >= .1 with the interval above 0. Bytes freed alone must be beaten (difference of Spearman above 0, interval too). 10,000 bootstrap draws over texts. Split half: prices of 16 texts, damage of the other 16, 1,000 random splits, both ways."""
import sys,os,glob,json,tempfile,contextlib,io,numpy as np
ROOT=next((d for d in('/data-store1/leesangjun/SSD/SJ/actquant_rloop/','/SSD/actquant_rloop/') if os.path.isdir(d)),'');PARTS=('0-8','8-16','16-24','24-32');NM=('G','I','S','bytes freed');SM=(7,8)
def ranks(x): return (x[...,:,None]>x[...,None,:]).sum(-1)+.5*(x[...,:,None]==x[...,None,:]).sum(-1)
def rho(x,y):
    a,b=(z-z.mean(-1,keepdims=True) for z in(ranks(x),ranks(y)));return (a*b).sum(-1)/np.sqrt((a*a).sum(-1)*(b*b).sum(-1)).clip(1e-12)
def load(R,seeds,np_=20,nt=32):
    miss=[];Pz=[]
    for s in seeds:
        q=[R+f'E-0191/out/f/p103_KIVI_s{s}_{k}.npz' for k in PARTS];miss+=[f for f in q if not os.path.exists(f)];Pz.append(q)
    F=[f for f in sorted(glob.glob(R+'E-0194/b/n103_*.jsonl.n103.npz')) if not os.path.basename(f).startswith(('n103_s.','n103_a.','n103_t.','n103_U4S','n103_U4R','n103_U6','n103_U4_none'))];cell={};bits={};unit={};W=s_=None;pl=[]
    for f in F:
        z=np.load(f);p=str(z['plan']);assert bool(z['ok']),f;s=z['s'].tolist();assert s_ in(None,s) and int(z['hor'])==2048;s_=s;W=z['windows'].tolist();b=z['bits'];assert p not in bits or (bits[p]==b).all();bits[p]=b
        for l,k in enumerate(z['lanes'].tolist()):
            u=json.loads(str(z['units'][l]));assert unit.setdefault(k,u)==u;pl+=[(p,k)]*((p,k) not in pl)
            for t,g in enumerate(z['texts'].tolist()): assert (p,k,g) not in cell;cell[p,k,g]=z['dam'][t,l]
    n=len(pl);have={(p,k):sum((p,k,g)==c for c in cell for g in [c[2]]) for p,k in pl}
    if n!=np_: miss.append(f'panel: {n} of {np_} plans')
    miss+=[f'panel {p} {k}: {c} of {nt} texts' for (p,k),c in have.items() if c!=nt]
    if miss: return None,miss
    pl.sort();Q=[]
    for q in Pz:
        z=[np.load(f) for f in q];g=sum(([str(r).rsplit('_',1)[0] for r in y['rids']] for y in z),[])
        if len(g)!=nt or len(set(g))!=nt: return None,[f'prices: {len(set(g))} of {nt} texts']
        y=z[0];assert all(v['s'].tolist()==s_ and int(v['hor'])==2048 and str(v['kvc'])=='KIVI' and int(v['kref'])==3 and v['changes'][0].tolist()==[3,2] and v['roles'].tolist()==['K','V'] and int(v['seed'])==int(y['seed']) for v in z);cat={k:np.concatenate([v[k] for v in z]) for k in('st_G','st_I','st_S1','kv_G','kv_I','kv_S1')};assert all(np.isfinite(v).all() for v in cat.values()),'prices not finite';Q.append((g,cat,y))
    tx=sorted(Q[0][0]);assert {c[2] for c in cell}==set(tx) and all(sorted(g)==tx for g,*_ in Q),'other texts';D=np.array([[cell[p,k,g] for g in tx] for p,k in pl]);assert np.isfinite(D).all();out=[]
    wi=Q[0][2]['widths'].tolist();sb,kb=Q[0][2]['st_bytes'],Q[0][2]['kv_bytes'];X=np.zeros((3,n,len(tx),len(s_)));fs=np.zeros(n);fk=np.zeros((n,len(s_)));J,H=np.meshgrid(range(24),range(32),indexing='ij')
    for i,(p,k) in enumerate(pl):
        w=np.array([wi.index(int(b)) for b in bits[p].ravel()]).reshape(24,32);fs[i]=sb[w].sum();u=unit[k];a,r=[x[0] for x in u],['KV'.index(x[1]) for x in u];fk[i]=kb[:,r,0].sum(1) if u else 0.
        for g,c,_ in Q:
            o=[g.index(t) for t in tx]
            for m,nm in enumerate(('G','I','S1')):
                x=c['st_'+nm][o][:,:,J,H,w];x=x.sum(-1) if m<2 else x;v=x.sum((2,3))
                if u: y=c['kv_'+nm][o][:,:,a,r,0];v=v+(y.sum((-1,-2)) if m<2 else y.sum(-1))
                X[m,i]+=(v if m<2 else v**2)/len(Q)/4096
    return dict(pl=pl,D=D,X=X,fs=fs,fk=fk,s=s_,tx=tx,W=W),[]
def read(R,seeds=(0,),np_=20,nt=32,nb=10000,ns=1000):
    z,miss=load(R,seeds,np_,nt)
    if miss: print('NOT READ, parts missing:');[print('  ',m) for m in miss];return None
    pl,D,X,s_=z['pl'],z['D'][...,0],z['X'],z['s'];n,T,k=D.shape;F=(z['fs'][:,None]+z['fk'])[:,None].repeat(T,1);A=np.concatenate([X,F[None]]);g=np.random.default_rng(1030);wt=np.stack([np.bincount(g.integers(0,T,T),minlength=T) for _ in range(nb)])/T;one=np.full((1,T),1/T);mean=lambda Y,w:np.einsum('bt,pts->bsp',w,Y)
    f7=np.abs(z['fs'][:,None]-z['fs'])>.01*(24*32*32768-np.minimum(z['fs'][:,None],z['fs']));i,j=np.triu_indices(n,1);dk=z['fk'][i,0]-z['fk'][j,0];ds=np.where(f7[i,j],z['fs'][i]-z['fs'][j],0);ex=dk*ds<0;sk=(dk==0)&(ds!=0);ci=lambda x:'[%+.2f, %+.2f]'%tuple(np.percentile(x,(2.5,97.5)))
    right=lambda P,Q,e:((P[...,i[e]]-P[...,j[e]])*(Q[...,i[e]]-Q[...,j[e]])>0).mean(-1);d1,dB=mean(D,one),mean(D,wt);r1=[];rB=[];e1=[];eB=[];k1=[]
    for a in A: p1,pB=mean(a,one),mean(a,wt);r1.append(rho(p1,d1)[0]);rB.append(rho(pB,dB));e1.append(right(p1,d1,ex)[0]);eB.append(right(pB,dB,ex));k1.append(right(p1,d1,sk)[0])
    h=np.zeros((4,2*ns,k));he=np.zeros((4,2*ns,k))
    for q in range(ns):
        o=g.permutation(T);a,b=o[:T//2],o[T//2:]
        for v,(x,y) in enumerate(((a,b),(b,a))):
            for m in range(4): u,w=A[m][:,x].mean(1).T,D[:,y].mean(1).T;h[m,2*q+v]=rho(u,w);he[m,2*q+v]=right(u,w,ex)
    print(f'{n} plans, {T} texts, switch at {s_}; exchange pairs {int(ex.sum())} of {len(i)}, pairs with equal KV bytes and other state bytes {int(sk.sum())}; label draws {len(seeds)}\n');print('Spearman of price and damage over the plans [bootstrap over texts]');ps=[]
    for m,a in enumerate(NM):
        P=(r1[m]>=.7).all() and e1[m].mean()>=.7;ps.append(P);print(f'  {a:12s}'+'  '.join(f's {s} {r1[m][q]:+.2f} {ci(rB[m][:,q])}' for q,s in enumerate(s_))+f'  mean {r1[m].mean():+.2f} {ci(rB[m].mean(1))}')
    print('exchange pairs ordered right (KV against state)');[print(f'  {a:12s}'+'  '.join(f's {s} {e1[m][q]:.0%}' for q,s in enumerate(s_))+f'  all {e1[m].mean():.0%} {ci(eB[m].mean(1))}   | equal KV bytes, state side only {k1[m].mean():.0%}') for m,a in enumerate(NM)]
    print('split half (price from 16 texts, damage on the other 16): median over random splits [2.5, 97.5 %]');[print(f'  {a:12s}'+'  '.join(f's {s} {np.median(h[m][:,q]):+.2f} {ci(h[m][:,q])}' for q,s in enumerate(s_))+f'  exchange pairs {np.median(he[m].mean(1)):.0%}') for m,a in enumerate(NM)]
    beat=[];print('against bytes freed alone, and among the three (Spearman, mean over s)')
    for m in range(3): d=r1[m].mean()-r1[3].mean();q=(rB[m]-rB[3]).mean(1);b=d>0 and np.percentile(q,2.5)>0;beat.append(b);print(f'  {NM[m]} - bytes {d:+.2f} {ci(q)}',"BEATEN" if b else "NOT BEATEN")
    pick=None
    for m in range(3):
        if not(ps[m] and beat[m]): continue
        if pick is None: pick=m;continue
        d=r1[m].mean()-r1[pick].mean();q=(rB[m]-rB[pick]).mean(1);t=d>=.1 and np.percentile(q,2.5)>0;print(f'  {NM[m]} - {NM[pick]} {d:+.2f} {ci(q)}','better' if t else 'not better by .1');pick=m if t else pick
    print('\nVERDICT: '+'; '.join(f'{NM[m]} {"PASS" if ps[m] and beat[m] else "PASS on the two bars but bytes alone not beaten" if ps[m] else "FAIL"}' for m in range(3))+'. '+(f'DEFAULT: {NM[pick]}' if pick is not None else 'NONE PASSES: finite size or target is the fault; next test = the same units at half the error'))
    for q,s in enumerate(s_):
        print(f'\ns = {s}: mean KL x 1,000 (all 2,048 tokens; by window {z["W"][1:]}); prices / 4,096 x 1,000; MB freed at s')
        for v in np.argsort(-d1[0,q]): print(f'  {pl[v][0]:7s} KV {pl[v][1]:5s} measured {1e3*d1[0,q,v]:8.3f}  ('+' '.join(f'{1e3*x:7.3f}' for x in z["D"][v,:,q,1:].mean(0))+') '+' '.join(f' {NM[m]} {1e3*A[m][v,:,q].mean():9.4f}' for m in range(3))+f'  freed state {z["fs"][v]/1e6:5.2f} KV {z["fk"][v,q]/1e6:5.2f}')
    return dict(rho=np.array(r1),ex=np.array(e1),ps=ps,beat=beat,pick=pick,z=z)
def test():
    """made-up data where the answer is known: signs matter -> S; all three alike -> G (simplest); damage of its own -> none; bytes -> not beaten; a part or a text missing -> nothing printed"""
    from mk103 import draw,KV;S_=[2048,4096,6144];g=np.random.default_rng(0);Dr,_=draw();wm=dict(HX1017=(2,3),A2=(2,3),DB7=(2,3),S59b=(2,),G59b=(2,),U2=(2,),U3=(3,),U4=(4,));tx=[f'n{i:03d}' for i in range(32)];wi=[2,3,4,6,8];sb=np.array([32768-(b*2048+256+(1024 if b==2 else 256))-2112 for b in wi],float)
    def make(case):
        R=tempfile.mkdtemp()+'/';os.makedirs(R+'E-0191/out/f');os.makedirs(R+'E-0194/b');bits={}
        for p in Dr: b=np.full(768,{'U3':3,'U4':4}.get(p,2));m={'HX1017':384,'A2':384,'DB7':384,'S59b':64,'G59b':64}.get(p,0);b[g.permutation(768)[:m]]=3;bits[p]=b.reshape(24,32)
        amp=np.array([1,.45,.2,.05,.01]);tf=np.exp(g.normal(0,.3,(32,3)));hd=np.exp(g.normal(0,.7,(24,32)));kv=np.exp(g.normal(0,.5,(8,2)))*6
        if case=='sign': s0=np.where(np.arange(24)[:,None]<12,1.,-1.)*hd;k0=np.where(np.arange(8)[:,None]<4,-1.,1.)*kv*9;noise=.02      # state and KV units push one way or the other
        else: s0=np.sqrt(hd)*g.choice([-1,1],(24,32));k0=np.sqrt(kv*20)*g.choice([-1,1],(8,2));noise=.03
        st1=tf[:,:,None,None,None]*s0[None,None,...,None]*amp;kv1=tf[:,:,None,None,None]*k0[None,None,...,None]*np.array([1,.4,1.2,0,0]);G=lambda x:np.stack([.3*x**2,.7*x**2],-1)
        stG,kvG=G(st1),G(kv1)
        if case=='sign': sh=g.permutation(768);stG=stG.reshape(32,3,768,5,2)[:,:,sh].reshape(stG.shape)*np.exp(g.normal(0,1,(1,1,24,32,1,1)));kvG=kvG*.001
        kb=np.array([[[128*(s//128-1)*1024*(a-b)/8 for a,b in((3,2),(4,3),(4,2),(3,3),(4,4))]]*2 for s in S_])
        for q,k in enumerate(PARTS): e=slice(8*q,8*q+8);np.savez(R+f'E-0191/out/f/p103_KIVI_s0_{k}.npz',st_G=stG[e],st_I=stG[e]*1.0,st_S1=st1[e],kv_G=kvG[e],kv_I=kvG[e],kv_S1=kv1[e],rids=[t+'_E' for t in tx[e]],s=S_,hor=2048,kvc='KIVI',kref=3,changes=[(3,2),(4,3),(4,2),(3,3),(4,4)],roles=['K','V'],widths=wi,st_bytes=sb,kv_bytes=kb,seed=0)
        chk={}
        for p,ks in Dr.items():
            w=np.array([[wi.index(b) for b in r] for r in bits[p]]);D=np.zeros((32,len(ks),3,5))
            for l,k in enumerate(ks):
                for t in range(32):
                    for s in range(3):
                        a=sum(stG[t,s,j,h,w[j,h]].sum() for j in range(24) for h in range(32))+sum(kvG[t,s,q,'KV'.index(r),0].sum() for q,r in KV[k]);b=sum(st1[t,s,j,h,w[j,h]] for j in range(24) for h in range(32))+sum(kv1[t,s,q,'KV'.index(r),0] for q,r in KV[k]);chk[p,k,t,s]=(a/4096,b*b/4096);x=dict(sign=b*b,plain=a,none=0.,bytes=0.)[case]/4096;D[t,l,s]=x*np.exp(g.normal(0,noise)) if x else 0
                    if case=='bytes': D[t,l]=(sb[w].sum()+np.array([kb[s,['KV'.index(r) for _,r in KV[k]],0].sum() if KV[k] else 0 for s in range(3)]))[:,None]*1e-9*np.exp(g.normal(0,.01))
                    if case=='none': D[t,l]=np.exp(np.random.default_rng(hash((p,k))%2**32 if 0 else sum(map(ord,p+k))*7919).normal())*np.exp(g.normal(0,.05))
            np.savez(R+f'E-0194/b/n103_{p}.jsonl.n103.npz',dam=D,lanes=ks,units=[json.dumps(KV[k]) for k in ks],texts=tx,s=S_,hor=2048,windows=[(0,2048),(0,64),(64,256),(256,1024),(1024,2048)],plan=p,bits=bits[p],ok=True)
        return R,chk
    for case in('sign','plain','none','bytes'):
        R,chk=make(case);f=io.StringIO()
        with contextlib.redirect_stdout(f): r=read(R,nb=1000,ns=50)
        z=r['z'];e=max(max(abs(z['X'][0,i,t,s]/chk[p,k,t,s][0]-1),abs(z['X'][2,i,t,s]/chk[p,k,t,s][1]-1)) for i,(p,k) in enumerate(z['pl']) for t in range(0,32,5) for s in range(3));v=[l for l in f.getvalue().split('\n') if 'VERDICT' in l][0];print(case,'|',v,'| Spearman G I S bytes',r['rho'].mean(1).round(2).tolist(),'| sums against plain loops',f'{e:.1e}');bad=min(abs(z['X'][0,i,t,s]/chk[z['pl'][(i+1)%20]+(t,s)][0]-1) for i in range(20) for t in range(0,32,5) for s in range(3));print('   first values',z['X'][0,3,5,1],chk[z['pl'][3]+(5,1)][0],'; smallest distance to ANOTHER plan\'s sum',f'{bad:.1e}');assert e<1e-9 and bad>1e-6
        assert dict(sign=r['pick']==2 and not r['ps'][0],plain=r['pick']==0 and r['rho'][0].min()>.95,none=r['pick'] is None,bytes=r['pick'] is None and r['rho'][3].min()>.95 and not any(r['beat']))[case],f.getvalue()
        if case=='plain':
            for x in('E-0191/out/f/p103_KIVI_s0_8-16.npz','E-0194/b/n103_U3.jsonl.n103.npz'):
                os.rename(R+x,R+'gone');f=io.StringIO()
                with contextlib.redirect_stdout(f): assert read(R,nb=10,ns=2) is None
                assert not any(w in f.getvalue() for w in('Spearman','measured','VERDICT'));print('missing',x.split('/')[-1],'->',f.getvalue().replace('\n',' ')[:150]);os.rename(R+'gone',R+x)
    # ranks against a hand case with ties
    assert np.allclose(rho(np.array([1.,2,2,4]),np.array([1.,2,3,4])),.9486833) and rho(np.arange(5.),-np.arange(5.))==-1;print('ALL PASS')
if __name__=='__main__':
    a=sys.argv[1:]
    if a==['test']: test();sys.exit()
    arg=lambda n,d:a[a.index(n)+1] if n in a else d;o=arg('--out',os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','read103.txt'));f=io.StringIO()
    with contextlib.redirect_stdout(f): r=read(ROOT,[int(x) for x in arg('--seeds','0').split(',')])
    print(f.getvalue(),end='')
    if r is None: sys.exit(1)
    os.makedirs(os.path.dirname(os.path.abspath(o)),exist_ok=True);open(o,'w').write(f.getvalue());print('->',os.path.abspath(o))
