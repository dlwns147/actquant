"""test207.py unit [cpu] | x8 | norm (container; test207.sh runs them in order; step 207)
 unit   no model ('unit mix': without k8). gpu183.py's stores and inputs (its text read here, not edited) on kern207.py / fuse207.py / state207.py:
        k8     K = 8 for every head: the kernels before step 180 against kern207, 6 stores, moves on the way: every byte of outputs, codes, scales, queues, counters equal
        mix    K 0 2 4 8 mixed over heads and rows, all stores. Before EVERY write the state is decoded from what is stored, the write is done by the torch reference (ref207.py) and by the kernel, and the two are compared: matrix, queue, read. On the way state207.convert itself takes heads down in bits, K or both (row 0: 8 > 4 > 0 at one width; row 1: 8 bit K 0 > 4 bit K 4 > 4 bit K 2; others at random), each held against ref207.lower + one encode; a row is taken over by a new text half way: first option, empty queue
        control: the same comparison with a reference that believes K = 8 everywhere must fail
 x8     s207x (arm V's engine, X's tables, K = 8) against s179y (arm X's engine) on file: tokens, log-probs, crc of every head's codes, scales and queue at every block end, errors of conversions, ledger, brake and RSR counts: equal
 norm   from law207.py's run: heads whose stored state goes over 1.5 x the norm of the exact state of the same inputs, a (bits, K), and which"""
import os,sys,json,time
HERE=os.path.dirname(os.path.abspath(__file__));B='/SSD/actquant_rloop/E-0194/b/';mode=sys.argv[1]
def x8():
    import numpy as np
    a,b=B+'s179y.jsonl',B+'s207x.jsonl';bad=[];A,Z=([json.loads(l) for l in open(f)] for f in(a,b));assert len(A)==len(Z)==16;n=0
    for i,(x,y) in enumerate(zip(A,Z)):
        assert x['prompt_ids']==y['prompt_ids'] and x['seed']==y['seed'];n+=len(x['gen'])
        for k in('gen','st'):
            if x[k]!=y[k]: d=[q for q,(u,v) in enumerate(zip(x[k],y[k])) if u!=v];bad.append((k,'row',i,'first at',d[:1],'of',len(x[k])))
    m=0
    for s in('.s159.npz','.j107.npz','.w179.npz','.cmp.npz','.rsr.npz','.loss.npz'):
        if not (os.path.exists(a+s) and os.path.exists(b+s)):
            if os.path.exists(a+s): bad.append((s,'missing'))
            continue
        u,v=np.load(a+s,allow_pickle=True),np.load(b+s,allow_pickle=True)
        for k in u.files:
            if u[k].dtype.kind in 'USO': continue
            m+=1;e=k in v.files and u[k].shape==v[k].shape and np.array_equal(u[k],v[k],equal_nan=u[k].dtype.kind=='f')
            if not e: bad.append((s,k,'differs'))
    h=np.load(b+'.s159.npz')['hcrc'];print(f'[x8] {n} tokens of 16 texts, {m} arrays, {int((h!=0).sum())} head states by crc:','EQUAL' if not bad else bad[:12]);print('test207 x8','PASS' if not bad and h.size else 'FAIL');return not bad and h.size>0
def norm():
    import numpy as np
    z=np.load(B+'s207l.jsonl.npz');n=z['heads'];n=n[:,0]*32+n[:,1];N=len(n);tot={}
    for w in z['W'].tolist():
        for i,k in enumerate(['0','2','4','8','8 (arm X constants)']): x=z[f'{w}|norm2'][i*N:(i+1)*N];g=np.nonzero(x>1.5)[0];tot[w,k]=len(g);print(f'[norm] {w} bit K {k}: {len(g)} of {N} heads over 1.5 x (without a correction {int((z[f"{w}|norm0"][i*N:(i+1)*N]>1.5).sum())})',[(int(n[q]//32),int(n[q]%32),round(float(min(x[q],1e6)),2)) for q in g[np.argsort(-x[g])]][:24])
    print(f"[norm] GATE, the caller's: 2 bit K 0 {tot[2,'0']} heads, arm X's last option (2 bit K 8) {tot[2,'8 (arm X constants)']}");return True
if mode in('x8','norm'): sys.exit(not globals()[mode]())
assert mode=='unit'
_f=os.path.join(HERE,'gpu183.py');_s=open(_f).read()
for _a,_b,_n in(("state179 as S158","state207 as S158",1),("import state180 as Z0,state183 as Z\n","import state180 as Z0,fuse207 as Z\n",1),("'kern180','kern183')","'kern180','kern183','kern207')",2),("if __name__=='__main__':","if __name__=='__gpu183__':",1),
    ("N=TR.load_mods(('gdn98k','gdn98x','gdn126s','gdn190r','cmp191k','kern158','kern180','kern183','kern207'))","N=TR.load_mods(('gdn98k','gdn98x','gdn126s','gdn190r','cmp191k','kern158','kern180','kern183','kern207'))",1),
    ("G.Lay(torch.tensor(MIX if w is None else [w]*H),torch.rand(H,K,generator=g)+.5,dev)","lay_(torch.tensor(MIX if w is None else [w]*H),torch.rand(H,K,generator=g)+.5)",1),
    ("XL.F.clear();XL.ix.clear();","X.kq=[torch.full((m,H),8,dtype=torch.int32,device=dev) for _ in range(nl)];X.cq={(k,j):consts(A.co[j][k],k*10+j) for k in range(6) for j in range(nl)};XL.F.clear();XL.ix.clear();",1)):
    assert _s.count(_a)==_n,('gpu183.py has changed',_a,_s.count(_a));_s=_s.replace(_a,_b)
ONLY='mix' in sys.argv;sys.argv=[sys.argv[0]]+[a for a in sys.argv[2:] if a=='cpu']
import torch,numpy as np
def consts(c,seed):
    """[9, H, 3]: row 8 = the store's own; 0, 2, 4 others; the rest NaN, so a wrong row shows"""
    g=torch.Generator().manual_seed(seed+77);o=torch.full((9,H,3),float('nan'))
    for k in(0,2,4): o[k]=(torch.rand(H,3,generator=g)-.5)*torch.tensor([0.,.8,.8])
    o[8]=c;return o.contiguous().to(dev)
def lay_(b,w): L=G.Lay(b,w,dev);L.wt=w.float();return L
exec(compile(_s,_f,'exec'),globals())
import ref207 as R,types
if CPU:      # the engine's fit is a kernel; without a card its torch original (E-0067) on both sides, with the engine's own dither around it
    import importlib.util as IU,statecodecs as SC;_sp=IU.spec_from_file_location('sc_plain',R.RP.E67+'/statecodecs.py');_m=IU.module_from_spec(_sp);_sp.loader.exec_module(_m);SC.fit_codes=lambda x,bits,w,group=32,u=None:d170.fit_dither(x,bits,w,d170.CUR['layer'],d170.CUR['t'],d170.CUR['seed'],_m.fit_codes,group,u)
D7=[]
def mix(m,n):
    t0=time.time();gate(False);_,S=setup(m,1);X=S158.X;XL.m[:]=0;r=np.random.RandomState(3);kind=torch.full((m,),2,device=dev);X.wid=[6,4,3,2];X.use=[np.ones((24,H),bool) for _ in range(4)]
    at,kq=X.at[0],X.kq[0];at[:]=0;L0,D0=S.lay[0],S.d[0];S.use();cod=R.RD.CodecD(dev);cod.fit=_m.fit_codes if CPU else cod.fit;psi=cod.psi([(0,h) for h in range(H)],dev);UT=BN.S.ut[0];UT=UT[0] if UT.dim()==4 else UT;U=UT[...,:8].float()
    wt=[L.wt.to(dev) for L in L0];ss=types.SimpleNamespace(dev=dev,lay=[L0[0]])
    base=lambda k:types.SimpleNamespace(dev=dev,lay=[L0[k]],base=types.SimpleNamespace(_pd={(0,dev):(torch.as_tensor(L0[k].bits).to(dev),wt[k])},plan=None,group=R.RP.GROUP))
    ss.base=base(0).base
    for q,M_ in enumerate(X.M): M_.stub=base(q+2);M_.F={0:(torch.zeros(L0[q+2].NA,device=dev),None)}
    X.eng=types.SimpleNamespace(state_store=ss);X.arr=np.full((6,m,24,H),-1);X.err=np.full((6,m,24,H),np.nan);X.kp=[];X.ev=0;W.sw={};sl=types.SimpleNamespace(state=dict(S=[D0[0]]),items=[dict(_gen=[],x=dict(rid=str(i))) for i in range(m)]);P_=lambda:S158.stores(sl.state['S'])
    kq.copy_(torch.tensor(r.choice([0,2,4,8],(m,H)),dtype=torch.int32));kq[0]=8;kq[1]=0
    def empty(i):
        low=torch.arange(8,device=dev)[:,None]<8-kq[i][None]
        for k in range(6):
            for q in('qps','qvs'): D0[k][q].view(m,8,H)[i][low]=0
    for i in range(m): empty(i)
    dq=lambda c,z:c.contiguous().view(torch.float8_e4m3fn).float()*z.float()[...,None]
    def state(i,K_=None):
        """row i as stored: matrix, queue [H, 8, 128] x 2"""
        O=S158.own_mat(P_(),i,0,int(d170.TT[i])-1);P=torch.zeros(H,8,128,device=dev);Q=P.clone()
        for k in set(at[i].tolist()):
            h=(at[i]==k).nonzero()[:,0];e=D0[k];P[h]=dq(e['qp'].view(m,8,H,128)[i],e['qps'].view(m,8,H)[i]).transpose(0,1)[h];Q[h]=dq(e['qv'].view(m,8,H,128)[i],e['qvs'].view(m,8,H)[i]).transpose(0,1)[h]
        return O,P,Q
    rel=lambda a,b:((a-b).flatten(1).norm(dim=1)/b.flatten(1).norm(dim=1).clamp_min(1e-20));wd=torch.tensor([8,0,6,4,3,2],device=dev);E=dict(write=[],elem=[],queue=[],read=[],step=[],ctl=[]);seen=set();fail=[];mvs=0
    kap=torch.tensor([127.,0,127.,.5,.5,.5],device=dev);tau=torch.tensor([.01,0,.02,.02,.02,.02],device=dev)
    def step_to(i,g):
        """convert as joint207 calls it: one call a width; against ref207"""
        nonlocal mvs
        for w,hk in g:
            O,P,Q=state(i);hs=[h for h,_ in hk];k0=kq[i].clone();a0=at[i].clone();K1=k0.clone()
            for h,k in hk: K1[h]=k
            bad=[];S158.convert(X.eng,sl,i,(hs,(w,[k for _,k in hk])),100,chk=True,tally=lambda *a:None,bad=bad);fail.extend(bad);ix=torch.tensor(hs,device=dev);T,P1,Q1=R.lower(O[ix],P[ix],Q[ix],K1[ix]);to=0 if w==8 else 2+X.wid.index(w);t=int(d170.TT[i])-1
            bits=torch.full((len(hs),),w,device=dev);enc=cod.q(T,bits,wt[to][ix],torch.full((len(hs),),t,device=dev),psi[ix])[0];same=(a0[ix]==to)&(T==O[ix]).flatten(1).all(1);enc=torch.where(same[:,None,None],O[ix],enc);O2,P2,Q2=state(i);E['step']+=rel(O2[ix],enc).tolist()
            if not(torch.equal(P2[ix],P1) and torch.equal(Q2[ix],Q1)): fail.append(('queue after a step',i,w))
            if not(kq[i]==K1).all() or not(at[i][ix]==to).all(): fail.append(('place after a step',i))
            mvs+=len(hs)
    for s in range(n):
        modes(S,kind)
        if s>0:
            for i in range(m):
                if i==0: step_to(0,[(8,[(h,4) for h in range(16)])] if s==1 else [(8,[(h,0) for h in range(16)])] if s==2 else [(4,[(h,8) for h in range(16,32)])] if s==3 else [])
                elif i==1: step_to(1,[(4,[(h,4) for h in range(H)])] if s==1 else [(4,[(h,2) for h in range(H)])] if s==min(6,n-1) else [])
                elif i==2 and s==n//2:      # a new text in the slot: what refill207.renew leaves: 8 bit, K at the start, no entry in the queue
                    at[2]=0;kq[2]=torch.tensor(r.choice([0,2,4,8],H),device=dev).int()
                    for k in range(6):
                        for q in('qps','qvs'): D0[k][q].view(m,8,H)[2]=0
                else:
                    by={}
                    for h in range(H):
                        w,k=int(wd[at[i,h]]),int(kq[i,h]);c=[(b,q) for b in(8,6,4,3,2) for q in(0,2,4,8) if b<w or b==w and q<k]
                        if c and r.rand()<.12: b,q=c[r.randint(len(c))];by.setdefault(b,[]).append((h,q))
                    step_to(i,sorted(by.items(),reverse=True))
            modes(S,kind)
        inp=inputs(m,500+s);q,k,v,g,be=(x.float() for x in inp);Hk_=lambda x:R.RP.l2n(x.view(m,Hk,128)).repeat_interleave(H//Hk,1);q,k=Hk_(q)*128**-.5,Hk_(k);v=v.view(m,H,128);g=g.view(m,H).exp();be=be.view(m,H);pre=[state(i) for i in range(m)];tt=d170.TT.clone();Z.on();S.use();o=one(S,S158.step183,inp,1,0).view(m,H,128).float()
        for i in range(m):
            O,P,Q=pre[i];a=at[i].long();bits=wd[a];w=torch.stack([wt[int(x)][h] for h,x in enumerate(a)]);t=torch.full((H,),int(tt[i]),device=dev);h_=torch.stack([X.cq[int(x),0][int(kq[i,h]),h] for h,x in enumerate(a)]);z=(cod,O,P,Q)
            On,P1,Q1,A,En,T,_=R.write(*z,kq[i],k[i],v[i],g[i],be[i],bits,w,t,psi,h_,U,kap=kap[a][:,None,None],tau=tau[a]);O2,P2,Q2=state(i);E['write']+=rel(O2,On).tolist();E['elem']+=((O2-On).abs()>1e-3*T.abs().amax((1,2))[:,None,None]).float().mean((1,2)).tolist();z8=kq[i]>0
            if bool(z8.any()): E['queue']+=rel(torch.cat([P2,Q2],2)[z8],torch.cat([P1,Q1],2)[z8]).tolist()
            low=torch.arange(8,device=dev)[None]<8-kq[i][:,None]
            if bool((P2[low]!=0).any()) or bool((Q2[low]!=0).any()): fail.append(('a slot below 8 - K is not empty',s,i))
            Rv,_,_=R.leave(P,Q,kq[i],k[i],v[i],g[i],be[i]);rd=A+torch.einsum('hmk,hmv->hkv',Rv,Q)+(be[i][:,None]*k[i])[:,:,None]*v[i][:,None];E['read']+=rel(o[i],torch.einsum('hk,hkv->hv',q[i],rd)).tolist()
            c=R.write(*z,torch.full_like(kq[i],8),k[i],v[i],g[i],be[i],bits,w,t,psi,h_,U,kap=kap[a][:,None,None],tau=tau[a])[0];d=kq[i]<8;E['ctl']+=rel(O2,c)[d].tolist();E.setdefault('own',[]).extend(rel(O2,On)[d].tolist())
            seen|={(int(b),int(x)) for b,x in zip(bits,kq[i])}
            e_=((O2-On).abs()>1e-3*T.abs().amax((1,2))[:,None,None]).float().mean((1,2));P1_=rel(P2,P1);Q1_=rel(Q2,Q1);rd_=rel(o[i],torch.einsum('hk,hkv->hv',q[i],rd));D7.append(torch.stack([torch.full((H,),float(s),device=dev),torch.full((H,),float(i),device=dev),torch.arange(H,device=dev).float(),bits.float(),kq[i].float(),e_,P1_,Q1_,rd_,rel(O2,On),T.flatten(1).norm(dim=1),O.flatten(1).norm(dim=1)],1).cpu())
    d7=torch.cat(D7).numpy();np.save('/tmp/d7_207.npy',d7);bad7=(d7[:,5]>.02)|(d7[:,6]>.01)|(d7[:,7]>.01)|(d7[:,8]>.02);print('[diag] bad',bad7.sum(),'of',len(d7))
    for nm,c7 in(('write',0),('row',1),('head',2),('bits',3),('K',4)): print('[diag]',nm,{int(u):round(float(bad7[d7[:,c7]==u].mean()),3) for u in np.unique(d7[:,c7])})
    for b7 in(8,6,4,3,2): print('[diag] bits',b7,'by K',{k7:round(float(bad7[(d7[:,3]==b7)&(d7[:,4]==k7)].mean()),3) for k7 in(0,2,4,8)})
    print('[diag] first bad: write row head bits K elem P Q read matrix |T| |O|');np.set_printoptions(precision=3,suppress=True,linewidth=200);print(d7[bad7][:25])
    Z.off();Qn=lambda x:'median %.2g, 99 %% %.2g, largest %.2g'%tuple(np.quantile(np.array(x),(.5,.99,1)))
    for k_,what in(('write','matrix after a write, relative distance kernel - reference'),('elem','share of its values another level'),('queue','queue after a write'),('read','output of the write'),('step','matrix after a step of (bits, K), convert - reference')): print(f'[mix] {what}: {Qn(E[k_])} ({len(E[k_])} heads)',flush=True)
    c,w=np.array(E['ctl']),np.array(E['own']);print(f'[mix] control, heads with K < 8 against a reference that believes K = 8: median {np.median(c):.3g} (against the right one {np.median(w):.3g})')
    ok=not fail and np.quantile(E['elem'],.5)<=2e-3 and np.mean(E['elem'])<=1e-2 and max(E['queue'])<1e-2 and np.quantile(E['read'],.99)<2e-2 and max(E['step'])<1e-3 and np.median(c)>10*max(np.median(w),1e-6);print(f'[mix] {m} rows, {n} writes, {mvs} heads stepped, {X.ev} queue entries written out at steps, options seen {len(seen)} of 20; failures {fail[:5]} ({time.time()-t0:.0f} s)',flush=True);return ok
if __name__=='__main__':
    if not CPU: print(torch.cuda.get_device_name(),flush=True)
    gate(False);Z.on();Z.off();a=ONLY or path(*((5,3) if CPU else (60,50)));print('[k8]','PASS' if a else 'FAIL',flush=True);b=mix(*((4,8) if CPU else (24,40)));print('[mix]','PASS' if b else 'FAIL');print('test207 unit','PASS' if a and b else 'FAIL');sys.exit(not(a and b))
