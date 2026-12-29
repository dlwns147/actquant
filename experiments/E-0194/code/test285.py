"""test285.py (container, GPU, no model; k285.sh runs it; step 285): kern285.py / fuse285.py / state285.py on the stores and inputs of gpu183.py, by test207.py's set-up (both texts read here, not edited)
 k128   every head keeps 128 rows: the kernels before step 180 against kern285, 6 stores, heads moving between them: every byte of outputs, codes, scales, queues, counters equal
 rows   one layer replayed against plain torch: ref207.py (the engine's own reference codec: erase, correction, fit, dither, RSR 32) with q, k and the state times the 0 / 1 mask of the kept keys, the meaning of kl284.py. Heads go down by state285.convert itself: rows alone at each width, 96 then 64, rows and width at once, random; a slot is taken by a new text half way
        from the stored state BEFORE EVERY write: a rounding in FP32 turns single levels, after which two closed loops go apart by the codec's own noise whichever is right, so a free-running replay can have no bound of 1e-3
        output: the reference makes the kernel's two casts to BF16 (one before the queue's rounding term is added, one at the store), which alone are 1e-3
        order of the read: as the engine (exact write on the stored state, then the encode). kl284.py reads after the encode; the state path is the same
        control: the same comparison with a reference that keeps every row must fail"""
import os,sys,json,time
HERE=os.path.dirname(os.path.abspath(__file__));_t=open(os.path.join(HERE,'test207.py')).read();_a,_b="_f=os.path.join(HERE,'gpu183.py')","def mix(m,n):";assert _t.count(_a)==1 and _t.count(_b)==1;_t=_t[_t.index(_a):_t.index(_b)]
for _x,_y,_n in(("state207 as S158","state285 as S158",1),("fuse207 as Z","fuse285 as Z",1),("'kern207'","'kern285'",3),("X.kq=[torch.full((m,H),8,dtype=torch.int32,device=dev) for _ in range(nl)];","X.kq=[torch.full((m,H),8,dtype=torch.int32,device=dev) for _ in range(nl)];X.rk=[RK285[j] for j in range(nl)];X.kr=[torch.full((m,H),128,dtype=torch.int32,device=dev) for _ in range(nl)];",1)):
    assert _t.count(_x)==_n,('test207.py has changed',_t.count(_x),_x);_t=_t.replace(_x,_y)
import torch,numpy as np
RK285=[x.contiguous() for x in torch.tensor(np.load(os.path.join(HERE,'rk285.npz'))['rk']).cuda()]
exec(compile(_t,os.path.join(HERE,'test207.py'),'exec'),globals())
def rows(m,n):
    t0=time.time();gate(False);_,S=setup(m,1);X=S158.X;XL.m[:]=0;rs=np.random.RandomState(3);kind=torch.full((m,),2,device=dev);X.wid=[6,4,3,2];X.use=[np.ones((24,H),bool) for _ in range(4)];S158.__dict__.pop('step183',None);Z.drivers()      # as test207.mix
    at,kr,rk=X.at[0],X.kr[0],X.rk[0];at[:]=0;L0,D0=S.lay[0],S.d[0];S.use();cod=R.RD.CodecD(dev);psi=cod.psi([(0,h) for h in range(H)],dev);UT=BN.S.ut[0];UT=UT[0] if UT.dim()==4 else UT;U=UT[...,:8].float();wt=[L.wt.to(dev) for L in L0];ss=types.SimpleNamespace(dev=dev,lay=[L0[0]])
    base=lambda k:types.SimpleNamespace(dev=dev,lay=[L0[k]],base=types.SimpleNamespace(_pd={(0,dev):(torch.as_tensor(L0[k].bits).to(dev),wt[k])},plan=None,group=R.RP.GROUP));ss.base=base(0).base
    for q,M_ in enumerate(X.M): M_.stub=base(q+2);M_.F={0:(torch.zeros(L0[q+2].NA,device=dev),None)}
    X.eng=types.SimpleNamespace(state_store=ss);X.arr=np.full((6,m,24,H),-1);X.err=np.full((6,m,24,H),np.nan);X.kp=[];X.ev=0;W.sw={};sl=types.SimpleNamespace(state=dict(S=[D0[0]]),items=[dict(_gen=[],x=dict(rid=str(i))) for i in range(m)]);P_=lambda:S158.stores(sl.state['S'])
    dq=lambda c,z:c.contiguous().view(torch.float8_e4m3fn).float()*z.float()[...,None];mask=lambda i:(rk<kr[i][:,None]).float()
    def state(i):
        """row i as stored: matrix, queue [H, 8, 128] x 2"""
        O=S158.own_mat(P_(),i,0,int(d170.TT[i])-1);P=torch.zeros(H,8,128,device=dev);Q=P.clone()
        for k in set(at[i].tolist()): h=(at[i]==k).nonzero()[:,0];e=D0[k];P[h]=dq(e['qp'].view(m,8,H,128)[i],e['qps'].view(m,8,H)[i]).transpose(0,1)[h];Q[h]=dq(e['qv'].view(m,8,H,128)[i],e['qvs'].view(m,8,H)[i]).transpose(0,1)[h]
        return O,P,Q
    rel=lambda a,b:((a-b).flatten(1).norm(dim=1)/b.flatten(1).norm(dim=1).clamp_min(1e-20));wd=torch.tensor([8,0,6,4,3,2],device=dev);E=dict(write=[],elem=[],queue=[],read=[],step=[],ctl=[],own=[]);seen=set();cuts=dict(rows=0,width=0,both=0);fail=[];zero=0.;kap=torch.tensor([127.,0,127.,.5,.5,.5],device=dev);tau=torch.tensor([.01,0,.02,.02,.02,.02],device=dev);bf=lambda x:x.to(torch.bfloat16).float()
    def cut(i,to_):
        """{head: (width, rows)}, one conversion a width as joint285 calls it"""
        by={}
        for h,(w,r) in to_.items(): by.setdefault(w,[]).append((h,r))
        for w,hr in by.items():
            O,P,Q=state(i);hs=[h for h,_ in hr];a0=at[i].clone();r0=kr[i].clone();k=0 if w==8 else 2+X.wid.index(w);bad=[];S158.convert(X.eng,sl,i,(hs,(w,[r for _,r in hr])),100,chk=True,tally=lambda *a:None,bad=bad);fail.extend(bad);ix=torch.tensor(hs,device=dev);r1=r0.clone();r1[ix]=torch.tensor([r for _,r in hr],device=dev).int()
            if not torch.equal(kr[i],r1) or not bool((at[i][ix]==k).all()): fail.append(('place after a cut',i))
            mk=(rk<r1[:,None]).float();T=O*mk[...,None];t=torch.full((len(hs),),int(d170.TT[i])-1,device=dev);enc=cod.q(T[ix],torch.full((len(hs),),w,device=dev),wt[k][ix],t,psi[ix])[0]*mk[ix][...,None];same=a0[ix]==k;O2,P2,Q2=state(i)
            if not torch.equal(O2[ix][same],T[ix][same]): fail.append(('rows cut in place: the kept rows are not the old ones',i,w))
            if not torch.equal(P2,P*mk[:,None]) or not torch.equal(Q2,Q): fail.append(('queue after a cut',i,w))
            if bool((~same).any()): E['step']+=rel(O2[ix][~same],enc[~same]).tolist()
            for s_,h in zip(same.tolist(),hs): cuts['rows' if s_ else 'both' if int(r1[h])<int(r0[h]) else 'width']+=1
    WD=(8,6,4,3,2);RW=(128,112,96,80,64,48)
    for s in range(n):
        modes(S,kind)
        for i in range(m) if s else ():
            w,r=wd[at[i].long()].tolist(),kr[i].tolist()
            if i==0: g={h:(WD[h%5],128 if s==1 else 96 if s==2 else 64) for h in range(H) if s in(2,4) or s==1 and h%5}
            elif i==1: g={h:(WD[h%5],RW[1+h%5]) for h in range(H)} if s==1 else {h:(2,48) for h in range(H) if (w[h],r[h])!=(2,48)} if s==n//2 else {}
            elif i==2 and s==n//2:      # a new text in the slot, as refill285.renew
                at[2]=0;kr[2]=128;g={}
                for k in range(6):
                    for q in('codes','aux','qp','qps','qv','qvs'): D0[k][q][2]=0
            else:
                g={}
                for h in range(H):
                    c=[(b,q) for b in WD for q in RW if b<=w[h] and q<=r[h] and (b,q)!=(w[h],r[h])]
                    if c and rs.rand()<.12: g[h]=c[rs.randint(len(c))]
            if g: cut(i,g)
        modes(S,kind);inp=inputs(m,500+s);q,k,v,g,be=(x.float() for x in inp);hk=lambda x:R.RP.l2n(x.view(m,Hk,128)).repeat_interleave(H//Hk,1);q,k=hk(q)*128**-.5,hk(k);v=v.view(m,H,128);g=g.view(m,H).exp();be=be.view(m,H);pre=[state(i) for i in range(m)];tt=d170.TT.clone();Z.on();S.use();o=one(S,S158.step183,inp,1,0).view(m,H,128).float()
        for i in range(m):
            O,P,Q=pre[i];a=at[i].long();bits=wd[a];w=torch.stack([wt[int(x)][h] for h,x in enumerate(a)]);t=torch.full((H,),int(tt[i]),device=dev);h_=torch.stack([X.cq[int(x),0][8,h] for h,x in enumerate(a)]);mk=mask(i);kw=dict(kap=kap[a][:,None,None],tau=tau[a])
            def ref(M_):
                kk,qq=k[i]*M_,q[i]*M_;On,P1,Q1,A,_,T,_=R.write(cod,O,P,Q,X.kq[0][i],kk,v[i],g[i],be[i],bits,w,t,psi,h_,U,**kw);S_=O+torch.einsum('hmk,hmv->hkv',P,Q);bk=be[i][:,None]*kk;ex=g[i][:,None,None]*(S_-bk[:,:,None]*torch.einsum('hk,hkv->hv',kk,S_)[:,None])+bk[:,:,None]*v[i][:,None]
                Ap=g[i][:,None,None]*(P-bk[:,None]*(kk[:,None]*P).sum(-1,keepdim=True));dl=torch.einsum('hm,hmv->hv',((R.leave(P,Q,X.kq[0][i],kk,v[i],g[i],be[i])[0]-Ap)*qq[:,None]).sum(-1),Q);return On*M_[...,None],P1,Q1,T,bf(bf(torch.einsum('hk,hkv->hv',qq,ex))+dl)
            On,P1,Q1,T,rd=ref(mk);O2,P2,Q2=state(i);E['write']+=rel(O2,On).tolist();E['elem']+=(((O2-On).abs()>1e-3*T.abs().amax((1,2))[:,None,None]).float().mean((1,2))*128/kr[i]).tolist();E['queue']+=rel(torch.cat([P2,Q2],2),torch.cat([P1,Q1],2)).tolist();y=rel(o[i],rd);E['read']+=y.tolist();c=kr[i]<128
            if bool(c.any()): E['own']+=y[c].tolist();E['ctl']+=rel(o[i],ref(torch.ones_like(mk))[4])[c].tolist()
            zero=max(zero,float((O2*(1-mk)[...,None]).abs().amax()),float((P2*(1-mk)[:,None]).abs().amax()))
            if not all(bool(torch.isfinite(x).all()) for x in(O2,P2,Q2,o[i])): fail.append(('not finite',s,i))
            seen|=set(zip(bits.tolist(),kr[i].tolist()))
    Z.off();Qn=lambda x:'median %.2g, 99 %% %.2g, largest %.2g'%tuple(np.quantile(np.array(x),(.5,.99,1)))
    for k_,what in(('read','output of the write, relative error against plain torch'),('write','matrix after a write'),('elem','share of its kept values on another level'),('queue','queue after a write'),('step','matrix after a cut with a new width, convert - reference')): print(f'[rows] {what}: {Qn(E[k_])} ({len(E[k_])} heads)',flush=True)
    c,w=np.median(E['ctl']),np.median(E['own']);print(f'[rows] control, output of heads with r < 128 against a reference that keeps every row: median {c:.3g} (against the right one {w:.3g})')
    ok=not fail and zero==0 and np.quantile(E['read'],.99)<1e-3 and np.quantile(E['elem'],.5)<=2e-3 and np.mean(E['elem'])<=1e-2 and np.quantile(E['queue'],.95)<1e-3 and max(E['queue'])<5e-2 and max(E['step'])<1e-3 and c>10*max(w,1e-6) and len(seen)==30 and all(cuts.values())
    print(f'[rows] {m} rows, {n} writes, heads cut {cuts}, places seen {len(seen)} of 30; largest value in dropped rows {zero}; failures {fail[:5]} ({time.time()-t0:.0f} s)',flush=True);return ok
if __name__=='__main__':
    print(torch.cuda.get_device_name(),flush=True);gate(False);Z.on();Z.off();a=path(60,50);print('[k128]','PASS' if a else 'FAIL',flush=True);b=rows(24,40);print('[rows]','PASS' if b else 'FAIL');print('test285 unit','PASS' if a and b else 'FAIL');sys.exit(not(a and b))
