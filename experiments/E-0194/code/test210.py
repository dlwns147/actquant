"""test210.py off [cpu] | on [cpu] | same | norm (container; test210.sh; step 210)
 off   switch off: kern210.py against the kernels before step 180 = arm X's (gpu183.py's test, its text read here): 6 stores with moves, and a store of 3 and of 2 bit: every byte equal
 on    switch on. two texts: the old kernels with the same change (d210.old) against kern210.py, one store of 3, 2, 4 bit: every byte equal; control: without the switch the 3-bit store differs
       ref: every write of stores 8 6 4 3 2 bit against ref210.py (torch), from the stored bytes; heads go down between writes by state179.convert itself (8 > 6 > 4 > 3 > 2 in row 1; 8 > 3 > 2 in row 0; others at random; row 2 taken over by a new text half way, its count set back), each step against one torch encode;
       phase: the kernel's decode of every head = the torch decode (count - 1), values that differ; controls: decode at the count itself, reference without the 3-bit dither
 same  smoke s179t against s179y (arm X, same texts, same table): a text's tokens and log-probs are equal until its first head is at 3 bit
 norm  3-bit heads over 1.5 x the norm of the exact state, closed loop on the two recorded texts of rec200/ (257 writes each), all 768 heads at 3 bit, K = 8: X (nearest, U3z), T (dither, U3dz), dither with X's constants; law left, read error -> E-0194/b/s210n.jsonl.npz"""
import os,sys,json,time
HERE=os.path.dirname(os.path.abspath(__file__));B='/SSD/actquant_rloop/E-0194/b/';mode=sys.argv[1]
def same():
    import numpy as np;A,Z,S=([json.loads(l) for l in open(B+n+'.jsonl')] for n in('s179y','s179t','s179t'));T=json.load(open('/SSD/actquant_rloop/E-0191/specs/s179t.json'))['rows'];bad=[];n=0;late=0
    for i,(x,y,r) in enumerate(zip(A,Z,T)):
        assert x['prompt_ids']==y['prompt_ids'] and x['seed']==y['seed'];p=len(x['prompt_ids']);t3=min([t for t,e in r['meta']['tab'] if any(w==3 for w,_ in e.get('m',[]))]+[10**9]);k=max(0,min(t3-p,len(x['gen']),len(y['gen'])));n+=k
        if x['gen'][:k]!=y['gen'][:k] or x['st'][:k]!=y['st'][:k]: bad.append((i,'tokens before a 3-bit head',k,'first off at',next((q for q in range(k) if x['gen'][q]!=y['gen'][q] or x['st'][q]!=y['st'][q]),None)))
        late+=x['st'][k:]!=y['st'][k:]
    print(f'[same] {n} tokens of {len(T)} texts before their first 3-bit head: {"EQUAL" if not bad else bad}; texts that differ after it: {late}');print('test210 same','PASS' if not bad and n>0 and late>0 else 'FAIL');return not bad and n>0 and late>0
def norm():
    import numpy as np,torch,ref210 as R0;torch.set_grad_enabled(False);R=R0.R;RP,MK=R.RP,R.MK;A='/SSD/actquant_rloop/';dev=torch.device('cuda');hs=[(j,h) for j in range(24) for h in range(32)];nh=768;G=3;n=nh*G;rep=lambda x:x.repeat(G,*[1]*(x.dim()-1))
    texts=[torch.load(f'{A}E-0194/rec200/rec_cal_01.jsonl.rec_{x}_R0.pt',map_location='cpu',weights_only=False,mmap=True) for x in('d2001S','d2006S')];co=lambda c:np.stack([np.load(f'{A}E-0191/out/coef/{c}_cmp.npz')[k].reshape(-1) for k in('ah','bh','ch')],-1)
    h=torch.tensor(np.concatenate([co('U3z'),co('U3dz'),co('U3z')]),dtype=torch.float32,device=dev);R0.M3[0]=torch.arange(G,device=dev).repeat_interleave(nh)>0;Kq=torch.full((n,),8,device=dev);UT=torch.tensor(np.load(A+'E-0190/out/basis_all/rsr_table_all.npz')['UT'][0]);U=rep(UT[...,:8].flatten(0,1).to(dev).float());cod=R.RD.CodecD(dev);psi=rep(cod.psi(hs,dev));w=rep(torch.stack([torch.as_tensor(texts[0]['layers'][j]['w'][q]) for j,q in hs]).to(dev));bits=torch.full((n,),3,device=dev)
    mx=torch.zeros(n,device=dev);gr=torch.zeros(n,4,4,dtype=torch.float64,device=dev);rd=[];hit=0;N=0
    for t in texts:
        I=RP.prep(t['inputs'],hs,t['Hk'],t['H'],dev,t['layers'][0]['l2']);ini=lambda f:torch.stack([f(t['init'][j],q) for j,q in hs]).to(dev);dq=lambda a,b:ini(lambda s,q:s[a][:,q].view(torch.float8_e4m3fn).float()*s[b][:,q][...,None]);O=ini(lambda s,q:s['O0'][q]).float();P,Q=dq('qp','qps'),dq('qv','qvs');S=R.read(O,P,Q);O,P,Q=map(rep,(O,P,Q));T0=t['init'][0]['TT0'];r=torch.zeros(2,n,dtype=torch.float64,device=dev)
        for i in range(t['T']):
            k,v,g,be=(I[z][i] for z in('k','v','a','b'));S,_=RP.gdn(S,k,v,g,be);M0=O;O,P,Q,A_,E,T,ht=R.write(cod,M0,P,Q,Kq,*map(rep,(k,v,g,be)),bits,w,torch.full((n,),T0+i,device=dev),psi,h,U);hit=hit+ht.double();N+=1
            if i>=16: gr+=R.gram(M0,A_-M0,E,O-T)
            Y=R.read(O,P,Q);Sx=rep(S);q=rep(I['q'][min(i+1,t['T']-1)]);r[0]+=torch.einsum('nk,nkv->nv',q,Y-Sx).pow(2).sum(1);r[1]+=torch.einsum('nk,nkv->nv',q,Sx).pow(2).sum(1);mx=torch.maximum(mx,torch.nan_to_num(Y.norm(dim=(1,2))/Sx.norm(dim=(1,2)).clamp_min(1e-15),nan=9e9,posinf=9e9))
        rd.append((r[0]/r[1].clamp_min(1e-300)).cpu().numpy())
    l=MK.fit(gr.cpu().numpy())[0];rd=np.stack(rd).mean(0);mx=mx.cpu().numpy();hit=(hit/N).cpu().numpy();c=[]
    for i,s in enumerate(('X: nearest, U3z','T: dither, U3dz','dither, U3z')):
        z=slice(i*nh,(i+1)*nh);b=np.nonzero(mx[z]>1.5)[0];c.append(len(b));print(f'[norm] 3 bit, {s}: heads over 1.5 x the exact norm {len(b)} of {nh} {[(int(q//32),int(q%32),round(float(min(mx[z][q],1e6)),2)) for q in b[np.argsort(-mx[z][b])][:24]]}; median |a| |b| |c| left {np.median(abs(l[z]),0).round(4)}; read error median {np.median(rd[z]):.5f} mean {np.clip(rd[z],0,10).mean():.5f}; brake {hit[z].mean():.4f}',flush=True)
    np.savez(B+'s210n.jsonl.npz',norm=mx.reshape(G,-1),law=l.reshape(G,nh,3),read=rd.reshape(G,-1),brake=hit.reshape(G,-1));print(f"[norm] GATE, the caller's: arm T {c[1]} heads, arm X {c[0]}");print('test210 norm done');return True
if mode in('same','norm'): sys.exit(not globals()[mode]())
assert mode in('off','on');import torch,numpy as np
if mode=='on': import d210;d210.old()
_f=os.path.join(HERE,'gpu183.py');_s=open(_f).read()
for _a,_b,_n in(("'kern180','kern183')","'kern180','kern183','kern210')",2),("if __name__=='__main__':","if __name__=='__gpu183__':",1),("import state180 as Z0,state183 as Z\n","import state180 as Z0,state183 as Z,kern210 as Q210;Z.Q=Q210\n",1),("G.Lay(torch.tensor(MIX if w is None else [w]*H),torch.rand(H,K,generator=g)+.5,dev)","lay_(torch.tensor(MIX if w is None else [w]*H),torch.rand(H,K,generator=g)+.5)",1)): assert _s.count(_a)==_n,('gpu183.py has changed',_a,_s.count(_a));_s=_s.replace(_a,_b)
sys.argv=[sys.argv[0]]+[a for a in sys.argv[2:] if a=='cpu']
def lay_(b,w): L=G.Lay(b,w,dev);L.wt=w.float();return L
exec(compile(_s,_f,'exec'),globals())
def ref(m,n):
    """as mix() of test207.py, K = 8, arm X's own stores and convert"""
    import types,ref210 as R0;R=R0.R;t0=time.time()
    if CPU:      # the engine's fit is a kernel; without a card its torch original on both sides
        import importlib.util as IU,statecodecs as SC;_sp=IU.spec_from_file_location('sc_plain',R.RP.E67+'/statecodecs.py');_m=IU.module_from_spec(_sp);_sp.loader.exec_module(_m);SC.fit_codes=lambda x,bits,w,group=32,u=None:d170.fit_dither(x,bits,w,d170.CUR['layer'],d170.CUR['t'],d170.CUR['seed'],_m.fit_codes,group,u)
    _,S=setup(m,1);X=S158.X;XL.m[:]=0;r=np.random.RandomState(3);kind=torch.full((m,),2,device=dev);X.wid=[6,4,3,2];X.use=[np.ones((24,H),bool) for _ in range(4)];S158.__dict__.pop('step183',None);Z.drivers();at=X.at[0];at[:]=0;L0,D0=S.lay[0],S.d[0];S.use();cod=R.RD.CodecD(dev)
    if CPU: cod.fit=_m.fit_codes
    psi=cod.psi([(0,h) for h in range(H)],dev);UT=BN.S.ut[0];U=(UT[0] if UT.dim()==4 else UT)[...,:8].float();wt=[L.wt.to(dev) for L in L0];NS=types.SimpleNamespace;base=lambda k:NS(dev=dev,lay=[L0[k]],base=NS(_pd={(0,dev):(torch.as_tensor(L0[k].bits).to(dev),wt[k])},plan=None,group=R.RP.GROUP))
    for q,M_ in enumerate(X.M): M_.stub=base(q+2);M_.F={0:(torch.zeros(L0[q+2].NA,device=dev),None)}
    X.eng=NS(state_store=base(0));X.arr=np.full((6,m,24,H),-1);X.err=np.full((6,m,24,H),np.nan);W.sw={};sl=NS(state=dict(S=[D0[0]]),items=[dict(_gen=[],x=dict(rid=str(i))) for i in range(m)]);dq=lambda c,z:c.contiguous().view(torch.float8_e4m3fn).float()*z.float()[...,None]
    def state(i,t=None):
        O=S158.own_mat(S158.stores(sl.state['S']),i,0,int(d170.TT[i])-1 if t is None else t);P=torch.zeros(H,8,128,device=dev);Q=P.clone()
        for k in set(at[i].tolist()): h=(at[i]==k).nonzero()[:,0];e=D0[k];P[h]=dq(e['qp'].view(m,8,H,128)[i],e['qps'].view(m,8,H)[i]).transpose(0,1)[h];Q[h]=dq(e['qv'].view(m,8,H,128)[i],e['qvs'].view(m,8,H)[i]).transpose(0,1)[h]
        return O,P,Q
    rel=lambda a,b:((a-b).flatten(1).norm(dim=1)/b.flatten(1).norm(dim=1).clamp_min(1e-20));wd=torch.tensor([8,0,6,4,3,2],device=dev);kap=torch.tensor([127.,0,127.,.5,.5,.5],device=dev);tau=torch.tensor([.01,0,.02,.02,.02,.02],device=dev);E={k:[] for k in('write','elem','elem3','queue','read','step','own3','ctl','ph')};fail=[];mv={};nY=0
    def step_to(i,w,hs):
        O,P,Q=state(i);a0=at[i].tolist();bad=[];S158.convert(X.eng,sl,i,(hs,w),100,chk=True,tally=lambda *a:None,bad=bad);fail.extend(bad);ix=torch.tensor(hs,device=dev);to=2+X.wid.index(w);t=torch.full((len(hs),),int(d170.TT[i])-1,device=dev);x=R0.once(cod,O[ix],torch.full((len(hs),),w,device=dev),wt[to][ix],t,psi[ix]);O2,P2,Q2=state(i);E['step']+=rel(O2[ix],x).tolist()
        if not(torch.equal(P2,P) and torch.equal(Q2,Q)): fail.append(('queue moved by a step',i,w))
        for h in hs: f=(int(wd[a0[h]]),w);mv[f]=mv.get(f,0)+1
    for s in range(n):
        modes(S,kind)
        if s>0:
            for i in range(m):
                if i==0: s==1 and step_to(0,3,list(range(H)));s==max(3,n//2) and step_to(0,2,list(range(0,H,2)))
                elif i==1: s<5 and step_to(1,[6,4,3,2][s-1],list(range(H if s<4 else H//2)))
                elif i==2 and s==n//2:      # a new text in the slot: 8 bit, no entry in the queue, its own count
                    at[2]=0;d170.TT[2]=5
                    for k in range(6):
                        for q in('qps','qvs'): D0[k][q].view(m,8,H)[2]=0
                else:
                    by={}
                    for h in range(H):
                        c=[b for b in X.wid if b<int(wd[at[i,h]])]
                        if c and r.rand()<.12: by.setdefault(c[r.randint(len(c))],[]).append(h)
                    for w in sorted(by,reverse=True): step_to(i,w,by[w])
            modes(S,kind)
        inp=inputs(m,500+s);q,k,v,g,be=(x.float() for x in inp);Hk_=lambda x:R.RP.l2n(x.view(m,Hk,128)).repeat_interleave(H//Hk,1);q,k=Hk_(q)*128**-.5,Hk_(k);v=v.view(m,H,128);g=g.view(m,H).exp();be=be.view(m,H);pre=[state(i) for i in range(m)];tt=d170.TT.clone();Z.on();S.use();o=one(S,S158.step183,inp,1,0).view(m,H,128).float();Y=S.Y.view(m,H,128,128)
        for i in range(m):
            O,P,Q=pre[i];a=at[i].long();bits=wd[a];w=torch.stack([wt[int(x)][h] for h,x in enumerate(a)]);t=torch.full((H,),int(tt[i]),device=dev);h_=torch.stack([S.co[0][int(x)][h] for h,x in enumerate(a)]).to(dev);b3=bits==3;Kq=torch.full((H,),8,device=dev);nY+=int((Y[i]!=O).sum());go=lambda:R.write(cod,O,P,Q,Kq,k[i],v[i],g[i],be[i],bits,w,t,psi,h_,U,kap=kap[a][:,None,None],tau=tau[a])
            On,P1,Q1,A,_,T,_=go();O2,P2,Q2=state(i);E['write']+=rel(O2,On).tolist();x=((O2-On).abs()>1e-3*T.abs().amax((1,2))[:,None,None]).float().mean((1,2));E['elem']+=x.tolist();E['elem3']+=x[b3].tolist();E['queue']+=rel(torch.cat([P2,Q2],2),torch.cat([P1,Q1],2)).tolist();Rv=R.leave(P,Q,Kq,k[i],v[i],g[i],be[i])[0];rd=A+torch.einsum('hmk,hmv->hkv',Rv,Q)+(be[i][:,None]*k[i])[:,:,None]*v[i][:,None];E['read']+=rel(o[i],torch.einsum('hk,hkv->hv',q[i],rd)).tolist()
            if bool(b3.any()): R0.M3[0]=False;c=go()[0];R0.M3[0]=True;E['ctl']+=rel(O2,c)[b3].tolist();E['own3']+=rel(O2,On)[b3].tolist();E['ph']+=rel(state(i,int(tt[i])+1)[0],O2)[b3].tolist()
    Z.off();Qn=lambda x:'median %.2g, 99 %% %.2g, largest %.2g'%tuple(np.quantile(np.array(x),(.5,.99,1)))
    for k_,what in(('write','matrix after a write, relative distance kernel - reference'),('elem','share of its values another level'),('elem3','the same, heads at 3 bit'),('queue','queue after a write'),('read','output of the write'),('step','matrix after a conversion, convert - reference')): print(f'[ref] {what}: {Qn(E[k_])} ({len(E[k_])} heads)',flush=True)
    med=lambda k:float(np.median(E[k]));print(f"[ref] phase: kernel decode != torch decode at count - 1: {nY} values. 3-bit heads, controls: reference without the 3-bit dither {med('ctl'):.3g}, decode at the next count {med('ph'):.3g}, right one {med('own3'):.3g}");need=[(8,3),(4,3),(3,2),(6,4)]
    ok=not fail and nY==0 and all(mv.get(f,0)>0 for f in need) and all(np.quantile(E[k],.5)<=2e-3 and np.mean(E[k])<=1e-2 for k in('elem','elem3')) and np.quantile(E['queue'],.95)<1e-3 and max(E['queue'])<5e-2 and np.quantile(E['read'],.99)<2e-2 and max(E['step'])<1e-3 and min(med('ctl'),med('ph'))>10*max(med('own3'),1e-6);print(f'[ref] {m} rows, {n} writes, heads converted from > to {dict(sorted(mv.items(),reverse=True))}; failures {fail[:5]} ({time.time()-t0:.0f} s)',flush=True);return ok
if __name__=='__main__':
    if not CPU: print(torch.cuda.get_device_name(),flush=True)
    mn=(4,2) if CPU else (60,30)
    if mode=='off': Q210.D3=False;gate(False);Z.on();Z.off();R_=dict(path=path(*((5,3) if CPU else (60,50))),row3=row(*mn,3),row2=row(*mn,2))
    else: Q210.D3=True;R_={f'row{w}':row(*mn,w) for w in(3,2,4)};Q210.D3=False;print('control, switch off in one of the two:');R_['control']=not row(*mn,3);Q210.D3=True;import d210;d210.torch3();R_['ref']=ref(*((4,8) if CPU else (24,40)))
    print({k:'PASS' if v else 'FAIL' for k,v in R_.items()});print('test210',mode,'PASS' if all(R_.values()) else 'FAIL');sys.exit(not all(R_.values()))
