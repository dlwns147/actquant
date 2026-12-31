"""test371.py unit [cpu] | cmp SLOW FAST (container; t371.sh; step 371): is the state codec of arm O plain the rivals'? Last line 'test371 .. PASS' / 'FAIL'
 unit  no model. Rows and stores of gpu183.py (its text read here), row weights and widths of the real plans. Rival = joint166.py's own step_near (text executed, d170.DM = 0, kernels with a gate a row, one store a plan) as arms N, A, H, I run it; ours = state183's step of joint371 (stores 8, 6, 4, 3, 2 bit, a gate a head) under d371.on
   fixed   all heads at 8 bit = arm N; plans G79g4 and G79g5 (A, H: heads at 2, 3, 4, 6, 8) held fixed. Both start from one matrix a head, coded by each side's own prompt-end call (theirs with DM = 0 and the unpatched fit); then the same writes, closed loop: codes, scales, queue of every head and the output, bytes that differ by width: 0 wanted
   cuts    heads go down between writes by state179.convert (slow path); the new levels against a plain torch fit written here from the published formulas (own sums), from the OLD stored matrix; levels on the stored scales: 0 may differ; row scales, then column scales given the stored row scales: one FP16 step off (order of sums) counted, more fails; ties counted; the encode of cut365.py (cut346.encode) = the stored bytes; queue copied; the kernel's decode in the next write = the torch decode
   control the same write with the launches of arm O (dither, lam 32) must differ: the test sees both
 cmp   two finished runs: tokens, log-probs, ends the same row by row (fields gen, st, stopped); the record of stored bytes (OUT.c346.json, E346_CRC=1) the same at every step kept; both logs: codes changed 0.0000, lam 0.0, d371's last line
cpu   kernel sources by trishim190.py (other order of sums than the card's, the same on both sides)"""
import os,sys,json,time
HERE=os.path.dirname(os.path.abspath(__file__));A_='/SSD/actquant_rloop/';mode=sys.argv[1]
def cmp(a,b):
    import re;R=[{r['group']:r for r in map(json.loads,open(A_+f'E-0194/b/{n}.jsonl'))} for n in(a,b)];ok=R[0].keys()==R[1].keys() and len(R[0])>0;n=0
    for g in R[0]:
        x,y=R[0][g],R[1][g];d=[q for q in x if q not in('rid','meta') and x[q]!=y.get(q)];n+=len(x['gen']);ok&=not d;d and print('[cmp]',g,'fields that differ',d,'first token off',next((i for i,(u,v) in enumerate(zip(x['gen'],y['gen'])) if u!=v),None))
    C=[dict((s,q) for s,q in json.load(open(A_+f'E-0194/b/{n}.jsonl.c346.json'))) for n in(a,b)];k=sorted(C[0].keys()&C[1].keys());f=0;bad=[]
    for s in k:
        for q in C[0][s]:
            f+=1
            if C[0][s][q]!=C[1][s].get(q): bad.append((s,q))
    ok&=len(k)>10 and C[0].keys()==C[1].keys() and not bad;print(f'[cmp] {len(R[0])} rows, {n} tokens: {"the same" if ok else "NOT the same or records differ"}; records of stored bytes at {len(k)} steps, {f} sums, that differ {len(bad)} {bad[:4]}')
    for s in(a,b):
        t=open(A_+f'E-0191/logs/{s}.log').read();r=re.findall(r'^\[br190\] rsr:.*$',t,re.M);e=re.findall(r'^\[d371\] end:.*$',t,re.M);z=bool(r) and all('codes changed 0.0000,' in x for x in r) and bool(e) and e[-1].endswith('plain codec: True') and bool(re.search(r'^\[br190\] table .*lam 0\.0$',t,re.M));ok&=z;print('[log]',s,r,e[-1:] and e[-1][:400],'PASS' if z else 'FAIL')
    return ok
if mode=='cmp': r=cmp(*sys.argv[2:4]);print('test371 cmp','PASS' if r else 'FAIL');sys.exit(not r)
assert mode=='unit' and os.environ.get('E371_PLAIN')=='1' and float(os.environ['E190_LAM'])==0,'through t371.sh'
import torch,numpy as np
_f=os.path.join(HERE,'gpu183.py');_s=open(_f).read()
for _a,_b,_n in(("BN.LAM=32.\n","",1),("if __name__=='__main__':","if __name__=='__gpu183__':",1),("G.Lay(torch.tensor(MIX if w is None else [w]*H),torch.rand(H,K,generator=g)+.5,dev)","G.Lay(torch.tensor(MIX if w is None else [w]*H),WTS[0],dev)",1)): assert _s.count(_a)==_n,('gpu183.py has changed',_a,_s.count(_a));_s=_s.replace(_a,_b)
sys.argv=[sys.argv[0]]+[a for a in sys.argv[2:] if a=='cpu'];WTS=[None]
exec(compile(_s,_f,'exec'),globals())
import statecodecs as SC,packed98 as P8,cut346 as C6,d371,joint166,dithlib170 as DL;NS=types.SimpleNamespace;QS=('qp','qps','qv','qvs')
if CPU:      # the fit is a kernel; without a card its torch original
    import importlib.util as IU;_p=IU.spec_from_file_location('sc_plain','/SSD/actquant_rloop/work/rloop/experiments/E-0067/code/statecodecs.py');_m=IU.module_from_spec(_p);_p.loader.exec_module(_m)
    def _fp(x,b,w,group=32): d,z_,r,c,_=_m.fit_codes(x,b,w,group);return d,r,c[:,:,0],z_
    C6.RF_=NS(fit_parts=_fp);BASE=_m.fit_codes
    def _fc(x,bits,w,group=32,u=None): return d170.fit_dither(x,bits,w,d170.CUR['layer'],d170.CUR['t'],d170.CUR['seed'],BASE,group,u)
    SC.fit_codes=_fc
FIT0=d170.fit_dither;NEAR=dict(vars(sys.modules['__main__']),C=C,d170=d170,BN=BN,CHK=False);exec(joint166.EXTRA,NEAR);step_near=NEAR['step_near']
half=lambda x:x.half().float()
steps=lambda a,b:(a.half().contiguous().view(torch.int16).int()-b.half().contiguous().view(torch.int16).int()).abs()      # FP16 steps between two positive scales
ALIVE=[]
def fit(x,w,b,r=None):
    """the published fit in plain torch: x [n, 128, 128], w [n, 128] -> level rule, levels, row scales, column scales. r: row scales to go on from (the stored ones), so a rounding of the sum behind r is not carried into c: the matrices lie on a grid of old levels, one FP16 step in r there moves many levels at once"""
    q=3. if b==2 else 2.**(b-1)-1;m=(x.view(-1,128,4,32).abs().mean(-1).repeat_interleave(32,-1) if b==2 else x.abs().mean(-1,keepdim=True).expand_as(x));r=half((m.clamp_min(1e-20)/w[:,:,None]).sqrt()) if r is None else r;y=x/r
    lev=lambda t:torch.where(t>=0,1.,-1.)*torch.where(t.abs()>=2,3.,1.) if b==2 else torch.round(t).clamp(-q,q)
    c=half((y.abs()/torch.full_like(y,q)).amax(1,keepdim=True));v=r*lev(y/c);ww=(w*w)[:,:,None];d=(ww*(v*v)).sum(1,keepdim=True);c=half(torch.where(d>0,(ww*v*x).sum(1,keepdim=True)/d.clamp_min(1e-30),c));return lev,lev(y/c),r,c
def parts(L,d,i,h):
    """stored levels, row scales, column scales of head h, row i"""
    b,co,ao,nb,na=L.heads[h];nr=512 if b==2 else 128;u=P8.unpack_codes(d['codes'][i:i+1,co:co+nb].reshape(1,128,-1),b).float()[0];a=d['aux'][i,ao:ao+na].float();return (u*2-3 if b==2 else u-(2**(b-1)-1)),a[:nr].view(128,-1).repeat_interleave(32 if b==2 else 128,1),a[None,nr:]
def one_head(L,d,m,h):
    b,co,ao,nb,na=L.heads[h];return [raw(d['codes'][:,co:co+nb]),raw(d['aux'][:,ao:ao+na]),torch.cat([raw(d[q].view(m,M,H,-1)[:,:,h]) for q in QS])]
def stores(m,bits,w,at0):
    """gpu183's stores with the widths of a plan in store 1 and its row weights in all; constants 0, no loss; heads in the stores at0"""
    global MIX
    MIX=list(bits);WTS[0]=w.float();_,S=setup(m,1);X=S158.X
    for t in(*S.co[0],*(c for q in S.M for c in q.co.values())): t.zero_()
    if hasattr(S,'_c'): del S._c
    XL.X[:]=0;XL.m[:]=1;Z.FX.clear();X.xl=[np.zeros((24,H),np.float32)]*4;X.wid=[6,4,3,2];X.use=[np.ones((24,H),bool)]*4;X.at[0][:]=torch.tensor(at0,dtype=torch.int8,device=dev);S158.__dict__.pop('step183',None);Z.drivers();S.use()
    import pre126 as PR;ALIVE.append(S.lay);PR._PL.clear();C6.reset();C6.B.pos={}      # pre126._plan keeps its index tables by id(layout): a layout of an earlier case, freed, can hand its id and table to a new one (t371 on the card, 12-31). The engine makes its layouts once and holds them
    base=lambda k:NS(dev=dev,lay=[S.lay[0][k]],base=NS(_pd={(0,dev):(torch.as_tensor(S.lay[0][k].bits).to(dev),S.lay[0][k].w.to(dev))},plan=None,group=32))
    for q,M_ in enumerate(X.M): M_.stub=base(q+2);M_.F={0:(torch.zeros(S.lay[0][q+2].NA,device=dev),None)}
    X.eng=NS(state_store=base(0));X.arr=np.full((6,m,24,H),-1);X.err=np.full((6,m,24,H),np.nan);W.sw={};return S,X,base
def seed(m,n): g=torch.Generator().manual_seed(n);return (torch.randn(m,H,K,V,generator=g)*torch.exp(torch.randn(m,H,K,1,generator=g)*.7)*torch.exp(torch.randn(m,H,1,V,generator=g)*.7)*.05).to(dev)
def rival(f,*a):
    """f as in a run of arm N, A, H, I: DM = 0, their fit, kernels with a gate a row, none of ours"""
    cs=dict(C.CS);Z.off();gate(True);d170.DM=0;keep=d170.fit_dither;d170.fit_dither=FIT0;C.CS.clear()
    try: return f(*a)
    finally: d170.DM=1;d170.fit_dither=keep;gate(False);Z.on();C.CS.clear();C.CS.update(cs)
def fixed(name,bits,w,m,n):
    t0=time.time();at0=[{8:0,6:2,4:3,3:4,2:5}[int(b)] for b in bits];S,X,base=stores(m,bits,w,at0);L1=S.lay[0][1];assert L1.bits==[int(b) for b in bits];D=S.d[0];R={q:t.clone() for q,t in D[1].items()};kind=torch.full((m,),2,device=dev);x0=seed(m,11)
    R.update(f32=S.d[0][0]['f32'].clone(),mode=kind.int().clone());ST=NS(L={0:L1},stub=base(1));bad={};tot=0
    for q in QS:
        for k in(0,2,3,4,5): D[k][q].copy_(R[q])
    for i in range(m):
        c,a=rival(S158.encode,ST,x0[i],0,0,dev);R['codes'][i],R['aux'][i]=c,a
        for k in sorted(set(at0)): T_=NS(L={0:S.lay[0][k]},stub=base(k));D[k]['codes'][i],D[k]['aux'][i]=S158.encode(T_,x0[i],0,0,dev)
    def look(s):
        nonlocal tot
        for h,b in enumerate(L1.bits):
            for q,x,y in zip(('codes','scales','queue'),one_head(L1,R,m,h),one_head(S.lay[0][at0[h]],D[at0[h]],m,h)): e=int((x!=y).sum());tot+=x.numel();bad[b,q]=bad.get((b,q),0)+e
    look(-1);SS=z(m,H,K,V)
    for s in range(n):
        inp=inputs(m,900+s);modes(S,kind);S.use();o=one(S,S158.step183,inp,1,0);oR=z(m*H,V,t=torch.bfloat16);rival(step_near,GS,None,0,*inp,oR,L1,R,SS,True,m,H,Hk,K,V,M,4,{},PER);x=int((raw(o)!=raw(oR)).sum());tot+=raw(o).numel();bad['all','output']=bad.get(('all','output'),0)+x;look(s)
    st=[float(q[...,0].sum()) for q in S.st[0]];n_={b:L1.bits.count(b) for b in sorted(set(L1.bits))};ok=not any(bad.values()) and not any(st);print(f'[fixed] {name}: {m} rows, {n} writes, heads by width {n_}: bytes that differ from the rival\'s store {sum(bad.values())} of {tot} { {k:v for k,v in bad.items() if v} }; codes changed by read-shaped rounding {st} ({time.time()-t0:.0f} s)',flush=True)
    # control: one more write by the launches of arm O
    inp=inputs(m,5000);keep={k:{q:D[k][q].clone() for q in('codes','aux',*QS)} for k in(0,2,3,4,5)};modes(S,kind);S.use();one(S,S158.step183,inp,1,0);p={k:D[k]['codes'].clone() for k in keep};mine=Z.Q.launches
    for k in keep: [D[k][q].copy_(t) for q,t in keep[k].items()]
    old=d371.KEEP['launches'];Z.Q.launches=lambda *a,**k:old(*a[:17],32.,1,*a[19:],**k)
    try: S.use();one(S,S158.step183,inp,1,0)
    finally: Z.Q.launches=mine
    c={}
    for h,k in enumerate(at0): b,co,_,nb,_=S.lay[0][k].heads[h];c.setdefault(b,[]).append(float((p[k][:,co:co+nb]!=D[k]['codes'][:,co:co+nb]).float().mean()))
    c={b:round(float(np.mean(v)),3) for b,v in sorted(c.items())};print(f'[control] {name}: the same write by arm O\'s launches (dither at 2 bit, lam 32): share of code bytes that differ, by width {c}',flush=True);return ok and all(v>.02 for v in c.values())
def cuts(w,m,n):
    t0=time.time();S,X,base=stores(m,[8]*H,w,[0]*H);D=S.d[0];L0=S.lay[0];at=X.at[0];kind=torch.full((m,),2,device=dev);x0=seed(m,12);T0=NS(L={0:L0[0]},stub=base(0));r=np.random.RandomState(4);sl=NS(state=dict(S=[D[0]]),items=[dict(_gen=[],x=dict(rid=str(i))) for i in range(m)]);e=dict(heads=0,levels=0,scales=0,far=0,ref=0,tie=0,fast=0,old=0,queue=0,read=0);mv={};fail=[];wd=[8,0,6,4,3,2]
    for i in range(m): D[0]['codes'][i],D[0]['aux'][i]=S158.encode(T0,x0[i],0,0,dev)
    own=lambda i:S158.own_mat(S158.stores(sl.state['S']),i,0,int(d170.TT[i])-1);qq=lambda i,h,k:torch.cat([raw(D[k][q].view(m,M,H,-1)[i,:,h]) for q in QS])
    for s in range(n):
        modes(S,kind)
        if s:
            for i in range(m):
                by={}
                for h in range(H):
                    c=[b for b in X.wid if b<wd[int(at[i,h])]]
                    if c and (r.rand()<.3 or i==0): by.setdefault(c[0] if i==0 else c[r.randint(len(c))],[]).append(h)      # row 0: 8 > 6 > 4 > 3 > 2, all heads
                for b in sorted(by,reverse=True):
                    hs=by[b];O=own(i);fr=[int(at[i,h]) for h in hs];q0=[qq(i,h,k) for h,k in zip(hs,fr)];S158.convert(X.eng,sl,i,(hs,b),100,chk=True,tally=lambda *a:None,bad=fail);to=2+X.wid.index(b);ht=torch.tensor(hs,device=dev);x=O[ht];lev,zr,rr,cr=fit(x,w[hs].to(dev).float(),b);t=torch.full((len(hs),),int(d170.TT[i])-1,device=dev)
                    co,au=C6.encode(X.M[to-2].stub,0,b,x,ht,t);ci,ai=S158.idx(L0[to],hs,dev);e['fast']+=int((co.reshape(-1)!=D[to]['codes'][i,ci]).sum())+int((raw(au)!=raw(D[to]['aux'][i,ai])).sum());q_=DL.dither_quad;DL.dither_quad=d371.KEEP['quad'];e['old']+=int((d371.KEEP['encode'](X.M[to-2].stub,0,b,x,ht,t)[0]!=co).sum()) if b==2 else 0;DL.dither_quad=q_
                    pt=[parts(L0[to],D[to],i,h) for h in hs];c1=fit(x,w[hs].to(dev).float(),b,torch.stack([p_[1].expand(K,V) for p_ in pt]))[3]
                    for j,h in enumerate(hs):
                        zs,rs,c_=pt[j];y=x[j]/rs/c_;e['heads']+=1;e['levels']+=int((lev(y)!=zs).sum());g=torch.cat([steps(rs,rr[j]).reshape(-1),steps(c_,c1[j]).reshape(-1)]);e['scales']+=int((g>0).any());e['far']+=int((g>1).sum());e['ref']+=int((zr[j]!=zs).sum());e['tie']+=int((y.abs()==2).sum() if b==2 else (y-y.floor()==.5).sum());e['queue']+=int((qq(i,h,to)!=q0[j]).sum());f=(wd[fr[j]],b);mv[f]=mv.get(f,0)+1
            modes(S,kind)
        pre=torch.stack([own(i) for i in range(m)]);S.use();one(S,S158.step183,inputs(m,700+s),1,0);e['read']+=int((S.Y.view(m,H,K,V)!=pre).sum())
    v=e['heads']*16384;ok=not fail and e['heads']>0 and not(e['levels'] or e['fast'] or e['queue'] or e['read'] or e['far']) and e['scales']<.25*e['heads'] and e['old']>0 and {b for _,b in mv}=={6,4,3,2}
    print(f"[cuts] {m} rows, {n} writes, {e['heads']} heads cut, from > to {dict(sorted(mv.items(),reverse=True))}: stored levels that are not the nearest to the old stored matrix on the stored scales {e['levels']} of {v} (ties met {e['tie']}); heads with a scale one FP16 step off the torch fit's {e['scales']}, further off {e['far']} values (row scales from the old matrix, column scales from it and the stored row scales); told only, levels that differ when the torch fit runs through on its own row scales {e['ref']}; encode of cut365.py against state179.convert {e['fast']} bytes; queue bytes changed {e['queue']}; kernel decode != torch decode in the next write {e['read']} values; control, 2-bit bytes the dithered encode would change {e['old']}; failures {fail[:3]} ({time.time()-t0:.0f} s)",flush=True);return ok
if __name__=='__main__':
    if not CPU: print(torch.cuda.get_device_name(),flush=True)
    assert BN.LAM==0 and SC.fit_codes.__name__==('_fc' if CPU else 'fit_codes_d'),'the engine\'s fit is not the one d170 wraps';gate(False);Z.on();d371.on(Z);d371.cuts();PL={n:torch.load(A_+f'E-0194/{n}.pt',map_location='cpu',weights_only=False)['plan'] for n in('U8','V178w2','V178w3','V178w4','V178w6','G79g4','G79g5','G79g6')};U=PL['U8'];same=all(torch.equal(PL[n][j][1].float(),U[j][1].float()) for n in PL for j in U);print('[plans] row weights of U8, V178w*, G79g4..6 the same, bit for bit:',same,flush=True);R_=dict(weights=same)
    mix=lambda n:next(j for j in sorted(PL[n]) if {int(b) for b in PL[n][j][0]}=={2,3,4,6,8});a,b=((1,2) if CPU else (24,60));R_['N']=fixed('all 8 bit = arm N',[8]*H,U[0][1],a,b)
    for n in('G79g4',) if CPU else('G79g4','G79g5'): j=mix(n);R_[n]=fixed(f'{n} layer {j}',[int(x) for x in PL[n][j][0]],PL[n][j][1],a,b)
    R_['cuts']=cuts(U[mix('G79g4')][1],*((1,5) if CPU else (16,12)));N=d371.N;print('[d371] launches of the test',N);R_['launches']=N['dither']==N['rsr']==0<N['two_bit'];print({k:'PASS' if v else 'FAIL' for k,v in R_.items()});print('test371 unit','PASS' if all(R_.values()) else 'FAIL');sys.exit(not all(R_.values()))
