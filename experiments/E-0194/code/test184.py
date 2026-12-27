"""test184.py [n | m ..] | dry SPEC.. (T184_PACK=1: the text for the packed KV store) (container, CPU): joint184.py + refill184.py. A part that is whole and of this code is not run again (15 min a call): start again until ALL PASS
  loop   test179.py's harness (real driver text, refill loop, ledger, KV store, checks; stub model and layer steps): its 12 PM-KVQ rows under arm N / M: 3 slots = 12 slots = killed and started again; bytes and widths = P's formula at every token (mk179.check); and = a run of arm P itself in tokens, bytes, widths, stored KV after every block
  kern   the writes, by the SOURCES of the kernels run program by program (trishim190.py), all 32 heads of layers 0, 11, 23 of the real plan U8, closed loop, 3 rows, 7 writes, and the prompt's coding through the driver's phook with the engine's fit_codes:
         n  the driver's own step_near. Stored codes = round to nearest of a fresh torch computation of the write (written here, from the paper's update: forget, queue, exiting write) with a fresh fit of the scales (statecodecs.py, a copy of its own that no dither patch has touched); the queue too. Prompt = plain rounding of the unscaled matrix
         m  the driver's own step_loss against arm R's own step (joint179.py: xl_layer + state158.step158) with constants U8a and loss A2F from their files, same matrices and inputs: codes, scales, queue bit for bit. Row 0 under the loss all the time, row 1 leaves it before write 3, row 2 has heads lowered in R before write 4 (up to there all 32 heads, after it the heads still at 8 bit)
NOT covered: compiled kernels, captured graph, real prompt pass, memory: smokes s179n, s179m (run184w.sh, k184.sh)"""
import os,sys,json,subprocess,shutil,glob,types
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,HERE);F1=os.path.join(HERE,'test179.py');_q=open(F1).read();a_="_n=__name__;__name__='cpu162c_part'";assert _q.count(a_)==1
# the stub has no write under the loss for a driver with one state store: the driver's xl_layer runs, the check sees the scaled matrix, then the stored scales are put back (the stub writes no codes)
_q=_q.replace(a_,"""_r("                for q in range(24): C.CS.setdefault(q,(None,z(N,32,5)))[1][st[q]['mode']==2,:,0]+=1","                XA=[]\\n                if XL and XL.act:\\n                    XL.TE=40;C.BUF.setdefault('Y',z(N,32,128,128));XA=[(st[q]['aux'],st[q]['aux'].clone()) for q in range(24)];[g['xl_layer'](q,lay[q],st[q]) for q in range(24)]\\n                    for r in live: C.BUF['Y'][r]=R.SWM.mat(lay[23],st[23],r,23,int(d170.TT[r])-1)\\n                [x.copy_(y_) for x,y_ in XA]\\n                for q in range(24): C.CS.setdefault(q,(None,z(N,32,5)))[1][st[q]['mode']==2,:,0]+=1")
_r("for q in range(24): st[q]['f32'][r]=c1.layers[q].recurrent_states[0][0]","for q in range(24): st[q]['f32'][r]=c1.layers[q].recurrent_states[0][0];st[q]['codes'][r]=torch.randint(0,255,st[q]['codes'][r].shape,generator=gq).to(u8);st[q]['aux'][r]=.1+.2*torch.rand(st[q]['aux'][r].shape,generator=gq)")
"""+a_)
_me,_fl=__name__,__file__;__name__='test179_part';exec(compile(_q,F1,'exec'),globals());__name__,__file__=_me,_fl;W=os.environ.get('T184_DIR','/tmp/test184');_env=env;_load=load
HD=dict(n=dict(driver='joint184',cmp='NONE',codec='nearest'),m=dict(driver='joint184',cmp='U8a',codec='comp'),p={})
def env(S):
    _env(S)
    if S['cmp']=='NONE': os.environ['E191_CMP']='ZERO'
def load(S):
    import refill184 as M;d=S['driver'];M.RF.driver=d;M.plan(S);t,F=M.text(d)
    if os.environ.get('T184_PACK'): import pkv179k;t=pkv179k.adapt(t)
    g=vars(M);g.update(__name__='refill184_driver',__file__=F);exec(compile(t,d,'exec'),g);M.setup(g);return M,g
def spec(a,mf):
    S=spec3('p');S.update(HD[a],mf=mf)
    for i in(0,2,6): S['rows'][i]['meta']['think']=150+40*i      # the stub writes </think> there: the added loss must go off
    for x in S['rows']: a=='p' or x['meta'].update(res='NONE' if a=='n' else 'A2F',gate=1)
    return S
def one(k,f,o):
    S=json.load(open(f));env(S);sys.argv=['refill184.py','--spec',f,'--out',o,'--no-graph'];M,g=load(S);G[0]=g;stub(g,S['driver'],S['rows'],int(os.environ['E93_MF']),o);g['W9'].S.hook=hook
    try: g['main']()
    except Kill: json.dump(DIG,open(o+'.dig0.json','w'));print('stopped as asked',flush=True);sys.exit(9)
    if os.path.exists(o+'.dig0.json'): z=json.load(open(o+'.dig0.json'));assert all(DIG.get(q,v)==v for q,v in z.items());DIG.update(z)
    if S.get('codec')=='nearest': assert g['d170'].DM==0 and not g['C'].CO.any() and g['BN'].ls126.step_ls is g['step_near']
    if S.get('codec')=='comp': assert sorted(v for v in g['XL'].off.tolist() if v>=0)==sorted(x['meta']['think']+1 for x in S['rows'] if 'think' in x['meta']),g['XL'].off.tolist()
    if S.get('codec')=='comp': assert g['d170'].DM==1 and g['BN'].ls126.step_ls is g['step_loss'] and g['C'].NAME=='U8a' and g['C'].K9.__name__=='cmp191k'
    json.dump(DIG,open(o+'.dig.json','w'))
LY,ST=(0,11,23),7
def kern(a,o):
    """a = n | m | r (arm R): the same matrices, inputs, seeds -> everything stored after every write"""
    import numpy as np,torch;torch.set_grad_enabled(False);cp=torch.device('cpu');A0='/SSD/actquant_rloop/E-0191/specs/';S=json.load(open(A0+dict(n='s179n',m='s179m',r='s179j')[a]+'.json'));f=o+'.spec.json';json.dump(S,open(f,'w'));env(S);sys.argv=['refill184.py','--spec',f,'--out',o,'--no-graph'];M,g=load(S);import trishim190 as TR,test190s1 as TS,fitref168      # after the engine, which must be imported first
    f0=TR.fake
    def fake():
        m=f0();tl=m['triton.language'];T=TR.T;tl.exp2=TR.f1(torch.exp2);tl.sqrt_rn=TR.f1(torch.sqrt);tl.broadcast_to=lambda x,s:T(x.t.expand(s),x.d);tl.extra.cuda=types.SimpleNamespace(libdevice=tl.extra.libdevice);m['triton'].next_power_of_2=lambda n:1<<(n-1).bit_length();return m
    TR.fake=fake;md=TR.load_mods(('gdn98k','gdn98x','gdn126s','gdn190r','cmp191k')+(('kern158',) if a=='r' else ()));fitref168._RF=TR.load_mods(('statequant.kernels._stepquant_triton','ref163')).ref163
    C,BN,d170,XL=(g[k] for k in('C','BN','d170','XL'));Gd=__import__('gdn126');K=V=128;Hb,Hk,m=32,16,3;C.K9,BN.G9=md.cmp191k,md.gdn190r;form=lambda f:{q:(torch.as_tensor(np.asarray(b)),torch.as_tensor(np.asarray(w)).float()) for q,(b,w) in torch.load(f,map_location='cpu',weights_only=False)['plan'].items()};pl=form(PT['U8']);lay={q:Gd.Lay(*pl[q],cp) for q in range(24)};z=lambda *s,t=torch.float32:torch.zeros(*s,dtype=t)
    KEYS=('codes','aux','qp','qps','qv','qvs');st={}
    for q in range(24): src=TS.make_layer([8]*32,m,cp,100+q)[1] if q in LY else {n:v for n,v in st[0].items() if n in KEYS};st[q]=dict({n:src[n].clone() for n in KEYS},f32=z(m,Hb,K,V) if q in LY else None,mode=torch.full((m,),2,dtype=torch.int32));assert st[q]['codes'].shape==(m,lay[q].NB) and st[q]['aux'].shape==(m,lay[q].NA)
    d170.TT=d170.SB=torch.arange(m,dtype=torch.int32)*7+37;UT=TS.tables(None,24,32);BN.S.ut=[UT[:,q].contiguous() for q in range(24)];BN.S.st=z(24,m,32,3);BN.S.writes={r:0 for r in range(m)};C.CS.clear();C.BUF.clear();per=md.gdn126s.per_from(json.load(open(os.environ['E126_AUTO'].rsplit(':',1)[0]))['auto_max']);sl=types.SimpleNamespace(state={'S':st},items=[dict(_gen=[],x=dict(rid=r)) for r in range(m)],lens=torch.zeros(m,dtype=torch.long))
    if a!='n':
        X=np.load(os.path.join(os.path.dirname(C.coef_path(C.NAME)),'RES78.npz'))['A2F'].astype(np.float32);XL.X=np.stack([X]*m);XL.on=np.ones(m,bool);XL.m=torch.ones(m);assert C.NAME=='U8a' and C.CO.any() and X.any()
    if a=='r':
        S158,V2=g['S158'],g['V2'];SW=V2.SW;SW.K9,SW.G9=md.cmp191k,md.gdn190r;S158.K=md.kern158;md.gdn126s._sts,md.cmp191k._m0,md.cmp191k._comp,md.gdn190r._rsr=(getattr(md.kern158,n) for n in('_sts','_m0','_comp','_rsr'));p2=form(PT['A2']);Z=np.load(C.coef_path('A2'));c2=np.stack([Z[x] for x in('ah','bh','ch')],-1).astype(np.float32);ss=types.SimpleNamespace(lay=lay,dev=cp,base=types.SimpleNamespace(plan=pl,_pd={},group=32));SW.LIM={};SW.COPY=False;SW.alloc(ss,m,pl,p2,C.CO,c2,(C.KAP,C.TAU),(C.KAP,C.TAU));S158.W.sw={};S158.alloc(ss,m);S158.X.eng=eng=types.SimpleNamespace(state_store=ss);XL.acc=torch.zeros(2,24,m,32);XL.lay=lay
        def step(GS,j,*b): g['xl_layer'](j,b[6],b[7]);S158.step158(GS,None,j,*b)
    elif a=='m': XL.acc=torch.zeros(2,24,m);XL.co={j:torch.tensor(C.CO[j]).contiguous() for j in range(24)};step=lambda GS,j,*b:g['step_loss'](GS,None,j,*b)
    else: d170.DM=0;C.CO[:]=0;step=lambda GS,j,*b:g['step_near'](GS,None,j,*b)
    out=dict(mat=[],lay=[]);dump=lambda q:{n:st[q][n].clone() for n in KEYS};out['s0']={q:dump(q) for q in LY};out['w']={q:pl[q][1] for q in LY}
    for s in range(ST):
        if a!='n' and s==3: XL.m[1]=0.
        if a=='r' and s==4: S158.convert(eng,sl,2,[q*32+h for q in LY for h in range(5,32,3)],1000)
        for q in LY:
            inp=TS.inputs(m,Hb,Hk,cp,1000*q+s);O=torch.zeros(m*Hb,V,dtype=torch.bfloat16);SS=z(m,Hb,K,V);step(md.gdn126s,q,*inp,O,lay[q],st[q],SS,True,m,Hb,Hk,K,V,8,4,{},per);out[s,q]=dict(dump(q),inp=inp,O=O,T=SS)
        d170.TT.add_(1);print('[test184 kern]',a,'write',s+1,flush=True)
    # the prompt, through the driver's own wrapper
    J=g['J'];SC=__import__('statecodecs');gen=torch.Generator().manual_seed(3);J.rows=[S['rows'][0]];box=[]
    def quantize(S_,q): d170.CUR.update(layer=q,t=0);v=SC.fit_codes(S_,*pl[q],32,None);box.append((v[1].clone(),v[2].clone(),v[3].clone()));return v[0]
    bs=types.SimpleNamespace(quantize=quantize);g['phook'](bs,None if a=='r' else C.Z['ph'] if g['SPEC']['codec']=='comp' else None,cp,1);J.pr=0
    if a=='r': J.ph=torch.tensor(np.asarray(C.Z['ph']),dtype=torch.float32)
    P0=torch.randn(1,32,128,128,generator=gen)*torch.rand(1,32,1,128,generator=gen);[bs.quantize(P0.clone(),q) for q in LY];out.update(P0=P0,pr=box,ph=np.asarray(C.Z['ph']) if a!='n' else None);out['sc']=SC.__file__;torch.save(out,o);print('[test184 kern]',a,'done',flush=True)
def fresh(o):
    """arm N against a torch computation written here"""
    import torch,importlib.util as U,packed98 as P;D=torch.load(o,weights_only=False);sp=U.spec_from_file_location('sc_own',D['sc']);SC=U.module_from_spec(sp);sp.loader.exec_module(SC);F8=torch.float8_e4m3fn;qe=0.;n=df=near=qn=qd=dq_=0;far=nf=0.;fits=heads=0;te=fe=0.
    un=lambda x:(P.unpack_codes(x['codes'].reshape(3,32,128,-1),8).float()-127,x['aux'].reshape(3,32,2,128)[:,:,0].float(),x['aux'].reshape(3,32,2,128)[:,:,1].float());dq=lambda c,s:c.view(F8).float()*s[...,None]
    def f8(x): s=x.abs().amax(-1,keepdim=True)/448;y=(x/torch.where(s>0,s,1.)).clamp(-448,448).to(F8);return y.view(torch.uint8),s[...,0]
    for q in LY:
        old=D['s0'][q];w=D['w'][q]
        for s in range(ST):
            x=D[s,q];_,k,v,ga,be=(t.float() for t in x['inp']);k=k.view(3,16,128);k=(k/(k.square().sum(-1,keepdim=True)+1e-6).sqrt()).repeat_interleave(2,1);v,al,be=v.view(3,32,128),ga.view(3,32).exp(),be.view(3,32);bk=be[...,None]*k
            z0,r0,c0=un(old);M=r0[...,None]*c0[:,:,None]*z0;A=al[...,None,None]*(M-bk[...,None]*torch.einsum('rhk,rhkv->rhv',k,M)[:,:,None])      # forget what the gate and the new key take
            Kq,Vq=dq(old['qp'],old['qps']),dq(old['qv'],old['qvs']);Kq=al[:,None,:,None]*(Kq-bk[:,None]*(k[:,None]*Kq).sum(-1,keepdim=True));kc,ks=f8(Kq);Kq=dq(kc,ks);T=A+Kq[:,0][...,None]*Vq[:,0][:,:,None]      # the oldest of the 8 writes enters the matrix
            nk,nks=f8(bk);nv,nvs=f8(v);want=dict(qp=torch.cat([kc[:,1:],nk[:,None]],1),qps=torch.cat([ks[:,1:],nks[:,None]],1),qv=torch.cat([old['qv'][:,1:],nv[:,None]],1),qvs=torch.cat([old['qvs'][:,1:],nvs[:,None]],1))
            for c_,s_ in(('qp','qps'),('qv','qvs')): e=x[c_]!=want[c_];qn+=e.numel();qd+=int(e.sum());u,t=dq(x[c_],x[s_])[e],dq(want[c_],want[s_])[e];qe=max(qe,float(((u-t).abs()/torch.maximum(u.abs(),t.abs())).max()) if e.any() else 0.,float(((x[s_]-want[s_]).abs()/want[s_].clamp_min(1e-30)).max()))      # a byte may differ only by one FP8 level (1/8 of the value at most; 1/2 at the smallest): the unrounded value lay on a tie
            z1,r1,c1=un(x);te=max(te,float((x['T'].view_as(T)-T).abs().amax()/T.abs().amax()));_,zf,rf,cf,_=SC.fit_codes(T,torch.full((32,),8),w,32,None);e=zf!=z1;n+=e.numel();df+=int(e.sum());sm=(rf[...,0]==r1).all(-1)&(cf[:,:,0]==c1).all(-1);y=T/(rf*cf);d=e&sm[...,None,None];dq_+=int(d.sum());far=max(far,float(((y%1)-.5).abs()[d].max()) if d.any() else 0.);fits+=int(sm.sum());heads+=96;fe=max(fe,float(((rf[...,0]-r1)/r1).abs().max()),float(((cf[:,:,0]-c1)/c1).abs().max()))
            yk=x['T'].view_as(T)/(r1[...,None]*c1[:,:,None]);e=torch.round(yk).clamp(-127,127)!=z1;near+=int(e.sum());nf=max(nf,float(((yk%1)-.5).abs()[e].max()) if e.any() else 0.);old=x
    pr=0
    for i,q in enumerate(LY): v=SC.fit_codes(D['P0'],torch.full((32,),8),D['w'][q],32,None);pr+=sum(int((a!=b).sum()) for a,b in zip(D['pr'][i],v[1:4]))
    ok=near<=1e-5*n and nf<1e-4 and dq_<=1e-5*n and far<1e-4 and fe<=2**-9 and fits>=.99*heads and qd<=1e-4*qn and qe<=.5 and te<1e-6 and pr==0
    print(f"[test184] n: {n} stored codes ({len(LY)} layers x 32 heads x 3 rows x {ST} writes). (1) nearest level of the kernel's own target on the stored scales: all but {near}, those within {nf:.0e} of a tie. (2) against the fresh computation: targets agree to {te:.0e}; {fits} of {heads} head fits have the same FP16 scales (the others: one row factor or column factor lay on an FP16 tie, columns follow it; 1 or 2 steps, {fe:.1e}); in the same ones {dq_} codes differ, within {far:.0e} of a tie, {df} in all. Queue: {qd} of {qn} bytes differ (largest {qe:.3f} of the value, one FP8 level). Prompt: codes and scales = plain rounding of the unscaled matrix, {pr} differ:",'PASS' if ok else 'FAIL',flush=True);return ok
def same(om,ors):
    import torch;A,B=(torch.load(f,weights_only=False) for f in(om,ors));low=set(range(5,32,3));n=bad=0;raw=lambda t:t.contiguous().view(torch.uint8);ch=0
    for s in range(ST):
        for q in LY:
            x,y=A[s,q],B[s,q];assert all(torch.equal(a,b) for a,b in zip(x['inp'],y['inp']))
            for r in range(3):
                for h in range(32):
                    if r==2 and s>=4 and h in low: continue
                    c=h*16384;a=h*256;e=not(torch.equal(x['codes'][r,c:c+16384],y['codes'][r,c:c+16384]) and torch.equal(raw(x['aux'][r,a:a+256]),raw(y['aux'][r,a:a+256])) and all(torch.equal(raw(x[k][r,:,h]),raw(y[k][r,:,h])) for k in('qp','qps','qv','qvs')) and torch.equal(raw(x['O'].view(3,32,128)[r,h]),raw(y['O'].view(3,32,128)[r,h])));n+=1;bad+=e
                    if s: ch+=not torch.equal(x['codes'][r,c:c+16384],A[s-1,q]['codes'][r,c:c+16384])
    pr=sum(not torch.equal(a,b) for u,v in zip(A['pr'],B['pr']) for a,b in zip(u,v));diff=sum(not torch.equal(A[ST-1,q]['codes'][0],A[ST-1,q]['codes'][1]) for q in LY);ph=float(abs(A['ph']-1).max());ok=not bad and not pr and ph>0 and ch
    print(f"[test184] m: {n} head-writes against arm R's own step (row 2: R lowers {len(low)} heads a layer before write 5, only heads still at 8 bit are looked at from there): {bad} differ in codes, scales, queue or read value; prompt: {pr} of {3*len(LY)} differ (scale 'ph' of U8a up to {ph:.1e} off 1):",'PASS' if ok else 'FAIL',flush=True);return ok
def all184(A_):
    import numpy as np;os.makedirs(W,exist_ok=True);H=__import__('hashlib').sha256(b''.join(open(HERE+'/'+f,'rb').read() for f in('joint184.py','refill184.py','test184.py'))).hexdigest();fail=0
    if not(os.path.exists(W+'/src') and open(W+'/src').read()==H): shutil.rmtree(W);os.makedirs(W);open(W+'/src','w').write(H)
    V_=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2');V_.pop('RF_SAVE',None);J=[]
    for a in ('p',*A_): [json.dump(spec(a,m),open(f'{W}/{a}_{k}.json','w')) for k,m in(('a',3),('b',12))]
    def go(k,args,done,want=0,**e):
        if os.path.exists(done): return
        J.append((k,args,done,want,e))
    for a in A_:
        go('k'+a,['kern',a,f'{W}/k{a}.pt'],f'{W}/k{a}.pt');a=='m' and go('kr',['kern','r',f'{W}/kr.pt'],f'{W}/kr.pt')
        go(a+'_a',['one','a',f'{W}/{a}_a.json',f'{W}/{a}_a.jsonl'],f'{W}/{a}_a.jsonl.dig.json');go(a+'_b',['one','b',f'{W}/{a}_b.json',f'{W}/{a}_b.jsonl'],f'{W}/{a}_b.jsonl.dig.json')
        go(a+'_c0',['one','c',f'{W}/{a}_a.json',f'{W}/{a}_c.jsonl'],f'{W}/{a}_c.jsonl.dig0.json',9,CPU162_KILL='900',RF_SAVE=f'{W}/{a}_keep');go(a+'_c1',['one','c',f'{W}/{a}_a.json',f'{W}/{a}_c.jsonl'],f'{W}/{a}_c.jsonl.dig.json',RF_SAVE=f'{W}/{a}_keep')
    go('p_a',['one','a',f'{W}/p_a.json',f'{W}/p_a.jsonl'],f'{W}/p_a.jsonl.dig.json');R=[];import time
    while J or R:      # four at a time; a killed run's second half waits for the first
        for j in list(J):
            if len(R)<4 and not(j[0].endswith('_c1') and not os.path.exists(j[2].replace('.dig.json','.dig0.json'))): J.remove(j);R.append((subprocess.Popen([sys.executable,'-u',HERE+'/test184.py',*j[1]],stdout=open(f'{W}/{j[0]}.log','w'),stderr=subprocess.STDOUT,env=dict(V_,**j[4])),j))
        for q,j in list(R):
            if q.poll() is not None:
                R.remove((q,j))
                if q.returncode!=j[3]: fail+=1;J[:]=[x for x in J if not(j[0].endswith('_c0') and x[0]==j[0][:-1]+'1')];print('[test184] FAIL',j[0],'\n'+'\n'.join(l[:900] for l in open(f'{W}/{j[0]}.log').read().splitlines()[-14:]),flush=True)
        time.sleep(1)
    if fail: print('[test184] FAIL');sys.exit(1)
    N=lambda f:np.load(f+'.j107.npz');rd=lambda f:[json.loads(l) for l in open(f)]
    for a in A_:
        K.check(f'{W}/{a}_a.json',f'{W}/{a}_a.jsonl')
        for k in 'bc': bad,n,nz,*_=cmp(f'{W}/{a}_a.json',f'{W}/{a}_a.jsonl',f'{W}/{a}_{k}.jsonl');fail+=bool(bad);print(f"[test184] {a}: 3 slots = {dict(b='12 slots',c='killed and started again')[k]}, {n} states and caches, {nz} record arrays:",'the same PASS' if not bad else f'FAIL {bad[:8]}',flush=True)
        p,q=N(f'{W}/p_a.jsonl'),N(f'{W}/{a}_a.jsonl');bad=[n for n in('ledger','pw','last','n2','M','maxb','first','plen') if not np.array_equal(p[n],q[n])]+[(x['rid'],'text') for x,y in zip(rd(f'{W}/p_a.jsonl'),rd(f'{W}/{a}_a.jsonl')) if x['gen']!=y['gen'] or x['st']!=y['st']];u,v=(json.load(open(f'{W}/{x}_a.jsonl.dig.json')) for x in('p',a));bad+=[n for n in set(u)|set(v) if u[n][1]!=v[n][1] or a=='m' and u[n][2]!=v[n][2]];fail+=bool(bad);t=int((q['last']-q['plen']).sum());print(f"[test184] {a}: against arm P's own run: bytes, widths, tokens, records at {t} row-tokens and stored KV at {len(u)} block ends:",'the same PASS' if not bad else f'FAIL {bad[:8]}',flush=True)
        fail+=not(fresh(f'{W}/kn.pt') if a=='n' else same(f'{W}/km.pt',f'{W}/kr.pt'));[print(l[:330]) for l in open(f'{W}/{a}_a.log').read().splitlines() if l.startswith('[j166]') or 'CHECKS' in l]
    print('[test184]',*A_,'FAIL' if fail else 'ALL PASS');sys.exit(bool(fail))
if __name__=='__main__':
    m=sys.argv[1:] or ['n','m']
    if m[0]=='one': one(*m[1:4])
    elif m[0]=='kern': kern(*m[1:3])
    elif m[0]=='dry1': dry9(m[1])
    elif m[0]=='dry': [subprocess.run([sys.executable,'-u',__file__,'dry1',f],check=True) for f in m[1:]]
    else: all184(m)
