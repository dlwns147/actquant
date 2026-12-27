"""gpu164p.py (step 164): GPU test of the packed KV store with a width a KV unit, one card -> last line 'gpu164p PASS' / 'FAIL'. Started by run164p.sh unit
 1 codec    as cpu164p.py codec, on the card: 4 and 3 bit = joint164.py's BF16 arena bit for bit, signed code at most 4e-3 relative (last digits of the matrix product)
 2 values   rows with a width a unit, layers 3 and 31, 50 blocks: window kernel at 'ieee' (its tf32 taken out, as why163.py): packed kernel within 2e-5 of fp64; BF16 path within 2e-5 without signed units, else twice the last BF16 digit. Then at tf32 as deployed: packed against BF16 path, same limits
 3 speed    all 8 layers, layouts of EQUAL code bytes: one width for all (3 bit) | a width a layer (K and V apart: 3 layers at 4, 2 at 3, 3 at 2 bit, another order in every row) | the same with all rows alike | a width a head (12, 8, 12 of the 32 units of a role, another order in every row); and all 4, all 2 bit:
            'expected' = 3/8 t(4) + 2/8 t(3) + 3/8 t(2) is the time of the mixture if mixing cost nothing. attn163.py (a width a block) at 3 bit beside it. Random codes, pages in random order. Told, no condition
 4 lowering one unit, its whole history, at 8K, 16K, 24K tokens: ms and working memory, pieces of 16, 64, 256 unit-blocks; all 32 units of a role at once; joint164.py's udown on the BF16 arena. Told, no condition"""
import os,sys,time,types,numpy as np,torch
torch.set_grad_enabled(False)
import cpu163 as T,cpu164p as C
ATT=T.ATT;M2=2**20;SY=lambda:torch.cuda.synchronize()
def tm(f,n):
    f();SY();torch.cuda.reset_peak_memory_stats();b=torch.cuda.memory_allocated();s,e=(torch.cuda.Event(enable_timing=True) for _ in 'ab');s.record();[f() for _ in range(n)];e.record();SY();return s.elapsed_time(e)/n,(torch.cuda.max_memory_allocated()-b)/M2
def values(g0,g1,dev,big):
    S=C.rows_(big);D=C.filled(g0,g1,max(big,20)+4,dev,S);ET=g1['ET'];p=ET.PREC;ET.PREC='ieee'
    try: o,v=C.compare(g0,g1,S,D,dev,'window at ieee',(3,31));o2,v2=C.compare(g0,g1,S,D,dev,'window at ieee, round 0',(3,31),'0')
    finally: ET.PREC=p
    o3,_=C.compare(g0,g1,S,D,dev,f'window as deployed, {p}: the first number is its tf32, not a condition',(3,31));w=all(x[3]<(2*x[4]+2e-5 if any(q==2 for q in S[x[1]][1]) and S[x[1]][0] else 2e-5) for x in o3);print(f'[values] ieee {v}, round 0 {v2}, as deployed packed = BF16 path {w}');return v and v2 and w
def layouts(N):
    """name -> widths [layers, rows, heads, (K, V)]"""
    rs=np.random.RandomState(4);full=lambda w:np.full((8,N,4,2),w,np.int32);L8=np.array([4,4,4,3,3,2,2,2]);H32=np.repeat([4,3,2],[12,8,12]);la,al,he=full(0),full(0),full(0)
    for o in(0,1):
        q=rs.permutation(L8)
        for r in range(N): la[:,r,:,o]=rs.permutation(L8)[:,None];al[:,r,:,o]=q[:,None];he[:,r,:,o]=rs.permutation(H32).reshape(8,4)
    return {'all 3 bit':full(3),'a width a layer':la,'a width a layer, rows alike':al,'a width a head':he,'all 4 bit':full(4),'all 2 bit':full(2)}
def relay(st,W,nb,seed=5):
    """the store holds nb blocks of every unit at widths W: tables and side data only; the codes are random anyway. Pages in random order"""
    import pkv164 as K;rs=np.random.RandomState(seed);A,N,H_=W.shape[:3];st.h[:]=0;st.w[:]=W;st.n[:]=nb;w=np.repeat(W[:,:,:,None,:],nb,3);k=np.arange(4);m=w[...,None]>k;pg=np.zeros(m.shape,np.int32);pg[m]=rs.permutation(st.cap[0])[:m.sum()]
    side=rs.permutation(st.cap[1])[:w.size].reshape(w.shape);ex=rs.permutation(st.cap[2])[:w[...,0].size].reshape(w[...,0].shape)
    for o in(0,1): st.h[:,:,:,:nb,6*o:6*o+4]=pg[...,o,:];st.h[:,:,:,:nb,6*o+4]=side[...,o]
    st.h[:,:,:,:nb,5]=np.where(w[...,0]==2,ex,0);st.tab.copy_(torch.from_numpy(st.h));st.wt.copy_(torch.from_numpy(st.w));f=lambda v,n,t:torch.full((n,),v,dtype=t,device=st.dev).view(torch.int16);bf,hf=torch.bfloat16,torch.float16
    st.S[:]=torch.cat([f(2.,256,bf),f(-2.,256,bf)])
    for o,p in((0,[f(1.,256,hf),f(-1.5,256,hf)]),(1,[f(1.,128,hf),f(-1.5,128,hf),f(1.,256,hf)])):
        z=side[...,o][w[...,o]==2]
        if len(z): st.S[st.t(z)]=torch.cat(p)
    st.X[:]=f(1.,128,hf);[st._count(r) for r in range(N)];return int(st.by.sum())
def speed(g1,dev,cases,reps):
    import pkv164 as K,pkv163 as K3,attn163,attn164
    for N,NT in cases:
        g1['J'].ov={};dev=='cuda' and torch.cuda.empty_cache();NB=NT//128;nb=NB-1;gn=torch.Generator(device=dev).manual_seed(3);f=lambda *s:torch.randn(*s,generator=gn,device=dev);C.setup(g1,1,1,dev);J=g1['J'];J.ov={};J.a2=torch.full((N,),nb*128,device=dev);st=K.Store(ATT,N,NB,(N*nb*256,N*nb*64,N*nb*32),dev);J.ov=st;st.C.random_(-2**31,2**31-1,generator=gn);[st.sg[o].random_(-2**31,2**31-1,generator=gn) for o in 'KV']
        wk,wv=(f(N,4,256,256).to(torch.bfloat16) for _ in 'KV');Lx=[types.SimpleNamespace(li=i,nkv=4,D=256,Tcap=1024,wk=wk,wv=wv) for i in ATT];done=torch.full((N,),nb*128,device=dev);lens=done+190;q=f(N,16,256);W=layouts(N);R={n:[] for n in W};B={}
        go=lambda at:[at(g1,q,L,done,lens,.0156,NT//1024) for L in Lx];nsp=(NB*128+2047)//2048;nst=nsp+2;buf=[torch.empty(N*4*nst*16,*s,device=dev) for s in((),(),(256,))];qw=q.contiguous()
        for k in range(reps):
            for n in list(W)[::1 if k%2==0 else -1]:
                B[n]=relay(st,W[n],nb,5+k);a=tm(lambda:go(attn164.attend),8);b=tm(lambda:[attn164.split(st,z,N,q,qw,done,*buf,.0156,nst,nsp) for z in range(8)],8);R[n].append((*a,b[0]))
        os.environ['PKV164_ROUND']='0';relay(st,W['a width a head'],nb);t0=tm(lambda:go(attn164.attend),8)[0];os.environ['PKV164_ROUND']='1'
        m={n:np.array(v).mean(0) for n,v in R.items()};s={n:np.ptp(np.array(v)[:,0]) for n,v in R.items()};J.ov=st=None;dev=='cuda' and torch.cuda.empty_cache()
        o3=K3.Store(ATT,N,NB,(N*nb*3,N*nb,1),dev);o3.C['K'].random_(-2**31,2**31-1,generator=gn);o3.C['V'].random_(-2**31,2**31-1,generator=gn);p=[np.random.RandomState(6).permutation(v).astype(np.int32) for v in o3.cap[:2]];o3.h[:,:nb,0]=3;o3.h[:,:nb,1:4]=p[0].reshape(N,nb,3);o3.h[:,:nb,5]=p[1].reshape(N,nb);o3.tab.copy_(torch.from_numpy(o3.h));sd=lambda v:torch.full((1024,),v,dtype=torch.bfloat16,device=dev).view(torch.int16);[o3.S[o].copy_(torch.cat([sd(2.),sd(-2.)]).expand_as(o3.S[o])) for o in 'KV'];J.ov=o3;t3=tm(lambda:go(attn163.attend),8)[0];J.ov={};o3=None
        x=lambda c:.375*m['all 4 bit'][c]+.25*m['all 3 bit'][c]+.375*m['all 2 bit'][c];u=m['all 3 bit'];print(f'[speed] {N} rows x {NT} tokens, 8 layers, ms a step (kernel of the stored blocks alone in brackets), {reps} rounds:')
        for n in W: print(f'    {n:28s} {m[n][0]:7.2f} ({m[n][2]:.2f})  against all 3 bit {m[n][0]/u[0]:.3f}  spread of the rounds {s[n]:.2f}  stored {B[n]/2**30:.3f} GiB, working {m[n][1]:.0f} MiB')
        print(f'    expected of the mixture       {x(0):7.2f} ({x(2):.2f}): a width a layer costs {100*(m["a width a layer"][0]/x(0)-1):+.1f} %, a width a head {100*(m["a width a head"][0]/x(0)-1):+.1f} % over it; head against layer {100*(m["a width a head"][0]/m["a width a layer"][0]-1):+.1f} %; a width a head folded (round 0) {t0:.2f}; attn163.py, a width a block, all 3 bit {t3:.2f}',flush=True)
    return True
def lowering(g0,g1,dev,sizes):
    import pkv164 as K
    def one(f):
        if dev=='cuda': SY();torch.cuda.reset_peak_memory_stats();b=torch.cuda.memory_allocated()
        t=time.time();f();SY();return (time.time()-t)*1e3,(torch.cuda.max_memory_allocated()-b)/M2 if dev=='cuda' else 0.
    for NT in sizes:
        nb=NT//128;st=None;g1['J'].ov={};g0['J'].ov={};dev=='cuda' and torch.cuda.empty_cache();L=[];E=[]
        for g,cap in((g0,None),(g1,(nb*256,nb*64,nb*32))):
            E.append(C.setup(g,1,nb,dev,cap));gn=torch.Generator(device=dev).manual_seed(4);l=g['J'].led[0]=C.U0();l.grow(nb);L.append(l)
            for i in ATT:
                for ro in 'KV': g['hput'](0,i,ro,0,T.data(gn,NT,dev),4,False)
        def ev(j,U): g=(g0,g1)[j];L[j].act(U);return one(lambda:g['down'](E[j],0,L[j],False))
        ev(1,[(31,2),(63,2)]);ev(0,[(31,2),(63,2)]);o=[]      # warm
        for c,h in((16,0),(64,1),(256,2)): os.environ['PKV164_CHUNK']=str(c);o.append(f'pieces of {c}: '+', '.join(f'{ro} {a} {t:.1f} ms {m:.0f} MiB' for ro,u in(('K',h),('V',32+h)) for a,(t,m) in(('4>3',ev(1,[(u,3)])),('3>2',ev(1,[(u,2)])))))
        os.environ['PKV164_CHUNK']='64';o.append('BF16 arena, joint164.udown: '+', '.join(f'{ro} {a} {t:.1f} ms {m:.0f} MiB' for ro,u in(('K',1),('V',33)) for a,(t,m) in(('4>3',ev(0,[(u,3)])),('3>2',ev(0,[(u,2)])))))
        for c in('64','256'):
            os.environ['PKV164_CHUNK']=c;z=(4,14) if c=='64' else (14,24);o.append(f'10 units of K and of V in one step, pieces of {c}: '+', '.join(f'{a} {t:.1f} ms {m:.0f} MiB' for a,(t,m) in((a,ev(1,[(u+k,w) for u in range(*z) for k in(0,32)])) for a,w in(('4>3',3),('3>2',2)))))
        os.environ['PKV164_CHUNK']='64';g1['J'].ov.audit();print(f'[lowering] {NT} tokens = {nb} blocks a unit ({nb*17408/M2:.2f} MiB at 4 bit)\n    '+'\n    '.join(o),flush=True)
    return True
def main(dev):
    global tm
    t0=time.time();ok=True;cu=dev=='cuda'
    def line(n,v):
        nonlocal ok
        ok&=bool(v);print(f'== {n} {"PASS" if v else "FAIL"} ({time.time()-t0:.0f} s)',flush=True)
    if cu: print(torch.cuda.get_device_name(),flush=True);v,g0,g1=C.codec(dev);line('codec',v)
    else:
        tm=lambda f,n:(f(),(1.,0.))[1];g0,g1=C.ns(False),C.ns(True);C.cpuk(g0,g1)
    line('values',values(g0,g1,dev,50 if cu else 18));line('speed',speed(g1,dev,((50,8192),(25,24576)) if cu else ((2,1024),),4 if cu else 1));line('lowering',lowering(g0,g1,dev,(8192,16384,24576) if cu else (512,)));print(f'gpu164p {"PASS" if ok else "FAIL"} {time.time()-t0:.0f} s',flush=True);return ok
if __name__=='__main__': sys.exit(not main('cuda'))
