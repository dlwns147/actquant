"""gpu179k.py (step 179): GPU unit test of the packed KV store pkv179k.py and its kernel attn179k.py, one card (L40S), no model -> last line 'gpu179k PASS' / 'FAIL'. Started by run179k.sh unit179k
 1 codec    test179k.py codec on the card: every value a reader sees = win179.py's BF16 arena, bit for bit
 2 values   11 rows (tables, PM-KVQ, static), up to 50 blocks, layers 3 and 31: ring kernel at 'ieee' (its tf32 taken out): packed against dense fp64 under 2e-5; then as deployed under .02 (the driver's own limit)
 3 speed    a step's attention of 8 layers, a width a head, codes random, pages in random order; 50, 100, 200 rows; beside it the BF16 path of today at 50 rows, and what the store adds a step on the host: leave (every token), a new block with lowerings (one row in 128 tokens). Told, no condition"""
import os,sys,time,types,numpy as np,torch
torch.set_grad_enabled(False)
import test179k as X,pkv179k as K,win179 as W9
ATT,BF,M2=X.ATT,X.BF,2**20;SY=lambda:torch.cuda.synchronize()
def tm(f,n):
    f();SY();torch.cuda.reset_peak_memory_stats();b=torch.cuda.memory_allocated();s,e=(torch.cuda.Event(enable_timing=True) for _ in 'ab');s.record();[f() for _ in range(n)];e.record();SY();return s.elapsed_time(e)/n,(torch.cuda.max_memory_allocated()-b)/M2
def wall(f,n): f();SY();t=time.time();[f() for _ in range(n)];SY();return (time.time()-t)*1e3/n
def values(dev,big):
    S,P=X.fill(big,dev)
    if dev=='cpu': X.shim();X.twins(P.g0,P.g1);return X.values(S,P,'values',2e-5)
    ET=P.g1['ET'];p=ET.PREC;ET.PREC='ieee'
    try: a=X.values(S,P,'values, ring at ieee',2e-5)
    finally: ET.PREC=p
    return a&X.values(S,P,f'values as deployed, ring at {p}',.02)
def relay(st,W,nb,seed=5):
    """nb blocks of every unit at widths W [layers, rows, heads, (K, V)], pages in random order; side data 2 / -2"""
    rs=np.random.RandomState(seed);st.h[:]=0;st.w[:]=W;st.n[:]=nb;w=np.repeat(W[:,:,:,None,:],nb,3);m=w[...,None]>np.arange(4);pg=np.zeros(m.shape,np.int32);pg[m]=rs.permutation(st.cap[0])[:m.sum()];sd=rs.permutation(st.cap[1])[:w.size].reshape(w.shape)
    for o in(0,1): st.h[:,:,:,:nb,6*o:6*o+4]=pg[...,o,:];st.h[:,:,:,:nb,6*o+4]=sd[...,o]
    st.tab.copy_(torch.from_numpy(st.h));st.wt.copy_(torch.from_numpy(st.w));f=lambda v:torch.full((256,),v,dtype=BF,device=st.dev).view(torch.int16);st.S[:]=torch.cat([f(2.),f(-2.)]);[st._count(r) for r in range(st.rows)]
    for k,u in((0,pg[m]),(1,sd)): f=np.setdiff1d(np.arange(st.cap[k],dtype=np.int32),u);st.free[k][:len(f)]=f;st.nf[k]=len(f)
def speed(dev,cases,reps):
    cu=dev=='cuda'
    for N,NT in cases:
        cu and torch.cuda.empty_cache();NB=NT//128;nb=NB-1;P=X.Pair(1,2,dev);gn=torch.Generator(device=dev).manual_seed(3);g0,g1=P.g0,P.g1;P.st=None;g1['J'].ov={};g0['J'].ov={};P.E=[]
        if not cu: X.shim();X.twins(g0,g1)
        rs=np.random.RandomState(4);H32=np.repeat([4,3,2],[12,8,12]);he=np.zeros((8,N,4,2),np.int32)
        for o in(0,1):
            for r in range(N): he[:,r,:,o]=rs.permutation(H32).reshape(8,4)
        st=K.Store(ATT,N,NB,(N*(nb*192+64*4),N*NB*64),dev);st.C.random_(-2**31,2**31-1,generator=gn);J=g1['J'];J.ov=st;J.a2=done=torch.full((N,),nb*128,device=dev);wk,wv=(torch.randn(N,4,256,256,generator=gn,device=dev).to(BF) for _ in 'KV');Ly={i:types.SimpleNamespace(li=i,nkv=4,D=256,Tcap=1024,wk=wk,wv=wv,ak=torch.zeros(N,4*256*1024*3//8+4*256*8*4,dtype=torch.uint8,device=dev),av=torch.zeros(N,4*256*1024*3//8+4*256*8*4,dtype=torch.uint8,device=dev)) for i in ATT[:1]};Ly={i:types.SimpleNamespace(**dict(vars(Ly[ATT[0]]),li=i)) for i in ATT};q=torch.randn(N,16,256,generator=gn,device=dev);lens=done+66;meta=torch.tensor([[3,3,1024]]*N,dtype=torch.int32,device=dev)
        go=lambda g:[g['attend'](q,Ly[i],meta,done,lens,.0156,NT//1024) for i in ATT];R={}
        for n,W in(('a width a head',he),('all 2 bit',np.full_like(he,2)),('all 3 bit',np.full_like(he,3))): relay(st,W,nb);R[n]=[tm(lambda:go(g1),reps) for _ in range(2)]
        relay(st,he,nb);b=int(st.by.sum())
        # the host's part: every slot one V token; one row's block with 3 units lowered
        L=[];sl=types.SimpleNamespace(att=ATT,dev=dev,items=[1]*N,lens=[nb*128+66]*N,cache=types.SimpleNamespace(layers=Ly));J.led={};J.rows=[dict(rid='x',group='g',meta=dict(j='Tab'))]*N
        for r in range(N): l=X.L0('Tab',nb*128+66);l.u=he[:,r].transpose(2,0,1).reshape(-1).tolist();J.led[r]=l
        lv=wall(lambda:K.leave(sl,sl),20 if cu else 1);l=J.led[0];l.b=[0]*NB;l.nc=NB*128;l.wu=list(l.u);l.go([(i,l.u[i]-1) for i in [i for i in range(64) if l.u[i]>2][:3]]);t=time.time();K.new(sl,sl,0,nb,NB,torch.arange(nb*128,NB*128,device=dev)%256,l,False);SY();nw=(time.time()-t)*1e3;st.audit()
        print(f'[speed] {N} rows x {NT} tokens, 8 layers, ms a step: '+', '.join(f'{n} {min(x[0] for x in v):.2f}' for n,v in R.items())+f'; working memory {R["a width a head"][0][1]:.0f} MiB; stored {b/2**30:.2f} GiB (BF16 {N*NT*32768/2**30:.1f}); leave {lv:.2f} ms a step; a new block of one row with 3 units lowered {nw:.1f} ms',end='',flush=True)
        J.ov=st=None
        if N<=50:
            cu and torch.cuda.empty_cache();J=g0['J'];J.T2=NT;a=tuple(torch.randint(0,255,(N,4*256*NT*2),dtype=torch.uint8,generator=gn,device=dev) for _ in 'KV')
            for x in a: x.view(BF)[:]=1.
            J.ov={i:a for i in ATT};J.a2=done;J.dr=torch.zeros_like(done);J.meta2=torch.tensor([[16,16,NT]]*N,dtype=torch.int32,device=dev);print(f'; BF16 path of today {min(tm(lambda:go(g0),reps)[0] for _ in range(2)):.2f}',end='');J.ov={};a=x=None
        print(flush=True);P=None
    return True
def main(dev):
    t0=time.time();ok=True;cu=dev=='cuda'
    if cu: print(torch.cuda.get_device_name(),flush=True)
    for n,f in(('codec',lambda:X.codec(dev,900 if cu else 150)),('values',lambda:values(dev,50 if cu else 8)),('speed',lambda:speed(dev,((50,8192),(50,14336),(100,14336),(200,14336)) if cu else ((2,1024),),8 if cu else 1))):
        v=f();ok&=bool(v);print(f'== {n} {"PASS" if v else "FAIL"} ({time.time()-t0:.0f} s)',flush=True)
    print(f'gpu179k {"PASS" if ok else "FAIL"} {time.time()-t0:.0f} s',flush=True);return ok
if __name__=='__main__':
    c=sys.argv[1:]==['cpu']
    if c: torch.cuda.synchronize=lambda *a:None;torch.cuda.reset_peak_memory_stats=lambda *a:None;tm=lambda f,n:(f(),(1.,0.))[1]
    sys.exit(not main('cpu' if c else 'cuda'))
