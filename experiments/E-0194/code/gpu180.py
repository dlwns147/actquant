"""gpu180.py (step 180): unit test of kern180.py / state180.py against the kernels in use (kern158.py), no model. gpu180.py [cpu] -> last line 'gpu180 PASS' / 'FAIL'. cpu = the kernel SOURCES run by trishim190.py (algebra, not the order of sums)
 1 bits    two stores (8 bit; mixed), gates a head: wholly in one store, split, empty, mode 1 (no correction), 0 (fp32 phase), 3 (other RSR table); 50 writes, closed loop, every byte of both stores, outputs, counters after every write, both paths on their own copies. synth: all widths, constants that make the guard fire on some heads;
           plan: widths, weights and constants of the plans in use, keys and values that repeat (the state grows structure)
 2 speed   24 layers, 100 rows, ms a step old and new: all 8 bit | all in the mixed store | half the heads in each; in a CUDA graph as the engine runs; and each kernel alone"""
import os,sys,time,json,types
CPU='cpu' in sys.argv[1:];sys.argv=sys.argv[:1];import torch,numpy as np,test190s1 as TS,sw194 as S,kern158 as K8;from sw194 import C,BN,G,K,V,d170
torch.set_grad_enabled(False);dev=torch.device('cpu' if CPU else 'cuda');QN=('codes','aux','qp','qps','qv','qvs');M=8;raw=lambda t:t.contiguous().reshape(-1).view(torch.uint8)
per=S.G.__dict__.get('per_from')
import gdn126s as GS,cmp191k as K9,gdn190r as G9
PER=GS.per_from(json.load(open(os.environ['E126_AUTO'].rsplit(':',1)[0]))['auto_max'])
if CPU:
    import trishim190 as TR;f0=TR.fake
    def fake():
        m=f0();tl=m['triton.language'];tl.exp2=TR.f1(torch.exp2);tl.sqrt_rn=TR.f1(torch.sqrt);tl.extra.cuda=types.SimpleNamespace(libdevice=tl.extra.libdevice);m['triton'].next_power_of_2=lambda n:1<<(n-1).bit_length();return m
    TR.fake=fake;TR.T.__or__=lambda s,o:s._bin(o,lambda a,b:a|b);N=TR.load_mods(('gdn98k','gdn98x','gdn126s','gdn190r','cmp191k','kern158','kern180'));GS,K9,G9,K8=N.gdn126s,N.cmp191k,N.gdn190r,N.kern158
    for n in('gdn126s','cmp191k','gdn190r','kern158','kern180'): sys.modules[n]=getattr(N,n)
import state180 as Z
K8.install()
LAM,EPS=32.,.2;H,Hk=32,16
def write(L,d,X,Y,g,TT,ly,inp,o,co,cs,ut,st,kap,tau,Hh=None):
    """the calls of state158.step158 for one store"""
    m=g.shape[0];K9.m0(L,d,Y,g,TT,ly,1);GS.step(*inp,o,L,d,X,L.xcls,True,m,L.H,Hk,K,V,M,NW=4,nw={},per=PER,mode=g.clamp(max=1),msel=1,chk=True,dm=1,tt=TT,sb=TT,ly=ly);K9.comp(L,d,X,Y,inp[1],inp[3],inp[4],co,cs,g,TT,kap,tau,ly,1,True,Hk);G9.step(L,d,X,g,TT,ut,st,LAM,ly,1)
def inputs(m,s,real):
    a=list(TS.inputs(m,H,Hk,torch.device('cpu'),s))
    if real:
        g=torch.Generator().manual_seed(11);B=torch.randn(5,m*Hk,K,generator=g);W=torch.randn(5,m*H,V,generator=g)*.5;g2=torch.Generator().manual_seed(s);e=lambda x,n:x[int(torch.randint(5,(1,),generator=g2))]+n*torch.randn(x.shape[1:],generator=g2);a[1]=e(B,.3).bfloat16();a[0]=e(B,.6).bfloat16();a[2]=e(W,.2).bfloat16();a[3]=torch.log(.98+.0199*torch.rand(m*H,generator=torch.Generator().manual_seed(4)));a[4]=(.02+.5*torch.rand(m*H,generator=g2)).bfloat16()
    return tuple(t.contiguous().to(dev) for t in a)
def bits(name,m,LA,LB,dA,coA,coB,kA,kB,n,real,ly=0,nl=1):
    d170.NLAY[0]=nl;t0=time.time();UT=TS.tables(None,1,H)[:,0].contiguous().to(dev);r=torch.Generator().manual_seed(9);z=lambda *s,t=torch.float32:torch.zeros(*s,dtype=t,device=dev)
    w=torch.randint(0,2,(m,H),generator=r);w[0]=0;w[1]=1;ga=torch.where(w==0,2,-1).int();gb=torch.where(w==1,2,-1).int();u=torch.rand(m,H,generator=r)
    if m>4: ga[2]=gb[2]=-1;ga[3]=torch.where(ga[3]==2,1,-1).int();gb[3]=torch.where(gb[3]==2,1,-1).int();ga[4]=0;gb[4]=-1
    ga[(ga==2)&(u<.15)]=3;gb[(gb==2)&(u<.15)]=3;ga,gb=ga.contiguous().to(dev),gb.contiguous().to(dev);TT=(torch.arange(m,dtype=torch.int32)*7+37).to(dev)
    seedB=TS.make_layer(LB.bits,m,torch.device('cpu'),6)[1];S2=[]
    for i in(0,1): S2.append([[LA,{q:dA[q].clone().to(dev) for q in QN},z(m,H,5),z(m,H,3),coA,kA],[LB,{q:seedB[q].clone().to(dev) for q in QN},z(m,H,5),z(m,H,3),coB,kB]])
    XY=[[z(m,H,K,V) for _ in 'xy'] for _ in 'on'];E={};bad=0;tot=0;codes=0
    for s in range(n):
        inp=inputs(m,100+s,real);O=[]
        for i in(0,1):
            (Z.on if i else Z.off)();o=z(m*H,V,t=torch.bfloat16)
            for (L,d,cs,st,co,(kap,tau)),g in zip(S2[i][::-1],(gb,ga)): write(L,d,*XY[i],g,TT,ly,inp,o,co,cs,UT,st,kap,tau)
            O.append(o)
        Z.off();TT+=1;lv=((ga>=1)|(gb>=1)).view(-1)
        def cmp(q,a,b):
            nonlocal bad,tot
            x=int((raw(a)!=raw(b)).sum());tot+=raw(a).numel();bad+=x
            if x and q not in E: E[q]=(s,x)
        cmp('o',O[0][lv],O[1][lv])
        for k,nm in((0,'A'),(1,'B')):
            for q in QN: cmp(nm+'.'+q,S2[0][k][1][q],S2[1][k][1][q])
            cmp(nm+'.CS',S2[0][k][2],S2[1][k][2]);cmp(nm+'.ST',S2[0][k][3],S2[1][k][3])
        if ly==nl-1: y=(ga>=2)|(gb>=2);cmp('Y',XY[0][1][y],XY[1][1][y])
        if bad and not CPU and s>=3 and s%10==0: print('   ',s,E,flush=True)
    c=[S2[0][k][2].double() for k in(0,1)];hit=[(x[...,1]/x[...,0].clamp_min(1))[x[...,0]>0] for x in c];fin=all(bool(torch.isfinite(S2[0][k][1]['aux'].float()).all()) for k in(0,1))
    print(f'[bits] {name}: {m} rows, {n} writes, widths {sorted(set(LB.bits))} + {sorted(set(LA.bits))}: {bad} of {tot} bytes differ {E}; guard: share of writes a head A {float(hit[0].mean()):.3f} B {float(hit[1].mean()):.3f}, heads never / always {[(int((h==0).sum()),int((h==1).sum())) for h in hit]}; codes changed by RSR a write {[round(float((S2[0][k][3][...,0].sum()/c[k][...,0].sum())),4) for k in(0,1)]}; finite {fin} ({time.time()-t0:.0f} s)',flush=True)
    return bad==0
def part1():
    ok=True;m,n=(5,3) if CPU else (100,50);g=torch.Generator().manual_seed(1);W8=torch.rand(H,K,generator=g)+.5;ky=(C.KAP,C.TAU)
    mix=[2,3,4,6,8,2,3,4]*4;coef=lambda b:((torch.rand(H,3,generator=g)-torch.tensor([.5,.5,.5]))*torch.tensor([.06,.8,.8])*(1+3*(torch.arange(H)%5==0))[:,None]).contiguous().to(dev)
    LA,dA=TS.make_layer([8]*H,m,torch.device('cpu'),5);LA=G.Lay(torch.tensor([8]*H),W8,dev);LB=G.Lay(torch.tensor(mix),torch.rand(H,K,generator=g)+.5,dev)
    ok&=bits('synth',m,LA,LB,dA,coef(8),coef(2),(127.,.01),(.5,.01),n,False)
    if CPU: return ok
    A,B=(torch.load(os.environ[e],map_location='cpu',weights_only=False)['plan'] for e in('E168_PLAN','E194_PLANB'));f=lambda c:np.load(C.coef_path(c));ca,cb=f(os.environ['E191_CMP']),f(os.environ['E194_CMPB'])
    co=lambda Z_,j:torch.tensor(np.stack([Z_[x][j] for x in('ah','bh','ch')],-1).astype(np.float32),device=dev).contiguous();kt=lambda Z_:(float(Z_['kap']),float(Z_['tau']))
    for j in(0,11,23):
        LA=G.Lay(*A[j][:2],dev);LB=G.Lay(*B[j][:2],dev);dA=TS.make_layer(LA.bits,m,torch.device('cpu'),7+j)[1];ok&=bits(f'plan layer {j}',m,LA,LB,dA,co(ca,j),co(cb,j),kt(ca),kt(cb),n,True,j,24)
    return ok
def speed(m=100,nl=24):
    A,B=(torch.load(os.environ[e],map_location='cpu',weights_only=False)['plan'] for e in('E168_PLAN','E194_PLANB'));z=lambda *s,t=torch.float32:torch.zeros(*s,dtype=t,device=dev);d170.NLAY[0]=nl;c0=torch.device('cpu');X,Y=z(m,H,K,V),z(m,H,K,V);UT=TS.tables(None,1,H)[:,0].contiguous().to(dev);TT=torch.full((m,),37,dtype=torch.int32,device=dev);S0=[];o=z(m*H,V,t=torch.bfloat16)
    for j in range(nl): S0.append([(L,{q:t.to(dev) for q,t in TS.make_layer(L.bits,m,c0,j)[1].items()},z(m,H,5),z(m,H,3),torch.rand(H,3,device=dev)*.01) for L in(G.Lay(*A[j][:2],dev),G.Lay(*B[j][:2],dev))])
    inp=inputs(m,3,True);R={};print(f'[speed] {m} rows, {nl} layers, width classes a layer in the mixed store {np.mean([len(s[1][0].xcls) for s in S0]):.1f}; heads by width {dict(zip(*np.unique(sum((s[1][0].bits for s in S0),[]),return_counts=True)))}',flush=True)
    for nm in('all 8 bit','mixed','half and half'):
        w=torch.zeros(m,H,dtype=torch.int32,device=dev);w[:]=dict(a=0,m=1).get(nm[0],0)
        if nm[0]=='h': w[:,::2]=1
        ga=torch.where(w==0,2,-1).int();gb=torch.where(w==1,2,-1).int()
        def step():
            for j,s in enumerate(S0):
                for (L,d,cs,st,co),g in((s[1],gb),(s[0],ga)): write(L,d,X,Y,g,TT,j,inp,o,co,cs,UT,st,.5,.05)
        for i,p in enumerate(('old','new')):
            (Z.on if i else Z.off)();step();step();torch.cuda.synchronize();gr=torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr): step()
            gr.replay();torch.cuda.synchronize();t=time.time()
            for _ in range(20): gr.replay()
            torch.cuda.synchronize();R[nm,p]=(time.time()-t)*50
            from torch.profiler import profile,ProfilerActivity
            with profile(activities=[ProfilerActivity.CUDA]) as pr:
                for _ in range(3): gr.replay()
                torch.cuda.synchronize()
            ks={e.key:(e.self_device_time_total/3000,e.count//3) for e in pr.key_averages() if e.key.startswith('_')};print(f'[speed] {nm}, {p}: {R[nm,p]:.1f} ms a step (graph); kernels, ms and launches a step',{k:(round(a,1),n) for k,(a,n) in sorted(ks.items(),key=lambda x:-x[1][0])},flush=True);del gr
    Z.off();print('[speed] old -> new, ms a step of 24 layers:',', '.join(f'{nm} {R[nm,"old"]:.1f} -> {R[nm,"new"]:.1f}' for nm in('all 8 bit','mixed','half and half')),flush=True);return True
if __name__=='__main__':
    if not CPU: print(torch.cuda.get_device_name(),flush=True)
    a=part1();b=CPU or speed();print('fused writes',Z.N);print('gpu180','PASS' if a and b else 'FAIL');sys.exit(not(a and b))
