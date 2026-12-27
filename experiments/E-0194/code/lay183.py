"""lay183.py [new]: ttgir of the four old kernels (new: + kern183) for sm_89, no GPU: the layout of every reduction (the order of a sum follows from it), registers and spills. Dumps to /tmp/l180/NAME_BC.{ttgir,ptx}"""
import os,sys,types,json,re,subprocess
A_=sys.argv[:];new='new' in sys.argv;sys.argv=sys.argv[:1];import time,torch,sw194 as S,test190s1 as TS,kern158 as K8;from triton.runtime.driver import driver;from triton.backends.compiler import GPUTarget;from sw194 import C,G,K,V
driver.set_active(types.SimpleNamespace(get_current_device=lambda:89,get_current_stream=lambda d:0,get_current_target=lambda:GPUTarget('cuda',89,32),get_device_capability=lambda d=0:(8,9)));cp=torch.device('cpu');m,H,Hk=2,8,4;K8.install();D='/tmp/l180';os.makedirs(D,exist_ok=True)
def show(n,b,x):
    t=x.asm['ttgir'];al=dict(re.findall(r'^(#\w+) = (.*)$',t,re.M));open(f'{D}/{n}_{b}.ttgir','w').write(t);open(f'{D}/{n}_{b}.ptx','w').write(x.asm['ptx']);open(f'{D}/{n}_{b}.cubin','wb').write(x.asm['cubin'])
    r=subprocess.run(['cuobjdump','-res-usage',f'{D}/{n}_{b}.cubin'],capture_output=True,text=True).stdout;r=' '.join(r.split())[-120:]
    R=[];ax='?';alias=lambda e:re.sub(r'#\w+',lambda q:al.get(q[0],q[0]),e);sh=lambda e:re.sub(r'#ttg.blocked<\{|\}>|sizePerThread|threadsPerWarp|warpsPerCTA|order| = ','',e)
    for l in t.splitlines():
        if '"tt.reduce"' in l: ax=None
        if ax is None and l.strip().startswith('})'):
            ax=re.search(r'axis = (\d)',l);ax=ax[1] if ax else '?'
            q=l[l.index(' : (')+4:].split(') ->')[0]
            if '#' in q: R.append((ax,sh(alias(q)))) 
    print(f'== {n} BC {b}: {r}');
    for q in R: print('   ',*q)
class Rec:
    def __init__(s,f,n): s.f,s.n=f,n
    def __getitem__(s,g):
        def run(*a,**k): show(s.n,k['BC'],s.f.warmup(*a,grid=g,**k))
        return run
import gdn126s as GS,cmp191k as K9,gdn190r as G9,d170;print(GS.__file__,d170.__file__)
if not new:
    for M,n in((GS,'_sts'),(K9,'_m0'),(K9,'_comp'),(G9,'_rsr')): setattr(M,n,Rec(getattr(M,n),n))
bits=[2,3,4,6,8,2,3,8];L,d=TS.make_layer(bits,m,cp,1);X=torch.zeros(m,H,K,V);g=torch.full((m,H),2,dtype=torch.int32);tt=torch.tensor([5,6],dtype=torch.int32);inp=TS.inputs(m,H,Hk,cp,1);o=torch.zeros(m*H,V,dtype=torch.bfloat16);per=GS.per_from(json.load(open(os.environ['E126_AUTO'].rsplit(':',1)[0]))['auto_max']);print(per)
if not new:
    L32=G.Lay(torch.tensor([32]*H),torch.ones(H,K),cp);GS.step(*inp,o,L32,dict(d,aux=torch.zeros(m,H*K*V*2,dtype=torch.float16)),X,L32.xcls,True,m,H,Hk,K,V,8,NW=4,nw={},per=None,mode=g,msel=0,qsh=0)
    K9.m0(L,d,X,g,tt,3,1);GS.step(*inp,o,L,d,X,L.xcls,True,m,H,Hk,K,V,8,NW=4,nw={},per=per,mode=g.clamp(max=1),msel=1,chk=True,dm=1,tt=tt,sb=tt,ly=3);K9.comp(L,d,X,X.clone(),inp[1],inp[3],inp[4],torch.zeros(H,3),torch.zeros(m,H,5),g,tt,.5,.05,3,1,True,Hk);G9.step(L,d,X,g,tt,torch.zeros(2,H,K,9),torch.zeros(m,H,3),32.,3,1)
else:
    import kern183 as Q;gh=int(A_[A_.index('gh')+1]) if 'gh' in A_ else 2;md={0:g,1:g[:,0].contiguous(),2:g[:,0].contiguous()}[gh];at=torch.zeros(m,H,dtype=torch.int8) if gh==2 else None;lo=(torch.zeros(m,H),torch.ones(m),torch.zeros(m,H)) if 'loss' in A_ else None
    S_=torch.zeros(m,H,11,128);l=Q.launches(L,d,inp,o,S_,X,md,at,0,tt,3,torch.zeros(H,3),torch.zeros(m,H,5),.5,.05,torch.zeros(2,H,K,9),torch.zeros(m,H,3),32.,1,per,True,Hk,8,'last' in A_,None,lo)
    for f,g_,a,k in l:
        t0=time.time();show('k1' if f is Q._k1 else 'k2',k['BC'],f.warmup(*a,grid=g_,**k));print('   compile',round(time.time()-t0,1))
    f,g_,a,k=Q.f32_launch(torch.zeros(m,H,K,V),inp,o,torch.arange(H,dtype=torch.int32),md,at,0,True,Hk);show('f32',32,f.warmup(*a,grid=g_,**k))
