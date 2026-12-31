"""test367.py cpu | compile | gpu (step 367): the engine's state code (gdn367.py) against hybridquant.quant.fake_quant
 cpu      the kernel SOURCE on the CPU (trishim190), small      compile  the real Triton compiler for a card, no GPU needed      gpu  the compiled kernel on one card (t367.sh)
 A  given matrices (8 kinds: normal; rows of unequal size; low rank + noise; constant rows; zero rows; rows of one sign; large offset, small spread; 1e-12), all widths: codes, scale, zero and values = fake_quant, bit for bit
 B  the PW step from a coded prompt state, queue empty, 300 tokens (cpu 10), all widths: after 1, 8, 9, 10, 300 writes (and every other one) stored values = fake_quant of the matrix the kernel coded, bit for bit; that matrix, the read and the queue against Algorithm 1 written out in torch from the same stored state (FP32: last digits)
 C  control: one scale moved by its last digit, one code by one level: A's comparison must see both      D (gpu) ms a decode step, 24 layers x 100 rows, beside the GGA kernel of today's arm S
Last line: test367 PASS"""
import os,sys,time,types,torch
W=sys.argv[1] if len(sys.argv)>1 else 'gpu';H0=os.path.dirname(os.path.abspath(__file__));E=os.path.join(H0,'..','..');sys.path[:0]=[H0,'/SSD/actquant_rloop/E-0187/codeq']+[os.path.join(E,p) for p in('E-0187/codeq','E-0190/code','E-0126/code','E-0098/code')]
import asym367 as A
torch.set_grad_enabled(False);K=V=128;M=8;WR=(1,8,9,10,300)
def fp8(x): a=x.abs().amax(-1,keepdim=True)/torch.full_like(x[...,:1],448.);f=torch.where(a>0,a,torch.ones_like(a));return (x/f).clamp(-448,448).to(torch.float8_e4m3fn),a[...,0]
val=lambda c,s:c.view(torch.float8_e4m3fn).float()*s[...,None]
def layer(b,m,H,dev):
    n=2048*b;L=types.SimpleNamespace(H=H,bits=[b]*H,NB=H*n,heads=[(b,h*n,h*256,n,256) for h in range(H)]);L.meta=torch.tensor([[b,h*n,h*256,-1] for h in range(H)],dtype=torch.int32,device=dev);A.uniform(L)
    z=lambda *s,t=torch.float32:torch.zeros(*s,dtype=t,device=dev);return L,dict(codes=z(m,L.NB,t=torch.uint8),asz=z(m,H,128,2),qp=z(m,M,H,K,t=torch.uint8),qps=z(m,M,H),qv=z(m,M,H,V,t=torch.uint8),qvs=z(m,M,H))
def inputs(g,m,H,Hk,dev):
    R=lambda *s:torch.randn(*s,generator=g);return tuple(x.to(dev).contiguous() for x in(R(m*Hk,K).bfloat16(),R(m*Hk,K).bfloat16(),(R(m*H,V)*.5).bfloat16(),(-.05*torch.rand(m*H,generator=g)),(.05+.9*torch.rand(m*H,generator=g)).bfloat16()))
def kinds(g,m,H,dev):
    R=lambda *s:torch.randn(*s,generator=g);x=R(m,H,K,V);o=[x,x*(3*R(m,H,K,1)).exp(),R(m,H,K,4)@R(m,H,4,V)+.05*x,torch.where(torch.arange(K)[:,None]%3==0,R(m,H,K,1)*.7,x),x*(torch.arange(K)[:,None]%2),x.abs()*.1+1e-3,100+1e-4*x,x*1e-12]
    return [y.float().to(dev).contiguous() for y in o]
def run(G9,dev,m,H,Hk,T,mul):
    import gdn126s as GS,gdn126 as G6
    g=torch.Generator().manual_seed(367);mode=torch.ones(m,dtype=torch.int32,device=dev);ids=list(range(m));og=torch.zeros(m*H,V,dtype=torch.bfloat16,device=dev)
    for b in A.WIDTHS:
        L,d=layer(b,m,H,dev);one=inputs(g,m,H,Hk,dev);n=0
        for i,X in enumerate(kinds(g,m,H,dev)):
            keep=X.clone();G9.step(*one,og,L,d,X,1,m,H,Hk,K,V,M,mode,b,mul(b),pre=1);v,ref=A.stored(L,d,ids),A.fq(X,b);q,s,z=A.enc(X,b);assert torch.equal(X,keep) and torch.equal(v,ref),(b,'kind',i,int((v!=ref).sum()));n+=v.numel()
            assert torch.equal(d['codes'],torch.stack([A.pack(q[r],b).flatten() for r in range(m)])) and torch.equal(d['asz'],torch.cat([s,z],-1)),(b,i,'codes, scale, zero')
            if i==0:      # C
                w=d['asz'].clone();d['asz'][0,0,5,0]=torch.nextafter(w[0,0,5,0],w.new_tensor(9.));c1=torch.equal(A.stored(L,d,ids),ref);d['asz'].copy_(w);d['codes'][0,7]^=1;c2=torch.equal(A.stored(L,d,ids),ref);assert not c1 and not c2,'the comparison sees nothing'
        S=.1*torch.randn(m,H,K,4,generator=g)@torch.randn(m,H,4,V,generator=g);S=S.to(dev)
        for r in range(m): A.put(L,d,r,S[r])
        L6=G6.Lay([b]*H,torch.ones(H,K),dev);_,d6=layer(b,m,H,dev);d6['aux']=torch.full((m,L6.NA),.1,dtype=torch.float16,device=dev);PER={2:dict(fq=1,nw=2),**{w:dict(wp=1,fq=1,nw=G9.NW[w]) for w in(3,4,6,8)}}
        X=torch.zeros(m,H,K,V,device=dev);ex=eo=0.;off=tot=0;rep=lambda x:x.view(m,Hk,K).float().repeat_interleave(H//Hk,1);l2=lambda x:x*(1/torch.sqrt((x*x).sum(-1,keepdim=True)+1e-6))
        for t in range(1,T+1):
            inp=inputs(g,m,H,Hk,dev);O=A.stored(L,d,ids);P,Q=val(d['qp'],d['qps']),val(d['qv'],d['qvs']);o=torch.zeros_like(og);G9.step(*inp,o,L,d,X,1,m,H,Hk,K,V,M,mode,b,mul(b));v,ref=A.stored(L,d,ids),A.fq(X,b)
            assert torch.equal(v,ref),(b,'write',t,int((v!=ref).sum()))
            q,k=l2(rep(inp[0]))*K**-.5,l2(rep(inp[1]));v_=inp[2].view(m,H,V).float();a=inp[3].view(m,H).exp();be=inp[4].view(m,H).float();era=lambda Y:a[...,None,None]*(Y-be[...,None,None]*k[...,None]*torch.einsum('bhk,bhkv->bhv',k,Y)[:,:,None])
            Ap=era(P.permute(0,2,3,1)).permute(0,3,1,2);c,sc=fp8(Ap);Rv=c.float()*sc[...,None];AO=era(O);full=AO+torch.einsum('bmhk,bmhv->bhkv',Rv,Q)+(be[...,None]*k)[...,None]*v_[:,:,None];ro=torch.einsum('bhk,bhkv->bhv',q,full);om=AO+Rv[:,0,:,:,None]*Q[:,0,:,None];om=om.contiguous()
            ex=max(ex,float((om-X).norm()/om.norm()));eo=max(eo,float((o.view(m,H,V).float()-ro).norm()/ro.norm()));off+=int((A.fq(om,b)-v).abs().gt(1e-4*om.abs().amax((-1,-2),keepdim=True)).sum());tot+=v.numel()
            P2,Q2=val(d['qp'],d['qps']),val(d['qv'],d['qvs']);dq=lambda x:(lambda y:y[0].float()*y[1][...,None])(fp8(x))[:,None];np_,nq=torch.cat([Rv[:,1:],dq(be[...,None]*k)],1),torch.cat([Q[:,1:],dq(v_)],1);e1,e2=float((P2-np_).norm()/np_.norm()),float((Q2-nq).norm()/nq.norm());cnt=int((d['qps'].abs().sum((0,2))>0).sum())
            if t in(1,9,T): print('[queue]',b,t,'u',f'{e1:.1e}','v',f'{e2:.1e}','v entries that differ',int((Q2!=nq).sum()),'of',nq.numel(),'slots in use',cnt,flush=True)
            GS.step(*inp,torch.zeros_like(og),L6,d6,torch.zeros_like(X),L6.xcls,1,m,H,Hk,K,V,M,per=PER,mode=mode,msel=1);same=all(torch.equal(d[n],d6[n]) for n in('qp','qps','qv','qvs'))
            assert same and e1<2e-2 and e2<2e-2 and cnt==min(t,8),(b,t,'queue',same,e1,e2,cnt)      # the queue holds no matrix: byte for byte the queue of arm S's kernel (gdn126s.py) fed the same writes. Torch's own FP8 breaks ties at another last digit of the scale (42 of 16,384 values, step 1): told, no fault (lead 12-31)
            if dev.type=='cpu' or t in WR or t%50==0: sys.stdout.flush()
        assert ex<(1e-5 if dev.type=='cpu' else 5e-3) and eo<1e-2 and off<=(1e-3 if dev.type=='cpu' else 1e-2)*tot,(b,ex,eo,off/tot)      # on the card torch's FP8 parts from the kernel's at ties (.26 % of the oldest pair's values), so the matrix does too: size of that, no more (lead 12-31, seen 1.4e-3 and .16 % at 8 bit before this bar)
        print(f'[test367] {b} bit: A {n} values of 8 kinds of matrix = fake_quant, bit for bit; B after each of {T} writes ({", ".join(str(x) for x in WR if x<=T)} among them) stored = fake_quant of the coded matrix, bit for bit; against Algorithm 1 in torch: matrix {ex:.1e}, read {eo:.1e} (BF16), values that round elsewhere {off/tot:.1e}',flush=True)
def cpu():
    import trishim190 as TS;f0=TS.fake
    def fake(): f=f0();f['triton.language'].uint8=torch.uint8;return f
    TS.fake=fake;m=TS.load_mods(('gdn98k','gdn98x','gdn126s','gdn367'));run(m.gdn367,torch.device('cpu'),2,2,1,10,lambda b:A.product(torch.device('cpu'),b))
def compile_():
    import gdn367 as G9;from triton.runtime.driver import driver;from triton.backends.compiler import GPUTarget
    driver.set_active(types.SimpleNamespace(get_current_device=lambda:89,get_current_stream=lambda d:0,get_current_target=lambda:GPUTarget('cuda',89,32),get_device_capability=lambda d=0:(8,9)))
    c=torch.device('cpu');g=torch.Generator().manual_seed(0)
    for b in A.WIDTHS:
        L,d=layer(b,2,32,c)
        for pre in(0,1): t=time.time();gr,p,k=G9.launch(*inputs(g,2,32,16,c),torch.zeros(64,V,dtype=torch.bfloat16),L,d,torch.zeros(2,32,K,V),1,2,32,16,K,V,M,torch.ones(2,dtype=torch.int32),b,1,pre);z=G9._sasym.warmup(*p,grid=gr,**k);assert 'cubin' in z.asm or 'ptx' in z.asm;s=z.asm['ptx'];print(f'[compile] sm_89 {b} bit PRE {pre}: {time.time()-t:.1f} s; correctly rounded divisions {s.count("div.rn")}, others {s.count("div.full")}, fused multiply-adds {s.count("fma.")}',flush=True)
def gpu():
    import gdn367 as G9,gdn126s as GS,gdn126 as G6;dev=torch.device('cuda');print('[test367]',torch.cuda.get_device_name(),'torch',torch.__version__,'; division by 2^b - 1 as a product:',{b:A.product(dev,b) for b in A.WIDTHS},flush=True);run(G9,dev,4,32,16,300,lambda b:A.product(dev,b))
    m=100;g=torch.Generator().manual_seed(1);inp=inputs(g,m,32,16,dev);X=torch.zeros(m,32,K,V,device=dev);o=torch.zeros(m*32,V,dtype=torch.bfloat16,device=dev);mode=torch.ones(m,dtype=torch.int32,device=dev);P={2:dict(fq=1,nw=2),**{b:dict(wp=1,fq=1,nw=G9.NW[b]) for b in(3,4,6,8)}};O=[]
    for b in A.WIDTHS:
        L,d=layer(b,m,32,dev);L6=G6.Lay([b]*32,torch.ones(32,K),dev);d['aux']=torch.full((m,L6.NA),.1,dtype=torch.float16,device=dev);mul=A.product(dev,b);d['asz'][...,0]=.01;d['asz'][...,1]=2**(b-1);r=[]
        for f in(lambda:G9.step(*inp,o,L,d,X,1,m,32,16,K,V,M,mode,b,mul),lambda:GS.step(*inp,o,L6,d,X,L6.xcls,1,m,32,16,K,V,M,per=P,mode=mode,msel=1)):
            f();torch.cuda.synchronize();t=time.time();[f() for _ in range(240)];torch.cuda.synchronize();r.append((time.time()-t)*100)
        O.append(f'{b} bit {r[0]:.1f} (GGA {r[1]:.1f})')
    print('[test367] D ms a decode step, state kernels of 24 layers, 100 rows:',', '.join(O))
dict(cpu=cpu,compile=compile_,gpu=gpu)[W]();print('test367 PASS')
