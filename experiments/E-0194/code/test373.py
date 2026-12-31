"""test373.py [1 | 9 | 90 | s | all] (CPU, tf4cpu; the parts take 20 to 110 s each, all of them about 4 minutes): is the state code of hy373.py the engine's? No model, no GPU.
WHAT IS COMPARED  hy373.each / fold (torch, batched) with the SOURCE TEXT of the engine's kernels, kern207.py (_k1, _k2: write at every token) and kern300.py (_f1, _k2, _key: once in 9), run program by program on the CPU by E-0190/code/trishim190.py
  random layers of 32 heads with widths 2 3 4 6 8 mixed, random queue, inputs in the engine's own types. BEFORE every write the torch side is set to what the kernel has stored (decoded codes, queue), so an early rounding does not hide a later one
  kernel mode 1 (no RSR, no correction): dm 1 = arms n at 3 4 6 8 bit and d at 2 bit; dm 0 = n at 2 bit. Kernel mode 2 with a = b = c = 0, lam 32: arm r
  read out (BF16), matrix after the write (share of codes on another level), row and column scales by that, queue bytes decoded; for once in 9: 20 writes, two folds, the total by what the next fold makes of it
  s has no engine counterpart: held against hy363.scode (torch) with equal draws and w = 1
NOT COMPARED  the compiled Triton kernels (order of FP32 sums on the card), the loop that calls them, the convert steps"""
import os,sys,time,types,torch
HERE=os.path.dirname(os.path.abspath(__file__));E=os.path.join(HERE,'..','..')
for p in('E-0187/code','E-0187/codeq','E-0190/codeq','E-0190/code','E-0191/code','E-0126/code','E-0098/code','E-0176/code','E-0170/code','E-0097/code','E-0096/code','E-0095/code','E-0094/code','E-0093/code','E-0092/code','E-0067/code','E-0067'): sys.path.append(os.path.join(E,p))
import hy373 as Y,trishim190 as TR
f0=TR.fake
def fake():
    m=f0();tl=m['triton.language'];tl.exp2=TR.f1(torch.exp2);tl.sqrt_rn=TR.f1(torch.sqrt);tl.store=lambda p,v,mask=None:TR.store(p,v if isinstance(v,TR.T) else TR.T(torch.tensor(v,dtype=p.b.dtype)),mask);tl.extra.cuda=types.SimpleNamespace(libdevice=tl.extra.libdevice);m['triton'].next_power_of_2=lambda n:1<<(n-1).bit_length();return m
TR.fake=fake;TR.NM[torch.int8]='int8';TR.DT['int8']=torch.int8;TR.T.__or__=lambda s,o:s._bin(o,lambda a,b:a|b);TR.T.__ne__=lambda s,o:s._bin(o,lambda a,b:a!=b,cmp=True)
N=TR.load_mods(('kern183','kern207','kern300'));K7,K3=N.kern207,N.kern300
sys.modules['e61']=types.SimpleNamespace(fq_masked=None,fq_asym=None)      # weight / KV fakes the store helpers import and never call; the real file needs the model
import test190s1 as TS
def pack(v,b): v=v.int();x=((v[...,None]>>torch.arange(b))&1).flatten(-2).unflatten(-1,(-1,8));return (x<<torch.arange(8)).sum(-1).to(torch.uint8)      # little-endian bit string, the kernels' _unpack; packed98's own takes even widths only
def unpk(p,b): x=((p.int()[...,None]>>torch.arange(8))&1).flatten(-2).unflatten(-1,(-1,b));return (x<<torch.arange(b)).sum(-1)
_x=torch.randint(0,64,(3,128));assert torch.equal(pack(_x,6),TS.P.pack_codes(_x,6)) and torch.equal(unpk(pack(_x%8,3),3),_x%8);TS.P.pack_codes,TS.P.unpack_codes=pack,unpk
K=V=128;H,Hk=32,16;MIX=[2,3,4,6,8,2,3,4]*4;PER={c:dict(fq=1,nw=4,wp=0) for c in Y.W};LY=5;z=torch.zeros;psi=Y.psi32(LY,'cpu');fails=[]
def matrix(L,d,m,ph,dm):
    """decoded codes [m, H, K, V]; ph [m, H] phase count of the stored 2-bit codes"""
    o=z(m,H,K,V)
    for r in range(m):
        for h in range(H):
            q,rf,c=TS.unpack(L,d,r,h);o[r,h]=rf*c*((q-2*Y.phase(ph[r,h].long(),psi[h])).clamp(-3,3) if L.bits[h]==2 and dm else q)
    return o
def queue(d,m): f=lambda a,s:(a.view(torch.float8_e4m3fn).float()*s[...,None]).transpose(1,2).contiguous();return f(d['qp'],d['qps']),f(d['qv'],d['qvs'])
def pick(r,dm):
    """arm of every head of row r: 0 = mode 1, 1 = RSR"""
    n=['n8','n6','n4','n3','d2' if dm else 'n2'] if r==0 else ['r8','r6','r4','r3','r2'];return n
def setup(m,seed):
    L,d=TS.make_layer(MIX,m,torch.device('cpu'),seed)
    for n in d: d[n][1:]=d[n][:1].clone().expand_as(d[n][1:])
    return L,d
def arms(rule,r,dm): g=Y.Grp(rule,[a+'/'+rule for a in pick(r,dm)],'cpu');return g,torch.tensor([[int(a[1]) for a in g.names].index(b) for b in MIX])
def run(rule,dm,steps,seed=3):
    t0=time.time();m=2 if dm else 1;L,d=setup(m,seed);U=torch.randn(H,K,8,generator=torch.Generator().manual_seed(1))*.12;ut=torch.cat([U,(U*U).sum(-1,keepdim=True)],-1);ut=torch.stack([ut,ut]).contiguous();mode=torch.tensor([1,2][:m],dtype=torch.int32);at=z(m,H,dtype=torch.int8);tt=torch.full((m,),37,dtype=torch.int32);cs,st,S,YY,o=z(m,H,5),z(m,H,3),z(m,H,11,128),z(m,H,K,V),z(m*H,V,dtype=torch.bfloat16);kq=torch.full((m,H),8,dtype=torch.int32);co=z(9,H,3)
    F=dict(fk=z(m*8*Hk*K,dtype=torch.bfloat16),fv=z(m,8,H,V,dtype=torch.uint8),fvs=z(m,8,H,dtype=torch.float16),fg=z(m,8,H),fb=z(m,8,H,dtype=torch.bfloat16),fn=z(m,H,dtype=torch.uint8),push=z(m,H,dtype=torch.int32),ph=torch.full((m,H),-1,dtype=torch.int32),fc=z(m,H,dtype=torch.int32),tb=z(m,H,K,V));ar=torch.arange(H);e=dict(read=0.,level=[0,0,0,0,0],queue=0.,n=[0]*5);T=None;p9=torch.full((m,H),36);wd=[2,3,4,6,8];ctl=[]
    for s in range(steps):
        i1=TS.inputs(1,H,Hk,torch.device('cpu'),100+s);inp=tuple(x.repeat(m,*[1]*(x.dim()-1)).contiguous() for x in i1);y=(i1[0].view(1,1,Hk,K),i1[1].view(1,1,Hk,K),i1[2].view(1,1,H,V),i1[3].view(1,1,H),i1[4].view(1,1,H));f=s%9==8
        if rule=='1': M=matrix(L,d,m,(tt-1)[:,None].expand(m,H),dm);P,Q=queue(d,m);ls=K7.launches(L,d,inp,o,S,YY,mode,at,0,tt,LY,co,cs,127.,.01,ut,st,32.,dm,PER,True,Hk,8,1,kq)
        else:
            if T is None: M=matrix(L,d,m,p9,dm);T=M.clone()
            ls=K3.launches(L,d,inp,o,S,YY,mode,at,0,tt,LY,co,cs,127.,.01,ut,st,32.,dm,PER,True,Hk,8,1,kq,F)
        for fn,g,a,k in ls: fn[g](*a,**k)
        for r in range(m):
            G,ix=arms(rule,r,dm);n=G.n;x=lambda q:q[r:r+1].expand(n,*q.shape[1:]);yy=tuple(q.expand(n,*q.shape[1:]) for q in y)
            if rule=='1': A,P1,Q1,O,ex=Y.each(x(M),x(P),x(Q),*yy,L.w,G.qm,G.L,psi,torch.tensor(int(tt[r])),None,None,U)
            else: A,O,ex=Y.fold(x(T),*yy,L.w,G.qm,G.L,psi,torch.tensor(int(p9[r,0])+1),None,None,U,f)
            A=G.rsr(A,ex,U)[ix,ar];O=O[ix,ar];k_=o.view(m,H,V)[r].float();e['read']=max(e['read'],float((O-k_).norm()/k_.norm()))
            if rule=='1': B=matrix(L,d,m,tt[:,None].expand(m,H),dm)[r];Pk,Qk=queue(d,m);e['queue']=max(e['queue'],float((Pk[r]-P1[0]).abs().max()/P1.abs().max()),float((Qk[r]-Q1[0]).abs().max()/Q1.abs().max()))
            elif f: B=matrix(L,d,m,p9+1,dm)[r]
            else: B=None;T=T.clone() if r==0 else T;NT=(NT if r else [])+[A]
            if B is not None:
                if r==0: A0=A
                else: ctl.append(float(((A0-B).abs()>2e-5*B.abs().amax()).float().mean()))
                for h in range(H): j=wd.index(MIX[h]);e['level'][j]+=int(((A[h]-B[h]).abs()>2e-5*B[h].abs().amax()).sum());e['n'][j]+=K*V
                if rule=='9': NT=(NT if r else [])+[B]
        if rule=='9': T=torch.stack(NT);p9=p9+f
        tt+=1
    sh=[a/b for a,b in zip(e['level'],e['n'])];ok=e['read']<4e-3 and max(sh)<2e-3 and e['queue']<1e-2 and (not ctl or min(ctl)>.02)
    print(('ok   ' if ok else 'FAIL ')+f"rule {rule}, dither {dm}, kernel modes {mode.tolist()}, {steps} writes: read differs by at most {e['read']:.1e} (BF16), share of matrix values that differ at 2 3 4 6 8 bit {[f'{q:.1e}' for q in sh]}, queue {e['queue']:.1e}; control, torch without RSR against the kernel with it: {max(ctl) if ctl else float('nan'):.1e} ({time.time()-t0:.0f} s)",flush=True);fails.append(not ok);return e
if __name__=='__main__':
    p=sys.argv[1] if len(sys.argv)>1 else 'all'
    if p in('1','all'): run('1',1,3);run('1',0,2)
    if p in('9','all'): run('9',1,19)
    if p in('90','all'): run('9',0,10)
    if p in('1','90','9'): print('TEST373 part',p,'FAIL' if any(fails) else 'PASS');sys.exit(any(fails))
    import hy363;torch.manual_seed(1);X=torch.randn(1,H,K,V)*torch.randn(1,H,K,1).exp();w=torch.ones(H,K);bad=[]
    for b in Y.W: u=torch.rand(1,H,K,V);g=Y.Grp('1',[f's{b}/1'],'cpu');a=Y.enc(X,w,g.qm,g.L,None,u if b>2 else None,u if b==2 else None,None)[0];bad.append(float(((a-hy363.scode(X,b,u)).abs()>1e-5*a.abs().amax((-1,-2),keepdim=True)).float().mean()))
    print(('ok   ' if max(bad)<2e-3 else 'FAIL ')+'s against hy363.scode, equal draws, share that differs',bad);fails.append(max(bad)>=2e-3);print('TEST373','FAIL' if any(fails) else 'PASS')
