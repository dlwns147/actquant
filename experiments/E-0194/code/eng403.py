"""eng403.py SPEC | test (container aqrl_e187, k403.sh) = eng323.py with STOCHASTIC rounding of the state codes (spec key "sr": 1; absent or 0 = eng323.Engine itself). Published rounding (2611.01864, 2612.29580), no claim
Only the last rounding of eng322c.encode changes, as hy363.scode: floor(y + U) for round(y), at 2 bit on its 4 levels; grid, scales, refit, bytes, write queue, KV are untouched. At every encode: the prompt's end, each fold, each change of width
U is a hash of (text, layer, head, tokens cached, row, column): nothing is stored, no draw depends on the batch, the same text gets the same U in every arm, and the padded repeats of eng322c.pieces write the same codes. LAST LINE '[eng323] DONE'"""
import json,os,sys,zlib,torch
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import eng322c as E,eng322d as D,eng323 as N3
from eng322c import A_,SW,U8,dv,hf,pack,room
def mix(h): h=(h^((h>>16)&0xffff))*-2048144789;h=(h^((h>>13)&0x7ffff))*-1028477387;return h^((h>>16)&0xffff)      # murmur3's finaliser; int32 wraps
def unif(k,N,V):
    """k [m] int32 -> [m, N, V] in [0, 1)"""
    i=torch.arange(N*V,device=k.device,dtype=torch.int32).view(1,N,V);return ((mix(mix(k[:,None,None]+i*-1640531535)^i)>>8)&0xffffff).float()*2.**-24
def encode(x,k,w):
    """eng322c.encode line for line but for q"""
    two=w==2;N,V=x.shape[-2:];gr=round(V/32) if two else 1;qm=3. if two else float(2**(w-1)-1);r0=hf(x.unflatten(-1,(gr,-1)).abs().mean(-1).clamp_min(1e-20).sqrt());r=r0.repeat_interleave(V//gr,-1) if two else r0;y0=dv(x,r)
    en=(lambda y:torch.where(y>=0,1.,-1.)*torch.where(y.abs()>=2,3.,1.)) if two else (lambda y:torch.round(y).clamp(-qm,qm))
    c=hf(y0.abs().amax(-2,keepdim=True)/qm);v=r*en(dv(y0,c));den=(v*v).sum(-2,keepdim=True);c=hf(torch.where(den>0,(v*x).sum(-2,keepdim=True)/den.clamp_min(1e-30),c));y=dv(y0,c);U=unif(k,N,V)
    return pack((((y+3)/2+U).floor().clamp(0,3) if two else (y+U).floor().clamp(-qm,qm)+qm).to(U8),w),r0.half(),c[:,0].half()
class Engine(N3.Engine):
    def __init__(s,model,path,R,T,comp,**k):
        super().__init__(model,path,R,T,comp,**k);s.enc_={w:torch.compile(E.own(encode,w)) if comp else E.own(encode,w) for w in SW};s.sd=torch.zeros(R,dtype=torch.int32,device=s.dev);s.ncode=0;s.at=None
    def admit(s,r,prompt,*a): s.sd[r]=int(zlib.crc32(json.dumps([int(t) for t in prompt]).encode()))-2**31;s.at=torch.full((s.R,),len(prompt),dtype=torch.int32,device=s.dev);return super().admit(r,prompt,*a)
    def step(s,tok): s.at=None;return super().step(tok)
    def put(s,w,i,X):
        r=i//s.H%s.R;u=(i//s.H//s.R*s.H+i%s.H).to(torch.int32);at=s.at[r] if s.at is not None else s.nt[r].to(torch.int32)+1
        b,rs,cs=s.enc_[w](X,mix(mix(s.sd[r]+u*-1640531535)^at));s.sb[w][i]=b;s.sr[w][i]=rs;s.sc[i]=cs;s.ncode+=1
def test():
    """codes against hy363.scode with the same U, scales against eng322c.encode, mean error, hash"""
    import hy363;torch.manual_seed(0);m=8;x=torch.randn(m,256,128)*torch.randn(m,256,1).exp()*torch.randn(m,1,128).exp();k=torch.arange(m,dtype=torch.int32)*977+5;U=unif(k,256,128);f=U.flatten();cc=lambda a,b:float(torch.corrcoef(torch.stack([a.flatten(),b.flatten()]))[0,1])
    print('U mean %.4f, var x 12 %.4f, correlation of neighbours %.4f %.4f, of the next key %.4f'%(f.mean(),12*f.var(),cc(U[:,1:],U[:,:-1]),cc(U[:,:,1:],U[:,:,:-1]),cc(U[1:],U[:-1])));assert abs(f.mean()-.5)<.005 and abs(12*f.var()-1)<.01
    n=lambda t:float(t.norm())
    for w in SW:
        b,r,c=encode(x,k,w);b0,r0,c0=E.encode(x,w);assert torch.equal(r,r0) and torch.equal(c,c0),w;y=E.decode(b,r,c,w);z=hy363.scode(x,w,U);d=float((y-z).abs().max()/z.abs().max());e0=E.decode(b0,r0,c0,w)-x
        M=sum(E.decode(*encode(x,k+1000*j,w),w) for j in range(64))/64-x;print(w,'bit: against hy363.scode %.1e | error nearest %.4f, stochastic %.4f, mean of 64 draws %.4f'%(d,n(e0)/n(x),n(y-x)/n(x),n(M)/n(x)));assert d<1e-6 and 1.1<n(y-x)/n(e0)<2 and (w==2 or n(M)<.3*n(y-x)),w
    print('PASS')
if __name__=='__main__':
    n=sys.argv[1]
    if n=='test': test();sys.exit()
    J=json.load(open(A_+f'E-0191/specs/{n}.json'));from transformers import AutoTokenizer
    tk=AutoTokenizer.from_pretrained(J['model']);model=N3.load(J['model']);R,T=min(J['slots'],len(J['rows'])),room(J['rows']);e=(Engine if J.get('sr') else N3.Engine)(model,J['model'],R,T,True);print(f"[eng323] {R} rows of at most {T} cached tokens, {e.rowb/1e6:.0f} MB a row | eng403: state rounding {'stochastic' if J.get('sr') else 'nearest'}",flush=True)
    D.serve(e,J,A_+f'E-0194/b/{n}.jsonl',lambda g:tk.decode(g,skip_special_tokens=True));assert not J.get('sr') or e.ncode>0;print('[eng403] stochastic encodes',getattr(e,'ncode',0));print('[eng323] DONE',flush=True)
