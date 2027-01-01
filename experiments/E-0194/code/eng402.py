"""eng402.py SPEC (container aqrl_e187, k402.sh) = eng323.py (Falcon-H1) with the recurrent state and / or the KV cache kept EXACT. SPEC as in eng323.py plus "xstate": 0 | 1, "xkv": 0 | 1 (absent = 0); both 0 = eng323.Engine itself, nothing of this file runs
xstate 1  one FP32 matrix [256, 128] a head, as the reference's cache holds it (the prompt pass returns it in FP32, the step writes back state * dA + dBx in FP32, weights in BF16 or not). No codec, no FP8 queue, no fold: S <- S decay + B u after every token
          read: torch.bmm in FP32 in place of the Triton kernel; the 256 products of a value are summed in another order: at most 256 x 2^-24 = 1.5e-5 of sum |a S|, typically 1e-6; the output is rounded to BF16 (2^-9 = 2e-3) right after. Update: one compiled elementwise function; a fused multiply-add may change the last bit of the FP32 number
          lay_b is eng323's with post_x for post: the same sum without the queue's term (0 there) and without the FP8 encoding of the write
xkv 1     K after key multiplier and RoPE and V of every token in the model's type (BF16), read by two Triton kernels that are eng323's _score / _mix with a load in place of unpack + min / step: same pieces, same FP32 dot, so nothing differs but the values. Signs and Hadamard are SKIPPED: all signs 1 and the identity for H go through the same glue (x 1, + 0 in FP32: exact). The exact windows stay where they are
An exact arm takes only plans that leave its store alone (state 8, KV 4, no events on it). "bytes" counts what the exact store holds; "cap" is taken out of the rows, since it was made for coded stores (null in the output)
The coded store an exact one replaces lives on the meta device: no memory, and any use of it is an error. Test: test402.py. LAST LINE '[eng323] DONE'"""
import json,os,sys,types,torch
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import eng322c as E,eng322d as D,eng323 as N3
from eng322c import A_,SEG,room
if D.triton is not None:
    import triton,triton.language as tl
    @triton.jit
    def _score_x(Q,K,NBR,S,base,scaling,NB:tl.constexpr,HK:tl.constexpr,Q_:tl.constexpr,Q2:tl.constexpr,D_:tl.constexpr,SEG_:tl.constexpr):
        """eng323._score on exact K [places, 128, D]"""
        i=tl.program_id(0);u=i//NB;b=i%NB;e=tl.arange(0,Q2);j=tl.arange(0,SEG_);m=(e<Q_)[:,None];out=S+i.to(tl.int64)*(Q_*SEG_)+e[:,None]*SEG_+j[None,:]
        acc=tl.zeros([Q2,SEG_],tl.float32)
        if b<tl.load(NBR+u//HK):
            o=(base+i.to(tl.int64))*(SEG_*D_)
            for db in range(D_//32):
                d=db*32+tl.arange(0,32);k=tl.load(K+o+j[:,None]*D_+d[None,:]).to(tl.float32);q=tl.load(Q+(u*Q_+e)[:,None]*D_+d[None,:],mask=m,other=0.)
                acc+=tl.dot(q,tl.trans(k),input_precision='ieee')
            tl.store(out,acc*scaling,mask=m)
        else:
            tl.store(out,acc+float('-inf'),mask=m)
    @triton.jit
    def _mix_x(A,VX,NBR,O,base,NB:tl.constexpr,HK:tl.constexpr,Q_:tl.constexpr,Q2:tl.constexpr,D_:tl.constexpr,SEG_:tl.constexpr):
        """eng323._mix on exact V"""
        i=tl.program_id(0);u=i//NB;b=i%NB;e=tl.arange(0,Q2);j=tl.arange(0,SEG_);m=(e<Q_)[:,None];has=b<tl.load(NBR+u//HK);o=(base+i.to(tl.int64))*(SEG_*D_);a=tl.zeros([Q2,SEG_],tl.float32)
        if has: a=tl.load(A+i.to(tl.int64)*(Q_*SEG_)+e[:,None]*SEG_+j[None,:],mask=m,other=0.)
        for db in range(D_//32):
            d=db*32+tl.arange(0,32);acc=tl.zeros([Q2,32],tl.float32)
            if has: acc=tl.dot(a,tl.load(VX+o+j[:,None]*D_+d[None,:]).to(tl.float32),input_precision='ieee')
            tl.store(O+i.to(tl.int64)*(Q_*D_)+e[:,None]*D_+d[None,:],acc,mask=m)
def ref_x(role,x,K,nbr,out,base,scaling,NB,Hk):
    """both kernels in plain torch"""
    out.fill_(0. if role else -torch.inf);u,b=(torch.arange(NB,device=x.device)<nbr.repeat_interleave(Hk)[:,None]).nonzero(as_tuple=True)
    for i in range(0,len(u),1024): p,q=u[i:i+1024],b[i:i+1024];k=K[base+p*NB+q].float();out[p,q]=x[p,q]@k if role else x[p]@k.transpose(-1,-2)*scaling
def post_x(y,u,la,t,ld,B,C,x,D_,qu,qus,qb,qbs,mask,lut,typ):
    """eng322d.post with an empty queue and no write in hand"""
    R,H,V=x.shape;y=y.view(R,H,V)+(C*B).sum(-1).repeat_interleave(H//B.shape[1],1)[...,None]*u;return D.rnd(y+x*D_.float()[:,None],typ).reshape(R,H*V),None,None,None,None,None
def bind(f,**names):
    """f with other objects behind some of its global names; functions made inside f see them too"""
    return types.FunctionType(f.__code__,{**f.__globals__,**names},f.__name__,f.__defaults__,f.__closure__)
class Engine(N3.Engine):
    def __init__(s,model,cfgdir,R,tokens,comp,sizes=(1024,256,1024),kern=None,xs=0,xk=0):
        assert comp in(True,False) and (xs or xk);s.xs,s.xk=xs,xk;at=lambda x,dev:'meta' if x else dev;names={}
        def slots(n,N,V,gm,kd,k,dev): S,R_,_,sb,sr,_=N3.slots(n,N,V,gm,kd,1,at(xs,dev));_,_,K,_,_,kb=N3.slots(1,N,V,gm,kd,k,at(xk,dev));return S,R_,K,sb,sr,kb
        if xs: names['post']=post_x
        if xk: names['had']=torch.eye
        bind(N3.Engine.__init__,slots=slots,**names)(s,model,cfgdir,R,tokens,comp,sizes,kern);by=lambda *t:sum(x.numel()*x.element_size() for x in t)/R
        if xs:
            s.X=torch.zeros(s.L,R*s.H,s.N,s.V,device=s.dev);s.rowb+=by(s.X)-by(s.S_,s.R_,s.sc);s.sc=s.sc.to('meta');s.enc_=s.fold_=None
            def upd(X,la,B,u): X.copy_(X*la.exp().view(-1,1,1)+B.repeat_interleave(s.H//s.Gr,1).reshape(-1,s.N,1)*u.reshape(-1,1,s.V))
            s.upd=torch.compile(types.FunctionType(upd.__code__.replace(co_name='upd_x'),upd.__globals__,'upd_x',None,upd.__closure__)) if comp else upd
        if xk:
            s.rowb-=by(*s.K_,*s.ks);s.ks=[x.to('meta') for x in s.ks];s.kx=[torch.zeros(s.A*R*s.Hk*s.NB,SEG,s.D,dtype=s.dt,device=s.dev) for _ in 'KV'];s.rowb+=by(*s.kx);s.un=torch.arange(s.A*R*s.Hk,device=s.dev)
    def admit(s,r,prompt,group,plan):
        ev=plan.get('ev',[]);assert not s.xs or all(e[2]==8 for e in plan['state']) and all(e[1]!='s' for e in ev),'exact state: no state cuts';assert not s.xk or all(e[3]==4 for e in plan['kv']) and all(e[1]!='k' for e in ev),'exact KV: no KV cuts'
        if not s.xk: return super().admit(r,prompt,group,plan)
        lg=bind(N3.Engine.admit,sign=lambda g,a,k,Dk:torch.ones(Dk))(s,r,prompt,group,plan);P=len(prompt);j=torch.arange(P//SEG*SEG,P,device=s.dev);q=s.un.view(s.A,s.R,s.Hk)[:,r].reshape(-1,1)
        for k in(0,1): s.kx[k][q*s.NB+P//SEG,j%SEG]=s.ring[k][q,j%SEG]          # the open block
        return lg
    def ledger(s,r):
        st=s.L*s.H*s.N*s.V*4 if s.xs else sum(int((s.sw[:,r]==w).sum())*s.bs[w] for w in E.SW);n=int(s.n[r])
        return st+(n*2*s.A*s.Hk*s.D*s.ring[0].element_size() if s.xk else s.win+n//SEG*sum(int((s.kw[:,q,r]==w).sum())*s.bk[w][q] for w in E.KW for q in(0,1)))
    # ---- state
    def put(s,w,i,X):
        if s.xs: s.X.flatten(0,1)[i]=X
        else: super().put(w,i,X)
    def read(s,l,a): return torch.bmm(a[:,None],s.X[l])[:,0] if s.xs else super().read(l,a)
    def put_write(s,l,w):
        if not s.xs: super().put_write(l,w)
    def wrote(s,l,z):
        if s.xs: s.upd(s.X[l],z[1],z[4],z[0])
    def queue(s): return False if s.xs else super().queue()                       # pend stays 0: the queue's mask is empty
    # ---- KV
    def putkv(s,k,p,t):
        if s.xk: s.kx[k][p]=t.to(s.dt)
        else: super().putkv(k,p,t)
    def kv(s,role,a,x):
        if not s.xk: return super().kv(role,a,x)
        R,Hk,NB,Q=s.R,s.Hk,s.NB,s.rep;out=(s.Sbuf,s.Obuf)[role];base=a*R*Hk*NB;sc=s.T[a].scaling
        if not s.kern: ref_x(role,x,s.kx[role],s.nbr,out,base,sc,NB,Hk);return out
        x=x.contiguous();k=dict(NB=NB,HK=Hk,Q_=Q,Q2=1<<(Q-1).bit_length(),D_=s.D,SEG_=SEG)
        if role==0: _score_x[(R*Hk*NB,)](x,s.kx[0],s.nbr,out,base,sc,**k)
        else: _mix_x[(R*Hk*NB,)](x,s.kx[1],s.nbr,out,base,**k)
        return out
    def cache(s):
        if not s.xk: return super().cache()
        n=s.nt[s.un//s.Hk%s.R];p=s.un*s.NB+n//SEG;j=n%SEG;v=s.nv.flatten(0,2);s.kx[0][p,j]=s.ring[0][s.un,j];s.kx[1][p,j]=v;s.ring[1][s.un,j]=v
        f=s.on&((s.n+1)%SEG==0);s.n[s.on]+=1;return bool(f.any())
def make(model,path,R,T,comp,xs=0,xk=0,**k):
    assert {xs,xk}<={0,1},(xs,xk);return Engine(model,path,R,T,comp,xs=xs,xk=xk,**k) if xs or xk else N3.Engine(model,path,R,T,comp,**k)
def run(J,out,model,text):
    """eng323's main after the load"""
    xs,xk=J.get('xstate',0),J.get('xkv',0);R,T=min(J['slots'],len(J['rows'])),room(J['rows']);e=make(model,J['model'],R,T,True,xs,xk)
    print(f"[eng323] {R} rows of at most {T} cached tokens, {e.rowb/1e6:.0f} MB a row | eng402: state {'exact FP32' if xs else 'coded'}, KV {'exact '+str(e.dt)[6:] if xk else 'coded'}",flush=True)
    if xs or xk: J=dict(J,rows=[{k:v for k,v in x.items() if k!='cap'} for x in J['rows']])
    D.serve(e,J,out,text);return e
if __name__=='__main__':
    n=sys.argv[1];J=json.load(open(A_+f'E-0191/specs/{n}.json'));from transformers import AutoTokenizer
    tk=AutoTokenizer.from_pretrained(J['model']);run(J,A_+f'E-0194/b/{n}.jsonl',N3.load(J['model']),lambda g:tk.decode(g,skip_special_tokens=True));print('[eng323] DONE',flush=True)
