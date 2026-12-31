# hy364.py = hy363.py + fold statistics (step 364, p177): do the errors of successive folds repeat, and do they undo the update?
# hy363.py = hy362.py with the k = 1 slot (rotated basis) replaced by stochastic rounding in the plain basis (step 363); arms ask for it by basis: 1 or basis: [[layer, head, [widths]]]
"""hy362.py = hy348.py + arm key cod (replay; needs state < 16 for the format of the waiting writes; KV exact): the matrix code of the arm, at every fold and at the prompt's end
  base = codec() at 8 bit | b10, b12, b16 = the same code with more levels | fresh = code of the EXACT state of row 0 (nothing builds up) | ysc = own state on the grid (row and column scale) of the exact state | noref = column scale left at the column's largest value (nothing clips) | row = one scale a row, its largest value (nothing clips)
  fs = base with row and column scales kept in FP32; b10, b12, b16 too (r4476: at 16 bit the FP16 column scale, value / 32,767, underflows: state error .0089 against .0017 at 12 bit, so it was no floor)
  twin = own state + base's error with a random sign an entry (same size, no bias) | sr = base's grid, stochastic rounding floor(y + U)
  g.err [sample, layer, arm, head] = |S - exact|^2, exact |S|^2 kept in arm 0, after every 32nd fold; wq also bf16
hy348.py = hy347.py + arm keys nx (the write that is folded at once, the 9th, is taken exact, as the Qwen engine does: kern300.py) and rs (every rs-th fold the head is set back to the exact state of row 0: DIAGNOSIS of build-up, no method).
hy347.py = hy345.py with wq also as a pair [format of u = dt x (one vector a head), format of B (one vector a group of heads)].
hy345.py = hy322n.py + arm key wq (replay only): how the eight waiting writes are stored: exact | fp8 (default of a coded head) | int8 (same bytes, even steps). wq with state 16 = only the writes coded, the matrix exact.
hy322n.py = hy322m.py, basis may also be [[layer, head, [widths]], ..]: rotated at those widths only (the matrix is coded again at every fold, so the basis may change with the width; 1 bit a head)
> hy322m.py = hy322l.py + replay arm key basis: 1 (every state head coded in the rotated basis) | [[layer, head], ..] (those heads); 0 or absent = as it is
> hy322l.py = hy322k.py + the STORED-PATH price (i20): for every head, width and basis the codec's own recursion is run on the exact inputs (prompt state coded, FP8 writes, matrix rounded once in 9), d_t = stored - exact, and
             sp [state layer, head, basis (0 as it is, 1 read axis rotated by random signs x Hadamard), width, fold] = sum over the 9 reads of <dJ/dread_t, C_t d_t>; damage = 1/2 (sum over folds)^2: first order in the error the store really holds, no independence of folds, nothing fitted
> hy322k.py = hy322j.py + arm key fix 1 (p164): with open 1 the error is made on the exact state, the FP8 writes of that head stay exact and the prompt state is not encoded: exactly the error the price counts, x al.
> hy322j.py = hy322i.py whose load line had taken the attention index into g.amp (r4198 to r4201 died of it); hy322i.py = hy322g.py (its name g.al hid the attention index), SPEC.dtype "fp32": the same weights computed in FP32, since in BF16 ANY change of a hidden value ends in a KL floor (about .0005 a token on puzzles, .00004 on counters) that hides cheap heads.
hy322g.py = hy322c.py + WHY the price is off (p163), an arm may carry al and open (replay only, state heads):
             al a: a fold stores S + a (codec(S) - S), a = 0 leaves the FP8 queue's error alone, a = 1 the codec; first order holds where KL / a^2 is flat
             open 1: a fold stores S + (codec(R) - R) with R the state of row 0 (exact row): the error is made on the exact state, as the price assumes; closed / open = what re-encoding an already wrong state adds
hy322c.py = hy322b.py with the price pass in pieces of the text (scan 2 chunks, attention 256 queries), since a 3,072-token text after a 6,600-token prompt did not fit (r4119)
hy322b.py = hy322.py + the published GGA cost beside ours: gg [state layer, head, width] = sum over folds of sum (dJ/dS)^2 (codec(S) - S)^2 by coordinate (2610.39931 Eq. 8), for the rivals' fixed states
hy322.py (container aqrl_e187): step 322 b, c: one engine for hybrids whose recurrent layer is Mamba-2 (nemotron_h, falcon_h1, granitemoehybrid), transformers code, one text at a time.
UNITS  state head (layer, head); KV unit (attention layer, K | V, KV head). WIDTHS state 8 6 4 3 2, KV 4 3 2
STATE  codec, FP8 queue and fold once in 9 writes = hyb322c.py (codec, fp8 imported), a width a head and arm, changed at the next fold (the matrix is coded once anyway)
KV     KIVI min / max groups along 128 tokens (K) or along the head dim (V), rotated by D H (random signs, Hadamard), n % 128 newest K and 128 newest V exact, codes 4 > 3 > 2 from what is stored (two neighbouring levels to their middle) = ref179.py
price NAME   for every text: fixed text, prompt read exact, then J = sum of log p of labels drawn from the model itself, one backward pass -> inner products (loss of J, first order)
             st [state layer, head, width, fold] = <dJ/dS after the write by later reads, codec(S) - S>   (exact S at each fold)
             kv [att layer, role, head, width, query segment of 128, block of 128] = <dJ/dK of the block by the queries of the segment, code - exact>
             half of the squared sum over what one action touches = its forecast of KL summed over the later tokens
replay NAME  every arm of SPEC.arms (events by generated token) reads the same tokens; row 0 exact; KL a token
test         CPU: KV codes against ref179.py's on D = 128, widths a head against codec(), adjoint and inner products against autograd on a small random layer"""
import json,math,os,sys,time,zlib,importlib,numpy as np,torch
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)));from hyb322c import codec,fp8,widen,dv,hf;import hyb322e
A_='/SSD/actquant_rloop/';SW=(8,6,4,3,2);KW=(4,3,2);P9=9;SEG=128
# ---------------------------------------------------------------- KV code
def had(D):
    H=torch.ones(1,1)
    while H.shape[0]<D: H=torch.cat([torch.cat([H,H],1),torch.cat([H,-H],1)],0)
    assert H.shape[0]==D;return H/math.sqrt(D)
def sign(g,z,role,D): return torch.randint(0,2,(D,),generator=torch.Generator().manual_seed(zlib.crc32(repr(('KVSIGN',str(g),int(z),role)).encode())))*2.-1
def mm(t,w):
    """groups = last axis; w int or a tensor that broadcasts against [.., 1]"""
    L=2.**w-1;lo,hi=t.amin(-1,keepdim=True),t.amax(-1,keepdim=True);d=((hi-lo)/L).clamp_min(1e-10);return (torch.minimum(((t-lo)/d).round(),torch.as_tensor(L,device=t.device,dtype=t.dtype)).clamp_min(0)*d+lo).bfloat16().float()
def shift(t,w):
    n=2.**(w+1)-1;lo,hi=t.amin(-1,keepdim=True),t.amax(-1,keepdim=True);d=((hi-lo)/n).clamp_min(1e-10);c=torch.minimum(((t-lo)/d).round(),torch.as_tensor(n,device=t.device,dtype=t.dtype)).clamp_min(0);return mm(((torch.div(c,2,rounding_mode='floor')*2+.5)*d+lo).bfloat16().float(),w)
def grp(x,role): return x.unflatten(-2,(-1,SEG)).transpose(-1,-2) if role=='K' else x     # [.., n, D] -> groups last
def ung(t,role): return t.transpose(-1,-2).flatten(-3,-2) if role=='K' else t
def kcode(x,role,w): return ung(mm(grp(x,role),w),role)
def klower(x,role,w): return ung(shift(grp(x,role),w),role)
class Rot:
    def __init__(s,g,z,D,dev): s.M=[(sign(g,z,r,D)[:,None]*had(D)).to(dev) for r in 'KV']          # x -> x D H
    def f(s,x,r): return x@s.M[r]
    def b(s,x,r): return x@s.M[r].T
# ---------------------------------------------------------------- state, a width a head
def codech(S,bits,rb=None):
    """S [arms, H, N, V], bits [arms, H] (16 = exact), rb [arms, H] bool: rotated basis"""
    if rb is not None and rb.any():
        O=codech(S,torch.where(rb,torch.full_like(bits,16),bits))
        for b in SW:
            i=(bits==b)&rb
            if i.any(): O[i]=codeb(S[i],b,1)
        return O
    O=S.clone()
    for b in SW:
        i=bits==b
        if i.any(): O[i]=codec(S[i],b)
    return O
def rbw(R,bits): return R.gather(2,bits[...,None].long())[...,0]
def fold(S,bits,rb=None):
    if g.amp is None: return codech(S,bits,rb)
    assert rb is None
    a=g.amp[:,None,None,None];o=g.op[:,None,None,None];Z=torch.where(o,S[:1].expand_as(S),S);E=codech(Z,bits)-Z          # row 0 = exact row, bits 16: codech leaves it as it is
    return S+torch.where((bits<16)[...,None,None],a*E,torch.zeros_like(E))
def cq(x,qm,src=None,refit=True,rnd=False,row=False,gen=None,fs=False):
    """codec() at > 2 bit with qm levels a side; src: scales read from another matrix"""
    z=x if src is None else src;hf=(lambda y:y) if fs else globals()['hf']
    if row: c=dv(z.abs().amax(-1,keepdim=True),torch.tensor(float(qm),device=x.device));return c*torch.round(dv(x,c)).clamp(-qm,qm)
    q=lambda y:torch.round(y).clamp(-qm,qm);a=hf(z.abs().mean(-1,keepdim=True).clamp_min(1e-20).sqrt());z0=dv(z,a);c=hf(z0.abs().amax(-2,keepdim=True)/qm)
    if refit: v=a*q(dv(z0,c));den=(v*v).sum(-2,keepdim=True);c=hf(torch.where(den>0,(v*z).sum(-2,keepdim=True)/den.clamp_min(1e-30),c))
    y=dv(dv(x,a),c);return a*c*((y+torch.rand(y.shape,generator=gen,device=y.device)).floor().clamp(-qm,qm) if rnd else q(y))
def cod(n,x,e,gen):
    if n=='base': return cq(x,127)
    if n[0]=='b': return cq(x,2**(int(n[1:])-1)-1,fs=True)
    if n=='fs': return cq(x,127,fs=True)
    if n=='fresh': return cq(e,127)
    if n=='ysc': return cq(x,127,src=e)
    if n=='noref': return cq(x,127,refit=False)
    if n=='row': return cq(x,127,row=True)
    if n=='sr': return cq(x,127,rnd=True,gen=gen)
    if n=='twin': return x+(cq(x,127)-x)*(torch.randint(0,2,x.shape,generator=gen,device=x.device)*2.-1)
    raise KeyError(n)
def codes(P,F):
    """P = state before the fold [arms, ..], F = after hy348's own fold: arms with cod take their code instead"""
    for a,n in enumerate(g.cod):
        if n: F[a]=cod(n,P[a],P[0],g.gen)
    return F
class G: pass
g=G();g.mode=None;g.amp=None;g.fx=None;g.rb=None;g.cod=None;g.gen=None
def int8(x):
    """same bytes as fp8(): one 8-bit code a value, one scale a vector; nearest, even steps"""
    s=x.abs().amax(-1,keepdim=True).float()/127;return torch.round(dv(x.float(),s)).clamp(-127,127)*s
FS={}
def fst(l,P,F):
    """fold statistics, sums over folds [arms, heads, 7]: |e|^2, |u|^2, <e, u>, <e, e of 1 fold before>, <.. 8 before>, sum e sign(P), sum |e|; e = coded - to be coded, u = what 9 tokens changed (P - last code)"""
    z=FS.setdefault(l,dict(F=None,h=[],s=torch.zeros(*P.shape[:2],7,dtype=torch.float64)));e=F-P;d=lambda a,b:(a*b).sum((-1,-2)).double().cpu();h=z['h']
    if z['F'] is not None:
        u=P-z['F'];z['s']+=torch.stack([d(e,e),d(u,u),d(e,u)]+[d(e,h[-k].cuda().float()) if len(h)>=k else torch.zeros(e.shape[:2],dtype=torch.float64) for k in(1,8)]+[(e*P.sign()).sum((-1,-2)).double().cpu(),e.abs().sum((-1,-2)).double().cpu()],-1)
    z['F']=F.clone();h.append(e.bfloat16() if len(FS)<99 else e);del h[:-8]
def step_scan(m,x,B,C,dt):
    b=x.shape[0];H,V,N,Gr=m.num_heads,m.head_dim,m.ssm_state_size,m.n_groups;j=m.layer_idx;ex=lambda z:z.view(b,Gr,N).float().repeat_interleave(H//Gr,1);x=x.view(b,H,V).float();d=torch.nn.functional.softplus(dt[:,0].float()+m.dt_bias.float());la=-d*torch.exp(m.A_log.float());u,Bf=d[...,None]*x,ex(B);bits=g.bits[g.sl[j]];q=(bits<16)[...,None,None]
    if g.fx is not None: q=q&~g.fx[:,None,None,None]
    D=g.S[j]*la.exp()[...,None,None];R=D+Bf[...,:,None]*u[...,None,:];W=[torch.where(g.wq[k][:,None,None]<0,torch.where(bits<16,1,0)[...,None],g.wq[k][:,None,None]) for k in(0,1)];W=[torch.where(g.nx[:,None,None],torch.zeros_like(z),z) for z in W] if g.fold and getattr(g,'nx',None) is not None else W;cw=lambda y,w:torch.where(w==1,fp8(y),torch.where(w==2,int8(y),torch.where(w==3,y.bfloat16().float(),y)));g.S[j]=torch.where(q|((W[0]>0)|(W[1]>0))[...,None],D+cw(Bf,W[1])[...,:,None]*cw(u,W[0])[...,None,:],R)
    if g.fold:
        P_=g.S[j];g.S[j]=fold(P_,bits,None if g.rb is None else rbw(g.rb[g.sl[j]],bits))
        fst(g.sl[j],P_,g.S[j])
        if g.cod: g.S[j]=codes(P_,g.S[j])
        if g.cod and (g.t+1)//P9%32==0: z=g.S[j];w=((z-z[:1])**2).sum((-1,-2));w[0]=(z[0]**2).sum((-1,-2));g.err.setdefault((g.t+1)//P9//32-1,{})[g.sl[j]]=w.cpu()
    if g.fold and getattr(g,'rs',None) is not None:
        for a,p in enumerate(g.rs):
            if p and (g.t+1)//P9%p==0: g.S[j][a]=g.S[j][0]
    return ((ex(C)[...,:,None]*R).sum(-2)+x*m.D.float()[:,None]).to(dt.dtype).view(b,1,-1)
def split(m,x,B,C,dt):
    T=x.shape[1];H,V,N,Gr=m.num_heads,m.head_dim,m.ssm_state_size,m.n_groups;ex=lambda z:z.detach().view(T,Gr,N).float().repeat_interleave(H//Gr,1);d=torch.nn.functional.softplus(dt.detach()[0].float()+m.dt_bias.float());return -d*torch.exp(m.A_log.float()),d[...,None]*x.detach().view(T,H,V).float(),ex(B),ex(C)
def state_price(S,la,u,B,C,gy):
    """S [H, N, V] after the prompt; la [T, H], u [T, H, V], B, C [T, H, N], gy [T, H, V] = dJ / d(sum_n C S) -> [H, widths, folds]"""
    T=la.shape[0];F=[t for t in range(T) if (t+1)%P9==0];o=torch.zeros(S.shape[0],len(SW),len(F),device=S.device);g2=torch.zeros_like(o);K={};s=S.clone()
    for t in range(T):
        s=s*la[t].exp()[:,None,None]+B[t][:,:,None]*u[t][:,None,:]
        if (t+1)%P9==0: K[t]=torch.stack([codec(s,b)-s for b in SW],1).bfloat16()
    L=torch.zeros_like(S)
    for t in range(T-1,-1,-1):                 # L = dJ / dS_t by the reads after t
        if t in K: e=L[:,None]*K.pop(t).float();o[:,:,t//P9]=e.sum((-1,-2));g2[:,:,t//P9]=(e*e).sum((-1,-2))
        L=(L+C[t][:,:,None]*gy[t][:,None,:])*la[t].exp()[:,None,None]
    g.g2=g2;return o
def scode(x,b,U=None):
    """codec() on the same grid (scales, refit), last rounding stochastic: up with chance = the fraction, so its mean error is zero inside the range (2611.01864, 2612.29580). U .5 = nearest. The draws can come from (text, layer, head, fold) by counter, so nothing is stored"""
    two=b==2;N,V=x.shape[-2:];gr=V//round(V/32);qm=3. if two else float(2**(b-1)-1);y=x.unflatten(-1,(-1,gr)) if two else x[...,None,:];r=hf(y.abs().mean(-1).clamp_min(1e-20).sqrt());r=r.repeat_interleave(gr,-1) if two else r;y0=dv(x,r)
    en=(lambda y:torch.where(y>=0,1.,-1.)*torch.where(y.abs()>=2,3.,1.)) if two else (lambda y:torch.round(y).clamp(-qm,qm))
    c=hf(y0.abs().amax(-2,keepdim=True)/qm);v=r*en(dv(y0,c));den=(v*v).sum(-2,keepdim=True);c=hf(torch.where(den>0,(v*x).sum(-2,keepdim=True)/den.clamp_min(1e-30),c));y=dv(y0,c);U=torch.rand_like(y) if U is None else U
    return r*c*(((y+3)/2+U).floor().clamp(0,3)*2-3 if two else (y+U).floor().clamp(-qm,qm))
def codeb(x,b,k):
    """codec at width b; k = 1: the same with stochastic rounding (step 363; this slot was the rotated basis before)"""
    return scode(x,b) if k else hyb322e.code(x,b,'rc')
def path_price(S,la,u,B,C,gy):
    """as state_price, forward only -> [H, 2, widths, folds + 1]"""
    T=la.shape[0];H,N,V=S.shape;o=torch.zeros(H,2,len(SW),T//P9+1,device=S.device);s=S;Z=torch.stack([torch.stack([codeb(S,b,k) for b in SW],1) for k in(0,1)],1);fu,fB=fp8(u),fp8(B)
    for t in range(T):
        l=la[t].exp();s=s*l[:,None,None];Z=Z*l[:,None,None,None,None];o[...,t//P9]+=torch.einsum('hkwnv,hn,hv->hkw',Z-s[:,None,None],C[t],gy[t])      # the read of token t: its own write is exact there
        s=s+B[t][:,:,None]*u[t][:,None,:];Z=Z+(fB[t][:,:,None]*fu[t][:,None,:])[:,None,None]
        if (t+1)%P9==0: Z=torch.stack([torch.stack([codeb(Z[:,k,i],b,k) for i,b in enumerate(SW)],1) for k in(0,1)],1)
    return o
def rep(x,r): return x.repeat_interleave(r,1)
def sdpa(q,k,v,mask,sc):
    r=q.shape[1]//k.shape[1];a=(q@rep(k,r).transpose(-1,-2)*sc)
    if mask is not None: a=a.masked_fill(~mask,-torch.inf)
    return a.float().softmax(-1).to(q.dtype)@rep(v,r)
def kv_price(q,k,v,go,sc,P,rot):
    """q [1, Hq, T, D], k, v [1, Hk, P + T, D] exact, go = dJ / d out [1, Hq, T, D] -> [role, Hk, widths, T // SEG, (P + T) // SEG]. A query at place p (p tokens before it) reads K coded below p // 128 * 128, V below p - 128"""
    Hk,N,D=k.shape[1:];T=q.shape[2];nb=(N+SEG-1)//SEG;o=torch.zeros(2,Hk,len(KW),(T+SEG-1)//SEG,nb,device=q.device);E=[]
    for r,x in enumerate((k,v)):
        X=rot.f(x[0].float(),r);n=N//SEG*SEG if r==0 else N;c=None;e=[]
        for w in KW:
            c=kcode(X[:,:n],'KV'[r],w) if c is None else klower(c,'KV'[r],w);z=torch.zeros_like(X);z[:,:n]=rot.b(c,r)-x[0,:,:n].float();e.append(z)
        E.append(torch.stack(e))                                  # [widths, Hk, N, D]
    pl=torch.arange(P,P+T,device=q.device);kk,vv=k.float(),v.float();qq,gg=q.float(),go.float();j=torch.arange(N,device=q.device);ratio=q.shape[1]//Hk
    for a in range(0,T,SEG):
        b=min(T,a+SEG);M=j[None]<=pl[a:b,None];A=(qq[:,:,a:b]@rep(kk,ratio).transpose(-1,-2)*sc).masked_fill(~M,-torch.inf).softmax(-1)[0];g_=gg[0,:,a:b]                       # [Hq, t, N]
        Mv=M&(j[None]<(pl[a:b]-SEG)[:,None]);GV=((A*Mv).transpose(-1,-2)@g_).view(Hk,ratio,N,D).sum(1)
        s=g_@rep(vv,ratio)[0].transpose(-1,-2);W=A*(s-(A*s).sum(-1,keepdim=True))*sc;Mk=j[None]<(pl[a:b]//SEG*SEG)[:,None];GK=((W*Mk).transpose(-1,-2)@qq[0,:,a:b]).view(Hk,ratio,N,D).sum(1)
        for r,Y in enumerate((GK,GV)):
            z=(Y[None]*E[r]).sum(-1);z=torch.nn.functional.pad(z,(0,nb*SEG-N)).unflatten(-1,(nb,SEG)).sum(-1);o[r,:,:,a//SEG]=z.transpose(0,1)
    return o
def patch(mod):
    orig=mod.mamba2_scan_forward;chunk=mod.mamba2_chunk_scan;eager=mod.eager_attention_forward
    def scan(m,x,B,C,dt,cache,**kw):
        if g.mode is None: return orig(m,x,B,C,dt,cache,**kw)
        if g.mode=='step': return step_scan(m,x,B,C,dt)
        T=x.shape[1];j=m.layer_idx;S0=g.S[j];f=lambda x,B,C,dt,S:chunk(x.view(1,x.shape[1],m.num_heads,m.head_dim),dt,-torch.exp(m.A_log.float()),B.view(1,x.shape[1],m.n_groups,m.ssm_state_size),C.view(1,x.shape[1],m.n_groups,m.ssm_state_size),chunk_size=m.chunk_size,D=None,z=None,return_final_states=True,dt_bias=m.dt_bias,dt_softplus=True,initial_states=S,dt_limit=m.time_step_limit)
        Y=[];S=S0;q=2*m.chunk_size
        for i in range(0,T,q): y,S=torch.utils.checkpoint.checkpoint(f,x[:,i:i+q],B[:,i:i+q],C[:,i:i+q],dt[:,i:i+q],S,use_reentrant=False);Y.append(y)
        y=torch.cat(Y,1);W=split(m,x,B,C,dt)
        def hook(gy): g.st[g.sl[j]]=state_price(S0[0].float().transpose(-1,-2),*W,gy[0].float()).cpu();g.gg[g.sl[j]]=g.g2.sum(-1).cpu();g.sp[g.sl[j]]=path_price(S0[0].float().transpose(-1,-2),*W,gy[0].float()).cpu()
        y.register_hook(hook);return (y+x.view(1,T,m.num_heads,m.head_dim).float()*m.D.float()[:,None]).to(dt.dtype).view(1,T,-1)
    def att(m,q,k,v,mask,scaling=None,dropout=0.,**kw):
        if g.mode is None: return eager(m,q,k,v,mask,scaling=scaling,dropout=dropout,**kw)
        z=g.al[m.layer_idx];sc=scaling if scaling is not None else m.scaling
        if g.mode=='step': return step_att(z,q,k[:,:,-1:],v[:,:,-1:],sc),None
        n=k.shape[2];T=q.shape[2];j=torch.arange(n,device=q.device);M=j[None]<=torch.arange(n-T,n,device=q.device)[:,None];o=torch.cat([torch.utils.checkpoint.checkpoint(sdpa,q[:,:,i:i+256],k,v,M[i:i+256],sc,use_reentrant=False) for i in range(0,T,256)],2);a=[t.detach() for t in(q,k,v)]
        def hook(go): g.kv[z]=kv_price(*a,go,sc,n-T,Rot(g.group,z,q.shape[-1],q.device)).cpu()
        o.register_hook(hook);return o.transpose(1,2),None
    mod.mamba2_scan_forward=scan;mod.eager_attention_forward=att
def step_att(z,q,k,v,sc):
    """n = tokens before this one. g.X[z][r] [arms, Hk, Nmax, D] = what a query reads, plain basis; g.R[z][r] = the same rotated, kept for lowering"""
    n=g.n;b=q.shape[0]
    for r,x in enumerate((k,v)): g.X[z][r][:,:,n]=x[:,:,0]
    return sdpa(q.float(),g.X[z][0][:,:,:n+1].float(),g.X[z][1][:,:,:n+1].float(),None,sc).to(q.dtype).transpose(1,2)
    m=n+1;W=g.kbits[z]          # [role, arms, Hk]; after this token m are cached
    if m%SEG==0: put(z,0,m-SEG,m,W[0])
    if m>SEG: put(z,1,m-SEG-1,m-SEG,W[1])
    return o.transpose(1,2)
def put(z,r,a,b,w):
    i=torch.arange(a,b,device=w.device)%(2*SEG);x=g.E[z][r][:,:,i];q=(w<16)[...,None,None];wt=w.clamp_max(8).float()[...,None,None];y=kcode_t(x,r,wt);y=torch.where(q,y,x);g.R[z][r][:,:,a:b]=y;t=g.rot[z].b(y,r);g.X[z][r][:,:,a:b]=torch.where(q,t,g.X[z][r][:,:,a:b])
def kcode_t(x,r,w): return ung(mm(grp(x,'K'),w[...,None]),'K') if r==0 else mm(x,w)
def setkv(z,r,arm,h,w):
    """unit of one arm to width w, from what is stored (exact: coded fresh at 4, then down)"""
    c=int(g.kbits[z][r,arm,h]);n=g.n;e=n//SEG*SEG if r==0 else max(0,n-SEG)
    if e:
        y=g.R[z][r][arm,h,:e]
        for u in range((5 if c>=16 else c)-1,w-1,-1): y=kcode(y,'KV'[r],u) if c>=16 and u==4 else klower(y,'KV'[r],u)
        g.R[z][r][arm,h,:e]=y;g.X[z][r][arm,h,:e]=g.rot[z].b(y,r)
    g.kbits[z][r,arm,h]=w
def load(path,dt=torch.bfloat16):
    from transformers import AutoModelForCausalLM,AutoConfig
    mt=AutoConfig.from_pretrained(path).model_type;model=AutoModelForCausalLM.from_pretrained(path,dtype=dt,device_map='cuda',use_kernels=False,attn_implementation='eager').eval().requires_grad_(False);mod=importlib.import_module(f'transformers.models.{mt}.modeling_{mt}');patch(mod);M=[m for m in model.modules() if hasattr(m,'A_log') and hasattr(m,'dt_bias')];A=[m for m in model.modules() if hasattr(m,'k_proj') and hasattr(m,'layer_idx')];g.sl={m.layer_idx:i for i,m in enumerate(M)};g.al={m.layer_idx:i for i,m in enumerate(A)};g.M,g.A=M,A
    print(mt,len(M),'recurrent layers x',M[0].num_heads,'heads',M[0].ssm_state_size,'x',M[0].head_dim,'|',len(A),'attention layers',flush=True);return model
def prompt(model,x):
    g.mode=None;p=torch.tensor([x['prompt_ids']],device='cuda')
    with torch.no_grad(): o=model(input_ids=p,use_cache=True,logits_to_keep=1)
    c=o.past_key_values;g.S={m.layer_idx:c.get_recurrent_state(m.layer_idx,state_idx=0) for m in g.M};g.group=x['rid'];return o.logits[:,-1].float(),c,p.shape[1]
def price(n):
    J=json.load(open(A_+f'E-0191/specs/{n}.json'));model=load(J['model'],torch.float32 if J.get('dtype')=='fp32' else torch.bfloat16);T=J['T'];emb=model.get_input_embeddings();out={}
    for i,x in enumerate(J['rows']):
        for dr in range(J.get('draws',1)):
            t0=time.time();lg,c,P=prompt(model,x);gen=torch.tensor(x['gen'][:T],device='cuda');t_=len(gen);g.S={j:s.float() for j,s in g.S.items()};g.st={};g.kv={};g.gg={};g.sp={};g.mode='price';e=emb(gen[None]).detach().requires_grad_(True);o=model(inputs_embeds=e,past_key_values=c,use_cache=True).logits[0]
            lp=torch.log_softmax(o[:-1].float(),-1);y=torch.multinomial(lp.detach().exp(),1,generator=torch.Generator('cuda').manual_seed(1000*i+dr));J_=lp.gather(-1,y).sum();J_.backward();g.mode=None
            out[f'st_{i}_{dr}']=torch.stack([g.st[k] for k in range(len(g.M))]).numpy();out[f'kv_{i}_{dr}']=torch.stack([g.kv[k] for k in range(len(g.A))]).numpy();out[f'gg_{i}_{dr}']=torch.stack([g.gg[k] for k in range(len(g.M))]).numpy();out[f'P_{i}']=P;out[f'sp_{i}_{dr}']=torch.stack([g.sp[k] for k in range(len(g.M))]).numpy();s=.5*(out[f'st_{i}_{dr}'].astype(float)**2).sum((0,1,3))/t_;k=.5*(out[f'kv_{i}_{dr}'].astype(float).sum(4)**2).sum((0,2,4))/t_
            print(x['rid'],dr,'prompt',P,'tokens',t_,round(time.time()-t0),'s; forecast KL a token, whole state at',dict(zip(SW,s.round(5))),'K',dict(zip(KW,k[0].round(5))),'V',dict(zip(KW,k[1].round(5))),'peak GB',round(torch.cuda.max_memory_allocated()/2**30,1),flush=True);del o,lp,J_,e,c;torch.cuda.empty_cache()
    np.savez_compressed(A_+f'E-0194/b/{n}.jsonl.price.npz',rids=[x['rid'] for x in J['rows']],**out);print('[hy363] DONE',flush=True)
@torch.no_grad()
def replay(n):
    """arms: {name, state: 16 | width | [[layer, head, width], ..] at token 0, kv: the same with [att layer, role, head, width], ev: [[token, 's' | 'k', ...unit, width], ..]}"""
    J=json.load(open(A_+f'E-0191/specs/{n}.json'));model=load(J['model'],torch.float32 if J.get('dtype')=='fp32' else torch.bfloat16);T=J['T'];AR=J['arms'];kl=np.full((len(J['rows']),max(len(a) for a in ([AR] if isinstance(AR,list) else AR.values())),T),np.nan,np.float32);nm=[]
    for i,x in enumerate(J['rows']):
        ar=AR if isinstance(AR,list) else AR[x['rid']];na=len(ar);t0=time.time();lg,c,P=prompt(model,x);gen=torch.tensor(x['gen'][:T],device='cuda');Hk=c.layers[g.A[0].layer_idx].keys.shape[1];D=c.layers[g.A[0].layer_idx].keys.shape[3];N=P+len(gen)+1;g.bits=[torch.full((na,m.num_heads),16,device='cuda') for m in g.M];g.kbits=[torch.full((2,na,Hk),16,device='cuda') for _ in g.A];g.rot=[Rot(g.group,z,D,'cuda') for z in range(len(g.A))];g.X=[];g.R=[];g.E=[]
        for z,m in enumerate(g.A):
            l=c.layers[m.layer_idx];X=[];R=[];E=[]
            for r,y in enumerate((l.keys,l.values)):
                assert y.dtype==torch.bfloat16;q=torch.zeros(na,Hk,N,D,device='cuda',dtype=y.dtype);q[:,:,:P]=y;X.append(q)
            g.X.append(X);g.R.append(R);g.E.append(E)
        g.n=P;g.S={j:s.float().transpose(-1,-2).expand(na,-1,-1,-1).clone() for j,s in g.S.items()};widen(c,na);ev={}
        for a,q in enumerate(ar):
            for w in ([q['state']] if isinstance(q.get('state'),int) else []): [b[a].fill_(w) for b in g.bits]
            for l,h,w in (q['state'] if isinstance(q.get('state'),list) else []): g.bits[l][a,h]=w
            for z,r,h,w in ([(z,r,h,q['kv']) for z in range(len(g.A)) for r in(0,1) for h in range(Hk)] if isinstance(q.get('kv'),int) else q.get('kv') or []): setkv(z,r,a,h,w)
            for e in q.get('ev') or []: ev.setdefault(e[0],[]).append((a,*e[1:]))
        g.amp=torch.tensor([float(q.get('al',1)) for q in ar],device='cuda') if any('al' in q or 'open' in q for q in ar) else None;g.op=torch.tensor([bool(q.get('open')) for q in ar],device='cuda');assert g.amp is None or ar[0]['name']=='exact'
        g.nx=torch.tensor([bool(q.get('nx')) for q in ar],device='cuda') if any(q.get('nx') for q in ar) else None;g.rs=[q.get('rs',0) for q in ar] if any(q.get('rs') for q in ar) else None;assert g.rs is None or ar[0]['name']=='exact';F_={None:-1,'exact':0,'fp8':1,'int8':2,'bf16':3};g.wq=[torch.tensor([F_[(q['wq'] if isinstance(q.get('wq'),list) else [q.get('wq')]*2)[k]] for q in ar],device='cuda') for k in(0,1)];assert g.fx is None if hasattr(g,'fx') else True
        g.rb=None
        if any(q.get('basis') for q in ar):
            g.rb=[torch.zeros((na,m.num_heads,17),dtype=torch.bool,device='cuda') for m in g.M]
            for a,q in enumerate(ar):
                if q.get('basis')==1: [b[a].fill_(True) for b in g.rb]
                else: [g.rb[u[0]].__setitem__((a,u[1],w),True) for u in q.get('basis') or [] for w in (u[2] if len(u)>2 else range(16))]
        g.fx=torch.tensor([bool(q.get('fix')) for q in ar],device='cuda') if any('fix' in q for q in ar) else None
        assert not any(q.get('kv') or q.get('ev') for q in ar);g.cod=[q.get('cod') for q in ar];g.gen=torch.Generator('cuda').manual_seed(360+i);g.err={};assert ar[0]['name']=='exact' and g.amp is None
        for j in g.S: S0=g.S[j];Z=fold(S0,g.bits[g.sl[j]],None if g.rb is None else rbw(g.rb[g.sl[j]],g.bits[g.sl[j]]));g.S[j]=codes(S0,Z) if g.fx is None else torch.where(g.fx[:,None,None,None],S0,Z)
        lg=lg.expand(na,-1);g.mode='step'
        for t in range(len(gen)):
            for a,k,*u in ev.get(t,[]):
                if k=='s': g.bits[u[0]][a,u[1]]=u[2]
                else: setkv(u[0],u[1],a,u[2],u[3])
            l=lg.log_softmax(-1);q=l[:1];kl[i,:na,t]=(q.exp()*(q-l)).sum(-1).cpu();g.fold=(t+1)%P9==0;g.t=t
            if t+1<len(gen): lg=model(input_ids=gen[t].expand(na,1),past_key_values=c,use_cache=True,logits_to_keep=1).logits[:,-1].float();g.n+=1
        np.savez_compressed(A_+f'E-0194/b/{n}.jsonl.fst{i}.npz',s=torch.stack([FS[l]['s'] for l in range(len(g.M))]).numpy(),names=[q['name'] for q in ar]);FS.clear()
        g.mode=None;nm.append([q['name'] for q in ar]);np.savez_compressed(A_+f'E-0194/b/{n}.jsonl.err{i}.npz',err=torch.stack([torch.stack([g.err[a][l] for l in range(len(g.M))]) for a in sorted(g.err)]).numpy(),names=nm[-1]);s=np.nansum(kl[i,:na],-1);print(x['rid'],'prompt',P,'tokens',len(gen),round(time.time()-t0),'s KL sum',dict(zip(nm[-1],s.round(2).tolist())) if na<20 else s.round(2)[:8].tolist(),'|S - exact| / |S| at the last sample',dict(zip(nm[-1][1:],(lambda w:(w[:,1:].sum((0,2))/w[:,0].sum()).sqrt())(torch.stack([g.err[max(g.err)][l] for l in range(len(g.M))])).numpy().round(4).tolist())),'peak GB',round(torch.cuda.max_memory_allocated()/2**30,1),flush=True);del c;g.X=g.R=g.E=None;torch.cuda.empty_cache()
    np.savez_compressed(A_+f'E-0194/b/{n}.jsonl.kl.npz',kl=kl,rids=[x['rid'] for x in J['rows']],names=np.array([json.dumps(q) for q in nm]));print('[hy363] DONE',flush=True)
def test():
    torch.manual_seed(0);R=torch.randn
    S=R(5,3,128,80);b=torch.tensor([[16]*3]+[[2,3,16]]*4);g.amp=torch.tensor([1.,1.,0.,.5,1.]);g.op=torch.tensor([False,False,False,False,True]);O=fold(S,b);g.amp,al=None,g.amp;C=codech(S,b)
    assert torch.equal(O[0],S[0]) and torch.allclose(O[1],C[1],atol=2e-6) and torch.equal(O[2],S[2]) and torch.allclose(O[3],(S[3]+C[3])/2,atol=2e-6) and torch.allclose(O[4,0],S[4,0]+codec(S[0,0],2)-S[0,0],atol=2e-6) and torch.equal(O[4,2],S[4,2]) and torch.equal(fold(S,b),C);print('fold with al, open: ok')
    rb=torch.tensor([[False]*3]+[[True,False,True]]*4);O=codech(S,b,rb);assert torch.equal(O[0],S[0]) and torch.equal(O[1,0],codeb(S[1,0],2,1)) and torch.equal(O[1,1],codec(S[1,1],3)) and torch.equal(O[1,2],S[1,2]);Rb=torch.zeros(5,3,17,dtype=torch.bool);Rb[1:,0,2]=True;Rb[1:,1,2]=True;assert torch.equal(rbw(Rb,b),torch.tensor([[False]*3]+[[True,False,False]]*4));print('basis a head and width: ok')
    import ref179
    x=R(4,256,128).bfloat16()
    for w in KW:
        a=torch.stack([ref179.mm(b.transpose(-1,-2),w).transpose(-1,-2) for b in x.unflatten(1,(2,128)).flatten(0,1)]).view(4,256,128);assert torch.equal(kcode(x.float(),'K',w),a.float()) and torch.equal(kcode(x.float(),'V',w),ref179.mm(x,w).float()),w
        if w<4:
            y=kcode(x.float(),'V',w+1);assert torch.equal(klower(y,'V',w),ref179.shift(y.bfloat16(),w).float())
    y=kcode(x.float()[None],'K',3)[0];assert torch.equal(kcode_t(x.float()[None],0,torch.full((1,4,1,1),3.))[0],y);S=R(2,3,128,80);b=torch.tensor([[2,3,16],[8,6,4]]);O=codech(S,b);assert torch.equal(O[0,0],codec(S[0,0],2)) and torch.equal(O[1,1],codec(S[1,1],6)) and torch.equal(O[0,2],S[0,2])
    T,H,N,V=30,2,16,32;la=-R(T,H).abs()*.2;u,B,C,W=R(T,H,V),R(T,H,N),R(T,H,N),R(T,H,V);S0=R(H,N,V);o=state_price(S0,la,u,B,C,W);s=S0.clone();E=[];y=0
    for t in range(T):
        s=s*la[t].exp()[:,None,None]+B[t][:,:,None]*u[t][:,None,:];y=y+((C[t][:,:,None]*s).sum(1)*W[t]).sum()
        if (t+1)%P9==0: e=torch.zeros_like(s,requires_grad=True);E.append((t,e,s.detach().clone()));s=s+e
    G_=torch.autograd.grad(y,[e for _,e,_ in E]);k=max(float((torch.stack([(d*(codec(z,b)-z)).sum((-1,-2)) for b in SW],1)-o[:,:,t//P9]).abs().max()) for (t,_,z),d in zip(E,G_));print("state inner product, largest difference",k);assert k<3e-3*float(o.abs().max()),k
    z=path_price(S0,la,u,B,C,W);m=0.                                            # against the replay's own recursion (step_scan), one head and width at a time
    for k in(0,1):
        for i,b in enumerate(SW):
            a=S0.clone();q=codeb(S0,b,k);y=torch.zeros(H,T//P9+1)
            for t in range(T):
                l=la[t].exp()[:,None,None];d=q*l-a*l;y[:,t//P9]+=((C[t][:,:,None]*d).sum(1)*W[t]).sum(-1);a=a*l+B[t][:,:,None]*u[t][:,None,:];q=q*l+fp8(B[t])[:,:,None]*fp8(u[t])[:,None,:]
                if (t+1)%P9==0: q=codeb(q,b,k)
            m=max(m,float((y-z[:,k,i]).abs().max()))
    x=R(2,N,V);assert torch.allclose(codeb(x,3,0),codec(x,3)) and m<1e-3*float(z.abs().max()),m;print('stored-path price: ok',m)
    D,P,T,Hk,Hq=16,300,200,2,4;q,k_,v=R(1,Hq,T,D),R(1,Hk,P+T,D),R(1,Hk,P+T,D);go=R(1,Hq,T,D);rot=Rot('a',0,D,'cpu');o=kv_price(q,k_,v,go,.25,P,rot);pl=torch.arange(P,P+T);nb=(P+T+127)//128
    for r in(0,1):
        X=rot.f((k_,v)[r][0],r);n=(P+T)//128*128 if r==0 else P+T;c=kcode(X[:,:n],'KV'[r],4);e=torch.zeros_like(X);e[:,:n]=rot.b(c,r)-(k_,v)[r][0,:,:n]
        for a,h,bl in((0,1,0),(1,0,1),(1,1,2)):
            al=torch.zeros((),requires_grad=True);z=torch.zeros_like(e);z[h,bl*128:(bl+1)*128]=e[h,bl*128:(bl+1)*128];tot=0
            for t in range(a*128,min(T,a*128+128)):
                p=P+t;lim=p//128*128 if r==0 else p-128;m=(torch.arange(P+T)<lim)[None,:,None];Y=[k_,v];Y[r]=Y[r]+al*(z*m)[None];tot=tot+(sdpa(q[:,:,t:t+1],Y[0][:,:,:p+1],Y[1][:,:,:p+1],None,.25)*go[:,:,t:t+1]).sum()
            d=float(torch.autograd.grad(tot,al)[0]) if tot.requires_grad else 0.;assert abs(d-float(o[r,h,0,a,bl]))<1e-2*max(1,abs(d)),(r,a,h,bl,d,float(o[r,h,0,a,bl]))
    print('TEST PASS')
def test360():
    torch.manual_seed(1);S=torch.randn(6,3,256,128)*torch.randn(6,3,256,1).exp();e=S[0];x=S[1];n=torch.Generator().manual_seed(0)
    assert torch.equal(cod('base',x,e,n),codec(x,8)) and torch.equal(cod('fresh',x,e,n),codec(e,8)) and torch.equal(cod('ysc',e,e,n),codec(e,8)) and torch.equal(cq(x,7),codec(x,4))
    w=lambda k:float((cod(k,x,e,n)-x).norm()/x.norm());E={k:w(k) for k in('base','b10','b12','b16','ysc','noref','row','twin','sr')};print('one-fold error',{k:round(v,6) for k,v in E.items()});assert E['b12']/E['b16']>10 and E['base']/E['b10']>3 and E['b10']/E['b12']>3 and abs(E['twin']/E['base']-1)<1e-3 and 1.2<E['sr']/E['base']<1.7
    m=torch.stack([cod('sr',x,e,n)-x for _ in range(30)]).mean(0);b=cod('base',x,e,n)-x;t=torch.stack([cod('twin',x,e,n)-x for _ in range(30)]).mean(0);print('mean error over 30 draws / base: sr %.3f twin %.3f'%(m.norm()/b.norm(),t.norm()/b.norm()));assert m.norm()/b.norm()<.35 and t.norm()/b.norm()<.25
    y=dv(x,x.abs().mean(-1,keepdim=True).sqrt());c=cod('noref',x,e,n);assert float((c-x).abs().div(x.abs().mean(-1,keepdim=True).sqrt()*y.abs().amax(-2,keepdim=True)/127).max())<.52,'noref clips'
    g.cod=[None,'base',None,'fresh','b12',None];O=codes(S,S.clone());assert torch.equal(O[0],S[0]) and torch.equal(O[1],codec(S[1],8)) and torch.equal(O[2],S[2]) and torch.equal(O[3],codec(S[0],8));print('TEST360 PASS')
def test363():
    torch.manual_seed(2);x=torch.randn(1,256,128)*torch.randn(1,256,1).exp()
    for b in SW:
        n=codec(x,b);h=scode(x,b,.5);m=torch.stack([scode(x,b) for _ in range(16)]);s=m[0]-x;q=lambda e:float(e.norm()/x.norm());i=(n-x).abs()<1e9
        assert torch.equal(codeb(x,b,0),n) and float((h!=n).float().mean())<1e-3,(b,'U = .5 is not nearest')
        print(b,'bit: error nearest %.4f stochastic %.4f, mean of 16 draws %.4f (noise alone %.4f)'%(q(n-x),q(s),q(m.mean(0)-x),q(s)/4));assert 1<q(s)/q(n-x)<2 and (b<4 or q(m.mean(0)-x)<1.6*q(s)/4)
    print('TEST363 PASS')
if __name__=='__main__': dict(test363=test363,test360=test360,test=test,price=lambda:price(sys.argv[2]),replay=lambda:replay(sys.argv[2]))[sys.argv[1]]()
