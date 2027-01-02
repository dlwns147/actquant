"""hy446.py (container aqrl_e187; step 446): WHAT A STATE HEAD READS, by the age of the write: every read of Qwen3.5-4B's 768 state heads taken apart into its writes, EXACT state (no code anywhere), on saved texts; no generation
usage  replay SPEC | test (CPU, random tensors against the written-out product)
STATE  S_t = A_t S_(t-1) + b_t k_t v_t', A_t = a_t (I - b_t k_t k_t'), read AFTER the write: y_t = q_t' S_t (q carries the 1/sqrt K; hy373.heads gives q k v a b per value head, a key head serving two value heads)
HOW    ONE forward over prompt + new tokens, no cache; q k v g b of all layers are caught and the state starts at 0 before the first prompt token. So nothing is 'carried from the prompt': a prompt write is a write like any other and a lag runs into the prompt as far as it has to
       adjoint: w = q_t; for lag l = 0, 1, ..: i = t - l, c = b_i (w . k_i), the write gives c v_i, then w <- A_i w (A is symmetric). After lag 4096: far = w' S_(t-4097), all older writes as ONE sum (0 if the text is younger)
TOKENS ns a text, one in each of ns equal stretches of the new tokens after `skip` (fixed seed)
OUT    E-0194/b/SPEC.jsonl.sg446.npz. Sums over the sampled t, [texts, 768, ...]; _o = the same for the layer output: vector x -> out_proj_h (norm weight * silu(z_t) * x / rms(y_t)), rms of the WHOLE read, so parts still add up to the head's output
       e, e_o [26]      sum of |write|^2 by lag: 0..16 one by one, 17-32, 33-64, .., 2049-4096 (sums of energies of SINGLE writes), last = |far|^2 (energy of ONE SUM: not of the same kind)
       rec, rest (_o) [6]  |sum of the writes at lag <= L|^2 and |all the others|^2, L = 0 8 16 64 256 1024;  y2 (_o) |whole read|^2 = rec + rest + 2 <rec, rest>
       recn, restn (_o), cos (_o) [6]  sums of the norms and of the cosine of those two (0 where one is under 1e-5 of the other: rounding noise)
       er2, wr2, ecos   |b_t k_t' S_(t-1)|^2, |b_t v_t|^2, cosine of k_t' S_(t-1) and v_t (1 = the same value again, 0 = something else)
       top5             sum of |y_t|^2 over the 5 % largest sampled t;  yt [768, ns] |y_t|^2 itself;  t [ns] places, counted from the first prompt token;  ns, rids, plen, n
LAST LINE '[hy446] SPEC done'"""
import os,sys,json,time,importlib,numpy as np,torch
import price380 as PP
Y=PP.hy;K,V,NH=128,128,768;CUTS=[0,8,16,64,256,1024];MAX=4096;NB=26
bin_=lambda l:l if l<=16 else 12+(l-1).bit_length()          # 17-32 -> 17, .., 2049-4096 -> 24; 25 = far
quad=lambda x,G:(torch.bmm(x.transpose(0,1),G)*x.transpose(0,1)).sum(-1).T          # x [ns, h, V], G [h, V, V]
sq=lambda x:(x*x).sum(-1)
def adjoint(q,k,v,a,b,ts,D,G):
    """q D [ns, h, .] at the sampled places ts; k v [T, h, .], a b [T, h] -> energies by lag (e, e_o), the sums up to each cut, the sum of all lags, w for the far end"""
    w=q.clone();ns,h=q.shape[:2];e=torch.zeros(NB,ns,h,device=q.device);eo=e.clone();cum=torch.zeros_like(D);C=[]
    for l in range(MAX+1):
        i=ts-l;ok=(i>=0)[:,None];i=i.clamp_min(0);ki=k[i];c=(w*ki).sum(-1)*b[i]*ok;x=c[...,None]*v[i];e[bin_(l)]+=sq(x);eo[bin_(l)]+=quad(x*D,G);cum+=x
        if l in CUTS: C.append(cum.clone())
        w=a[i][...,None]*(w-c[...,None]*ki)
        if l%256==255 and l>=int(ts.max()): break          # every sampled token is back at the start of the text
    return e,eo,C+[cum.clone()]*(len(CUTS)-len(C)),cum,w
def forward(q,k,v,a,b,ts,w,P):
    """the recurrence from 0 -> reads at ts, far ends w' S_(t-MAX-1), erase row b k'S_(t-1) at ts, its cosine with v, the state after the prompt"""
    T,h=k.shape[:2];S=torch.zeros(h,k.shape[-1],v.shape[-1],device=q.device);y,far,er=(torch.zeros(len(ts),h,v.shape[-1],device=q.device) for _ in range(3));co=torch.zeros(len(ts),h,device=q.device);at={t:n for n,t in enumerate(ts.tolist())};SP=None
    for t in range(T):
        r=torch.bmm(k[t][:,None],S)[:,0];n=at.get(t)
        if n is not None: er[n]=b[t][:,None]*r;co[n]=torch.cosine_similarity(r,v[t],-1,1e-20)
        S.mul_(a[t][:,None,None]).baddbmm_((b[t][:,None]*k[t])[...,None],(v[t]-a[t][:,None]*r)[:,None])
        if n is not None: y[n]=torch.bmm(q[n][:,None],S)[:,0]
        m=at.get(t+MAX+1)
        if m is not None: far[m]=torch.bmm(w[m][:,None],S)[:,0]
        if t==P-1: SP=S.clone()
    return y,far,er,co,SP
def text(q,k,v,a,b,ts,D,G,P):
    e,eo,C,cum,w=adjoint(q,k,v,a,b,ts,D,G);y,far,er,co,SP=forward(q,k,v,a,b,ts,w,P);tot=cum+far;e[-1]=sq(far);eo[-1]=quad(far*D,G);O={};s=lambda x:x.double().sum(-2)          # the axis of t is always the one before the heads
    C=torch.stack(C);R=tot-C;yt=sq(tot);O.update(e=s(e).T,e_o=s(eo).T,y2=s(yt),y2_o=s(quad(tot*D,G)))
    for n,f in(('',lambda x,y:(x*y).sum(-1)),('_o',lambda x,y:torch.stack([(torch.bmm((i*D).transpose(0,1),G)*(j*D).transpose(0,1)).sum(-1).T for i,j in zip(x,y)]))):
        rr,ss,rs=f(C,C).clamp_min(0),f(R,R).clamp_min(0),f(C,R);O.update({'rec'+n:s(rr).T,'rest'+n:s(ss).T,'recn'+n:s(rr.sqrt()).T,'restn'+n:s(ss.sqrt()).T,'cos'+n:s(torch.where(torch.minimum(rr,ss)>1e-10*torch.maximum(rr,ss),rs/(rr.sqrt()*ss.sqrt()).clamp_min(1e-30),0.)).T})
    O.update(er2=s(sq(er)),wr2=s(sq(b[ts][...,None]*v[ts])),ecos=s(co),top5=yt.double().topk(-(-len(ts)//20),0).values.sum(0),yt=yt.T);return O,tot,y,SP
def places(P,N,skip,ns,seed): L=(N-skip)/ns;assert L>=1,(N,skip,ns);return P+skip+np.floor((np.arange(ns)+np.random.default_rng(seed).random(ns))*L).astype(int)
class CA: on=False;X={};Y={};O={};S={};Z={};W={};ts=None;P=0
def catch(model):
    """on top of price380.patch (off, it only keeps the layer number): the model goes on with its own output; beside it the same function gives FP32 reads at ts and the state after the prompt"""
    m=PP.patch(model);mod=importlib.import_module(type(m[0]).__module__);name='torch_chunk_gated_delta_rule';orig=getattr(mod,name)
    def rule(query,key,value,g,beta,initial_state=None,output_final_state=False,**kw):
        r=orig(query,key,value,g=g,beta=beta,initial_state=initial_state,output_final_state=output_final_state,**kw)
        if CA.on:
            assert initial_state is None,'the text must start from no state';j=PP.CP.j;P=CA.P;CA.X[j]=[x[0].clone() for x in(query,key,value,g,beta)];CA.O[j]=r[0][0,CA.ts].clone()
            CA.Y[j]=orig(query.float(),key,value,g=g,beta=beta,initial_state=None,output_final_state=False,**kw)[0][0,CA.ts].float().clone();CA.S[j]=orig(query[:,:P].float(),key[:,:P],value[:,:P],g=g[:,:P],beta=beta[:,:P],initial_state=None,output_final_state=True,**kw)[1][0].float().clone()
        return r
    setattr(mod,name,rule)
    for x in m:
        x.in_proj_z.register_forward_hook(lambda s,a,o,j=x.layer_idx:CA.Z.__setitem__(j,o[0,CA.ts].float()) if CA.on else None);x.out_proj.register_forward_hook(lambda s,a,o,j=x.layer_idx:CA.W.__setitem__(j,o[0,CA.ts].float()) if CA.on else None)
    return m
def check(n,val,lim,more=''): ok=bool(val<lim);print(f'[t446] {n}: {val:.2e} (limit {lim:g}){more}: {"PASS" if ok else "FAIL"}',flush=True);assert ok,n
def replay(n):
    t0=time.time();J=json.load(open(Y.A_+f'E-0191/specs/{n}.json'));out=Y.A_+f'E-0194/b/{n}.jsonl.sg446.npz';assert not os.path.exists(out),out;model=Y.load(J['model']);m=catch(model);rec=[x.layer_idx for x in m];dev=model.device;assert len(rec)==24;ns=J['ns'];R=[];TS=[]
    nw=torch.cat([x.norm.weight.detach().float().view(1,1,-1).expand(1,32,-1) for x in m],1);Wo=torch.stack([x.out_proj.weight.detach().float() for x in m]);G=torch.cat([torch.einsum('jhv,jhu->hvu',*[x.view(-1,32,V)]*2) for x in Wo]);print('model',round(time.time()-t0),'s',flush=True)
    lay=lambda x,y:((x-y).unflatten(1,(24,32)).flatten(2).norm(dim=-1)/y.unflatten(1,(24,32)).flatten(2).norm(dim=-1))          # relative error, [t, layer]
    with torch.no_grad():
        for i,x in enumerate(J['rows']):
            t0=time.time();ids=x['prompt_ids']+x['gen'][:J['T']];P=len(x['prompt_ids']);T=len(ids);ts=torch.tensor(places(P,T-P,J['skip'],ns,446000+i),device=dev);assert int(ts[-1])<T;CA.ts,CA.P=ts,P;CA.on=True;model.model(input_ids=torch.tensor([ids],device=dev),use_cache=False);CA.on=False;I=[[] for _ in range(5)]
            for j in rec:
                X=CA.X.pop(j);X[0]=X[0][ts]
                for s,y in zip(I,Y.heads(*[y[:,None] for y in X])): s.append(y)
            q=torch.cat(I[0],1);I[0]=None;c=[]
            for u in range(1,5): c.append(torch.cat(I[u],1));I[u]=None          # one at a time: 5 GB each of k and v on a 12,800-token text
            k,v,a,b=c;del c;f=lambda d:torch.cat([d.pop(j) for j in rec],1);Ym,Ob=f(CA.Y),f(CA.O);z=torch.cat([CA.Z.pop(j).view(ns,32,V) for j in rec],1);SP0=torch.cat([CA.S.pop(j) for j in rec]);Lo=torch.stack([CA.W.pop(j) for j in rec],1);torch.cuda.synchronize();t1=time.time()
            D=nw*torch.nn.functional.silu(z)*(V/(sq(Ym)+V*1e-6)).sqrt()[...,None];O,tot,y,SP=text(q,k,v,a,b,ts,D,G,P);torch.cuda.synchronize()
            print(x['rid'],'prompt',P,'new',T-P,'read at',ns,'tokens | s forward',round(t1-t0),'replay',round(time.time()-t1),'| peak GB',round(torch.cuda.max_memory_allocated()/2**30,1),flush=True)
            r=lay(tot,Ym);h=(tot-Ym).norm(dim=-1)/Ym.norm(dim=-1).clamp_min(1e-20);check('(a) writes + far end = q S of the module, worst token and layer of all',float(r.max()),1e-3,f', single heads: median {float(h.median()):.1e} worst {float(h.max()):.1e}')
            r=lay(y.to(Ob.dtype).float(),Ob.float());check('(b) read of the recurrence, cast as the module does = own output of the module, mean',float(r.mean()),1e-3,f', worst {float(r.max()):.1e}, equal entries {float((y.to(Ob.dtype)==Ob).float().mean()):.4f}')
            check('(c) state after the prompt, from 0 through every prompt write = the module\'s, worst layer',float(((SP-SP0).view(24,-1).norm(dim=-1)/SP0.view(24,-1).norm(dim=-1)).max()),1e-3,f', sampled tokens whose 4,096 lags enter the prompt {int((ts-MAX<P).sum())} of {ns}, reach the start {int((ts<=MAX).sum())}')
            o=torch.einsum('ljv,nlv->nlj',Wo,(tot*D).view(ns,24,32*V));check('(d) parts through norm, gate, out_proj = own output of the layer, mean',float(((o-Lo).norm(dim=-1)/Lo.norm(dim=-1)).mean()),3e-2)
            O={n_:y_.cpu().numpy() for n_,y_ in O.items()};assert all(np.isfinite(y_).all() for y_ in O.values());O['yt']=O['yt'].astype(np.float32);R.append(O);TS.append(ts.cpu().numpy());s=O['rec'].sum(0)/O['y2'].sum();print('  all heads, |sum of lags <= L|^2 / |read|^2',dict(zip(CUTS,s.round(3).tolist())),flush=True);del q,k,v,a,b,Ym,Ob,z,D,Lo,o,tot,y,SP,SP0,r,h
    np.savez_compressed(out,**{k_:np.stack([o[k_] for o in R]) for k_ in R[0]},t=np.stack(TS),ns=ns,cuts=CUTS,rids=[x['rid'] for x in J['rows']],plen=[len(x['prompt_ids']) for x in J['rows']],n=[min(J['T'],len(x['gen'])) for x in J['rows']]);print(f'[hy446] {n} done, {len(R)} texts',flush=True)
def test():
    """random tensors in double against the product written out; MAX = 20 (far end used) and 4096 (every lag inside the text)"""
    global MAX
    torch.manual_seed(0);torch.set_default_dtype(torch.float64);T,h,d,P=90,4,12,30;l2=lambda x:x/x.norm(dim=-1,keepdim=True);k=l2(torch.randn(T,h,d)+1);v=torch.randn(T,h,d);a=1-.1*torch.rand(T,h);b=.9*torch.rand(T,h);ts=torch.tensor([5,20,21,47,70,89]);q=l2(torch.randn(6,h,d)+1);D=torch.randn(6,h,d);W=torch.randn(h,9,d);G=W.transpose(1,2)@W;I=torch.eye(d)
    assert [bin_(l) for l in(0,16,17,32,33,64,65,2048,2049,4096)]==[0,16,17,17,18,18,19,23,24,24]
    for MAX in(20,4096):
        O,tot,y,SP=text(q,k,v,a,b,ts,D,G,P);B={n:torch.zeros_like(x) for n,x in O.items()};yb=torch.zeros(6,h,d)
        for j in range(h):
            A=[a[i,j]*(I-b[i,j]*torch.outer(k[i,j],k[i,j])) for i in range(T)];S=[torch.zeros(d,d)]
            for i in range(T): S.append(A[i]@S[-1]+b[i,j]*torch.outer(k[i,j],v[i,j]))
            assert torch.allclose(SP[j],S[P])
            for n,t in enumerate(ts.tolist()):
                X=[]
                for i in range(t,-1,-1):
                    M=I
                    for u in range(t,i,-1): M=M@A[u]
                    X.append(q[n,j]@M@(b[i,j]*torch.outer(k[i,j],v[i,j])))
                X=torch.stack(X);yb[n,j]=X.sum(0);assert torch.allclose(yb[n,j],q[n,j]@S[t+1]);o=lambda x:W[j]@(D[n,j]*x);far=X[MAX+1:].sum(0)
                for nm,f in(('',lambda x:x),('_o',o)):
                    for l in range(min(len(X),MAX+1)): B['e'+nm][j,bin_(l)]+=sq(f(X[l]))
                    B['e'+nm][j,25]+=sq(f(far));B['y2'+nm][j]+=sq(f(yb[n,j]))
                    for c,L in enumerate(CUTS):
                        L=min(L,MAX) if L<=MAX else len(X)          # a cut beyond MAX cannot occur in a run: not compared below
                        r,s=f(X[:L+1].sum(0)),f(X[L+1:].sum(0));B['rec'+nm][j,c]+=sq(r);B['rest'+nm][j,c]+=sq(s);B['recn'+nm][j,c]+=r.norm();B['restn'+nm][j,c]+=s.norm();B['cos'+nm][j,c]+=(r@s)/(r.norm()*s.norm()) if min(sq(r),sq(s))>1e-10*max(sq(r),sq(s)) else 0.
                r=k[t,j]@S[t];B['er2'][j]+=b[t,j]**2*sq(r);B['wr2'][j]+=b[t,j]**2*sq(v[t,j]);B['ecos'][j]+=r@v[t,j]/(r.norm()*v[t,j].norm());B['yt'][j,n]=sq(yb[n,j])
            B['top5'][j]=B['yt'][j].max()
        nc=sum(c<=MAX for c in CUTS);err={}
        for n in O:
            x,z=O[n],B[n]
            if n.startswith(('rec','rest','cos')): x,z=x[:,:nc],z[:,:nc]
            err[n]=float((x-z).abs().max()/z.abs().max().clamp_min(1e-30))
        check(f'adjoint and recurrence against the written-out product, MAX {MAX}, worst of {len(err)} sums',max(err.values()),1e-9,f' ({max(err,key=err.get)})');check(f'sum of writes + far end = read, MAX {MAX}',float((tot-yb).norm()/yb.norm()),1e-12)
    p=places(770,6144,1024,128,1);assert len(set(p))==128 and p[0]>=770+1024 and p[-1]<770+6144;print('TEST OK')
if __name__=='__main__':
    if sys.argv[1]=='test': test()
    else: replay(sys.argv[2])
