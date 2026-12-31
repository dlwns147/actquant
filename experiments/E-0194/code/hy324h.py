"""hy324h.py = hy324g.py, faster: every decoder layer is recomputed in the backward pass (its cache layer put back first) instead of its saved tensors going to the host (cards stood at 7 to 20 %); with SCAN=1 the injection scan of hy324.py (one / rest / all x a, linear shift) in the same run; PAR=1 = text 0: prices with and without the recomputation must agree. Below: hy324g.py's text.
hy324g.py = hy324f.py + the control of p167: the SAME draws form at tau = 0 (stored-path price) in the same FP32 pass, all widths from one forward (sp0_i [layers, heads, widths]). Below: hy324f.py's text.
hy324f.py (step 324 f) = hy324.py whose signed path price (level right, order of heads not repeatable: halves of the texts agree .11 to .48) is replaced by the FISHER ON THE PATH: with KL(0||1) = integral (1 - tau) d' F(tau) d, one node tau = 1/3 of weight 1/2 (exact for F linear in tau): price = 1/2 E_y~p_tau [ (sum_t < d log p_tau(y) / dread_t, d_t >)^2 ] / T, all heads displaced by tau d; the stored-path price is the same with tau = 0. ND draws. Below: hy324.py's text.
hy324.py test | run SPEC (container): step 324, round i22. The stored read error d_t = C_t (stored - exact) of every state head and width is computed once from its own codec recursion on the exact inputs (hy323p.path_price's recursion, plain basis) and ADDED to the exact read, times a (and a sign a head); the recursion itself is untouched, everything downstream is recomputed.
scan  KL(exact || a) summed over tokens for a head group (one = the dearest head, rest, all) at width 4; all widths at a = 1; lin = softmax KL of the logit shift taken at a = .003, times 1/.003
pi    a head's price a token = 1/2 sum over the 2 Gauss nodes of < dKL/dread at node, sign x d > / T; signs +-1 a head, one draw a text, the same at all widths and nodes. dKL/dlogits = p_a - p_exact, no label draws
SPEC rows: rid, prompt_ids, gen, top [layer, head]; T, model, dtype fp32"""
import sys,os,json,time,copy,importlib,numpy as np,torch
import hy323p as Y
g=Y.g;SW=Y.SW;P9=Y.P9;A_=Y.A_;GN=(.5-.5/3**.5,.5+.5/3**.5);ND=int(os.environ.get('ND',4))
def read_err(S,la,u,B,C):
    """[widths, T, H, V] stored minus exact read"""
    T=la.shape[0];s=S;Z=torch.stack([Y.codec(S,b) for b in SW],1);fu,fB=Y.fp8(u),Y.fp8(B);o=torch.empty(len(SW),T,S.shape[0],S.shape[2],device=S.device)
    for t in range(T):
        l=la[t].exp();s=s*l[:,None,None];Z=Z*l[:,None,None,None];o[:,t]=((C[t][:,None,None,:]@Z)[...,0,:]-(C[t][:,None,:]@s)).transpose(0,1)
        s=s+B[t][:,:,None]*u[t][:,None,:];Z=Z+(fB[t][:,:,None]*fu[t][:,None,:])[:,None]
        if (t+1)%P9==0: Z=torch.stack([Y.codec(Z[:,i],b) for i,b in enumerate(SW)],1)
    return o
def patch2(model):
    from transformers import AutoConfig
    mod=importlib.import_module(type(model).__module__);s0,a0=mod.mamba2_scan_forward,mod.eager_attention_forward;chunk=mod.mamba2_chunk_scan
    def scan(m,x,B,C,dt,cache,**kw):
        if g.mode not in('cap','inj'): return s0(m,x,B,C,dt,cache,**kw)
        T=x.shape[1];j=m.layer_idx;i_=g.sl[j];f=lambda x,B,C,dt,S:chunk(x.view(1,x.shape[1],m.num_heads,m.head_dim),dt,-torch.exp(m.A_log.float()),B.view(1,x.shape[1],m.n_groups,m.ssm_state_size),C.view(1,x.shape[1],m.n_groups,m.ssm_state_size),chunk_size=m.chunk_size,D=None,z=None,return_final_states=True,dt_bias=m.dt_bias,dt_softplus=True,initial_states=S,dt_limit=m.time_step_limit)
        Z=[];S=g.S[j];q=2*m.chunk_size
        for i in range(0,T,q): y,S=torch.utils.checkpoint.checkpoint(f,x[:,i:i+q],B[:,i:i+q],C[:,i:i+q],dt[:,i:i+q],S,use_reentrant=False);Z.append(y)
        y=torch.cat(Z,1)
        if g.mode=='cap': W=Y.split(m,x,B,C,dt);g.W[i_]=(g.S[j][0].float().transpose(-1,-2).cpu(),*(w.float().cpu() for w in W))
        elif bool(g.sg[i_].any()):
            if g.tau==0 and g.gr:
                def h0(gy): g.ac[i_]=torch.einsum('thv,wthv->hw',gy[0].double(),g.D[i_].cuda().double()).cpu()
                y=y+0*x.new_zeros(()).float();y.register_hook(h0);d=None
            else: d=g.D[i_][g.w].cuda()*g.sg[i_].cuda()[None,:,None];y=y+g.tau*d[None]
            if d is not None and y.requires_grad and g.gr:
                def hook(gy): g.ac[i_]=(gy[0].double()*g.D[i_][g.w].cuda()*g.sg[i_].cuda()[None,:,None]).sum((0,2)).cpu()
                y.register_hook(hook)
        return (y+x.view(1,T,m.num_heads,m.head_dim).float()*m.D.float()[:,None]).to(dt.dtype).view(1,T,-1)
    def att(m,q,k,v,mask,scaling=None,dropout=0.,**kw):
        if g.mode not in('cap','inj'): return a0(m,q,k,v,mask,scaling=scaling,dropout=dropout,**kw)
        sc=scaling if scaling is not None else m.scaling;n=k.shape[2];T=q.shape[2];j=torch.arange(n,device=q.device);M=j[None]<=torch.arange(n-T,n,device=q.device)[:,None]
        return torch.cat([torch.utils.checkpoint.checkpoint(Y.sdpa,q[:,:,i:i+256],k,v,M[i:i+256],sc,use_reentrant=False) for i in range(0,T,256)],2).transpose(1,2),None
    mod.mamba2_scan_forward=scan;mod.eager_attention_forward=att
def relayer(model):
    for m in model.modules():
        if type(m).__name__.endswith('DecoderLayer'):
            def mk(f0,j):
                def f(h,**kw):
                    if g.ck is None or not torch.is_grad_enabled(): return f0(h,**kw)
                    def body(h_): kw['cache'].layers[j]=copy.deepcopy(g.ck.layers[j]);return f0(h_,**kw)
                    return torch.utils.checkpoint.checkpoint(body,h,use_reentrant=False)
                return f
            m.forward=mk(m.forward,m.mamba.layer_idx)
g.ck=None
def kl(z0,z):
    o=0.
    for i in range(0,len(z0),256): p,q=(torch.log_softmax(x[i:i+256].cuda().float(),-1) for x in(z0,z));o+=float((p.exp()*(p-q)).sum(-1).double().sum())
    return o
def run(n):
    J=json.load(open(A_+f'E-0191/specs/{n}.json'));model=Y.load(J['model'],torch.float32);patch2(model);relayer(model);T=J['T'];emb=model.get_input_embeddings();keep=float(os.environ.get('KEEP',36));out={};Ln=len(g.M);H=g.M[0].num_heads
    for i,x in enumerate(J['rows']):
        t0=time.time();torch.cuda.reset_peak_memory_stats();lg,c,P=Y.prompt(model,x);gen=torch.tensor(x['gen'][:T],device='cuda');T_=len(gen);g.S={j:s.float() for j,s in g.S.items()};g.W={};e0=emb(gen[None]).detach();on=torch.ones(Ln,H)
        def fwd(w=0,tau=0.,sg=None,grad=False,mode='inj'):
            g.mode,g.w,g.tau,g.sg,g.gr=mode,w,tau,(torch.zeros(Ln,H) if sg is None else sg),grad;cc=copy.deepcopy(c)
            if not grad:
                with torch.no_grad(): z=model(inputs_embeds=e0,past_key_values=cc,use_cache=True).logits[0]
                g.mode=None;return z
            e=e0.clone().requires_grad_(True);g.ac={}
            with Y.keeper(model,keep): z=model(inputs_embeds=e,past_key_values=cc,use_cache=True).logits[0]
            zd=z.detach();k=kl(z0,zd);G=torch.empty_like(zd)
            for a in range(0,T_,256): G[a:a+256]=torch.softmax(zd[a:a+256].float(),-1)-torch.softmax(z0[a:a+256].cuda().float(),-1)
            torch.autograd.grad(z,e,G);g.mode=None;return k,torch.stack([g.ac[l] for l in range(Ln)])
        z0=fwd(mode='cap').float().cpu();g.D={};t1=time.time()
        for a in range(0,Ln,4):
            ls=range(a,min(Ln,a+4));r=read_err(*[torch.cat([g.W[l][k] for l in ls],0 if k==0 else 1).cuda() for k in range(5)])
            for q,l in enumerate(ls): g.D[l]=r[:,:,q*H:(q+1)*H].cpu()
            del r
        del g.W;t2=time.time();F=dict(floor=kl(z0,fwd()));w4=SW.index(4);FI=[]
        def fish(w,tau,ck=True):
            """[draws, layers, heads] sum over t of < d log p_tau(y) / d read, d >, y drawn from p_tau"""
            g.ck=c if ck else None;g.mode,g.w,g.tau,g.sg,g.gr='inj',w,tau,on,True;e=e0.clone().requires_grad_(True);o=[]
            with Y.keeper(model,keep): z=model(inputs_embeds=e,past_key_values=copy.deepcopy(c),use_cache=True).logits[0]
            zd=z.detach()
            for dr in range(ND):
                g.ac={};G=torch.empty_like(zd);gen_=torch.Generator('cuda').manual_seed(7000*i+dr)
                for a in range(0,T_,256): p=torch.softmax(zd[a:a+256].float(),-1);y=torch.multinomial(p,1,generator=gen_);G[a:a+256]=(-p).scatter_add(-1,y,torch.ones_like(p[:,:1]))
                torch.autograd.grad(z,e,G,retain_graph=dr<ND-1);o.append(torch.stack([g.ac[l] for l in range(Ln)]))
            g.mode=g.ck=None;return torch.stack(o)
        for w,b in enumerate(SW): F[f'all|{b}|1']=kl(z0,fwd(w,1.,on))
        t3=time.time()
        if os.environ.get('SCAN'):
            one=torch.zeros(Ln,H);one[tuple(x['top'])]=1;z=fwd(w4,.003,on).float().cpu();F['all|4|0.003']=kl(z0,z);F['lin|4']=kl(z0,z0+(z-z0)/.003);z=fwd(w4,.01,on).float().cpu();F['all|4|0.01']=kl(z0,z);F['lin|4|.01']=kl(z0,z0+(z-z0)/.01);del z
            for nme,m in(('one',one),('rest',on-one),('all',on)):
                for a in(.01,.03,.1,.3,1.):
                    if (nme,a) not in(('all',.01),('all',1.)): F[f'{nme}|4|{a:g}']=kl(z0,fwd(w4,a,m))
        if os.environ.get('PAR') and i==0:
            for tau in(0.,1/3): a,b=fish(w4,tau,True),fish(w4,tau,False);a,b=(v.square().mean(0).sum((0,1)) if v.dim()>3 else v.square().mean(0).sum() for v in(a,b));print('PARITY tau %.2f'%tau,a.tolist(),b.tolist(),'PASS' if bool(((a/b-1).abs()<.01).all()) else 'FAIL',flush=True)
        t4=time.time();FI=[.5*fish(w,1/3).square().mean(0)/T_ for w in range(len(SW))];FI=torch.stack(FI,-1).numpy();G4=sum((1-t)/2*fish(w4,t).square().mean(0) for t in GN)/T_;SP0=(.5*fish(w4,0.).square().mean(0)/T_).numpy();out[f'sp0_{i}']=SP0;out[f'fi_{i}']=FI;out[f'g4_{i}']=G4.numpy();out[f'F_{i}']=json.dumps(F)
        print(x['rid'],'prompt',P,'tokens',T_,'injected a token',{k:float('%.4g'%(v/T_)) for k,v in F.items()},'| Fisher at 1/3 of the path',dict(zip(SW,FI.sum((0,1)).round(5).tolist())),'| same pass, tau 0',dict(zip(SW,SP0.sum((0,1)).round(5).tolist())),'| two nodes, 4 bit %.5f'%float(G4.sum()),f'| replay {t2-t1:.0f} forwards {t3-t2:.0f} scan {t4-t3:.0f} prices {time.time()-t4:.0f} s, peak GB {torch.cuda.max_memory_allocated()/2**30:.1f}',flush=True)
        del c,z0;g.D={};torch.cuda.empty_cache();np.savez_compressed(A_+f'E-0194/b/{n}.jsonl.fih.npz',rids=[q['rid'] for q in J['rows'][:i+1]],**out)
    print('[hy322] DONE',flush=True)
def test():
    torch.manual_seed(0);R=torch.randn;T,H,N,V=30,2,16,32;la=-R(T,H).abs()*.2;u,B,C,W=R(T,H,V),R(T,H,N),R(T,H,N),R(T,H,V);S=R(H,N,V);a=read_err(S,la,u,B,C);b=Y.path_price(S,la,u,B,C,W[None])[0,:,0].sum(-1);d=torch.einsum('wthv,thv->hw',a,W);assert torch.allclose(d,b,atol=1e-3*float(b.abs().max())),(d,b);print('TEST PASS')
if __name__=='__main__': dict(test=test,run=lambda:run(sys.argv[2]))[sys.argv[1]]()
