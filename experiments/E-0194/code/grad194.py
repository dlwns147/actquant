"""grad194.py: step 9. First-order effect of every head's mean write law on the close hazard of a forced text. Whole model, all tokens, all paths; exact fp32 states, fp32 weights, fp KV.
S' = g(S - be k k'S) + be k v' + a M0 + b (A - M0) + c E (lin191.py; M0 = content older than the queue of 8 writes, A = M0 after the kernel, E = the write leaving the queue); a, b, c per head and text.
Objectives per text: H = log sum over thinking tokens of p(</think>), N = sum of log p(own token). Saves d/d(a, b, c) [text, 2, 3, 24, 32] at the reference law (LAW at SCALE; default 0).
usage: grad194.py OUT.npz SPEC[,SPEC] SET LO HI [B] | grad194.py test SPEC SET. env LAW, SCALE, TMAX. Backward of a layer = segments of 64 tokens recomputed from stored states (autograd inside a segment). As in the engine the token's own readout comes before the law."""
import sys,os,json,time,types,numpy as np,torch,torch.nn.functional as F,torch.utils.checkpoint as ck
from transformers import AutoModelForCausalLM
import transformers.models.qwen3_5.modeling_qwen3_5 as MQ
D='/SSD/actquant_rloop/';CL=248069;SG=64;dev='cuda';torch.backends.cuda.matmul.allow_tf32=False;CO=[None]*24;TM=int(os.environ.get('TMAX',0))
def step(S,P,V,q,k,v,g,be,a,b,c):
    e=lambda z:z[:,None];kP=(P@k[...,None])[...,0];kS=(k[:,None]@S)[:,0];t=kS-(kP[:,None]@V)[:,0];s=a-b+b*g;Ph=g[:,None,None]*(P-(be[:,None]*kP)[...,None]*k[:,None])
    w=e(be)*(v-e(g)*kS);o=e(g)*(q[:,None]@S)[:,0]+(q*k).sum(1,keepdim=True)*w;L=torch.cat([k[:,None],P,k[:,None],Ph[:,:1]],1);R=torch.cat([w[:,None],-s[:,None,None]*V,(-e(b*g*be)*t)[:,None],c[:,None,None]*V[:,:1]],1)
    S=torch.baddbmm((g+s)[:,None,None]*S,L.transpose(1,2),R);return S,torch.cat([Ph[:,1:],(e(be)*k)[:,None]],1),torch.cat([V[:,1:],v[:,None]],1),o
def zero(X,sv,do):
    """adjoint of the scan at a = b = c = 0 written out (no autograd): L = dJ/dS after the write; d/da = <L, M0>, d/db = <L, A - M0>, d/dc = <L, E>"""
    q,k,v,g,be,_=X;T=len(do);dq,dk,dv=(torch.empty_like(z) for z in(q,k,v));dg,db=torch.empty_like(g),torch.empty_like(be);co=torch.zeros_like(X[5]);L=torch.zeros_like(sv[0][0]);e=lambda z:z[...,None];vm=lambda y,M:(y[:,None]@M)[:,0];mv=lambda M,y:(M@y[...,None])[...,0]
    for i in range(len(sv[0])-1,-1,-1):
        a,b=i*SG,min(T,(i+1)*SG);S,P,V=(z[i] for z in sv);st=[]
        for t in range(a,b):
            kS=vm(k[t],S);r=v[t]-e(g[t])*kS;w=e(be[t])*r;kP=mv(P,k[t]);st.append((S,P,V,kS,r,w,kP));S=torch.baddbmm(e(e(g[t]))*S,e(k[t]),w[:,None]);Ph=e(e(g[t]))*(P-(e(be[t])*kP)[...,None]*k[t][:,None]);P=torch.cat([Ph[:,1:],e(be[t])[...,None]*k[t][:,None]],1);V=torch.cat([V[:,1:],v[t][:,None]],1)
        for t in range(b-1,a-1,-1):
            S1,(S,P,V,kS,r,w,kP)=S,st.pop();gt,bt=g[t],be[t];LS=(L*S).sum((1,2));LV=L@V.transpose(1,2);LP=(LV.transpose(1,2)*P).sum((1,2));m0=LS-LP;kL=vm(k[t],L);t0=kS-(kP[:,None]@V)[:,0]
            co[0]+=m0;co[1]+=gt*(m0-bt*(kL*t0).sum(1))-m0;co[2]+=gt*((P[:,0]*LV[...,0]).sum(1)-bt*kP[:,0]*(kL*V[:,0]).sum(1))
            dq[t]=mv(S1,do[t]);L=torch.baddbmm(L,e(q[t]),do[t][:,None]);D=vm(k[t],L);c=-e(bt*gt)*D;dk[t]=mv(L,w)+mv(S,c);dv[t]=e(bt)*D;db[t]=(r*D).sum(1);dg[t]=(L*S).sum((1,2))-bt*(kS*D).sum(1);L=torch.baddbmm(e(e(gt))*L,e(k[t]),c[:,None]);S=S
    return dq,dk,dv,dg,db,co
class Scan(torch.autograd.Function):
    @staticmethod
    def forward(ctx,q,k,v,g,be,co):
        T,n,K=q.shape;S=torch.zeros(n,K,v.shape[-1],device=q.device);P=torch.zeros(n,8,K,device=q.device);V=torch.zeros(n,8,v.shape[-1],device=q.device);o=torch.empty_like(v);m=-(-T//SG);sv=[torch.empty(m,*y.shape,device=q.device) for y in(S,P,V)]
        for t in range(T):
            if t%SG==0:
                for y,x in zip(sv,(S,P,V)): y[t//SG]=x
            S,P,V,o[t]=step(S,P,V,q[t],k[t],v[t],g[t],be[t],*co)
        ctx.save_for_backward(q,k,v,g,be,co,*sv);return o  # stored through the hooks, so that the first pass of a checkpointed layer keeps nothing
    @staticmethod
    def backward(ctx,do):
        X=ctx.saved_tensors;sv=X[6:];X=X[:6];T=len(do);G=[torch.zeros_like(x) for x in X];ad=None
        if not X[5].any() and not os.environ.get('SLOW'): return zero(X,sv,do)
        for i in range(len(sv[0])-1,-1,-1):
            r=slice(i*SG,min(T,(i+1)*SG))
            with torch.enable_grad():
                x=[y[r].detach().requires_grad_() for y in X[:5]];co=X[5].detach().requires_grad_();st=[y.detach().requires_grad_() for y in(z[i] for z in sv)];S,P,V=st;o=[];ub=[y.unbind(0) for y in x];cu=co.unbind(0)
                for t in range(len(x[0])): S,P,V,y=step(S,P,V,*[u[t] for u in ub],*cu);o.append(y)
                o=torch.stack(o);ou=[o]+([S,P,V] if ad else []);gr=torch.autograd.grad(ou,x+[co]+st,[do[r]]+(list(ad) if ad else []))
            for j in range(5): G[j][r]=gr[j]
            G[5]+=gr[5];ad=gr[6:]
        return tuple(G)
def fw(self,j,x):
    B,T,_=x.shape;C=self.conv_dim;m=self.in_proj_qkv(x).transpose(1,2);z=self.in_proj_z(x);be=self.in_proj_b(x).float().sigmoid();g=(-self.A_log.float().exp()*F.softplus(self.in_proj_a(x).float()+self.dt_bias)).exp()
    m=F.silu(F.conv1d(m,self.conv1d.weight,None,padding=self.conv1d.kernel_size[0]-1,groups=C)[...,:T]).transpose(1,2);q,k,v=torch.split(m,[self.key_dim,self.key_dim,self.value_dim],-1);rp=self.num_v_heads//self.num_k_heads
    n2=lambda y:MQ.l2norm(y.reshape(B,T,-1,self.head_k_dim).float(),dim=-1,eps=1e-6).repeat_interleave(rp,2);f=lambda y:y.transpose(0,1).reshape(T,B*32,*y.shape[3:]).contiguous()
    o=Scan.apply(f(n2(q)/self.head_k_dim**.5),f(n2(k)),f(v.reshape(B,T,32,-1).float()),f(g),f(be),CO[j].reshape(3,B*32));o=o.reshape(T,B,32,-1).transpose(0,1)
    return self.out_proj(self.norm(o.reshape(-1,self.head_v_dim),z.reshape(-1,self.head_v_dim)).reshape(B,T,-1))
def satt(q,K,V,t0,sc):
    n=q.shape[2];M=torch.ones(n,K.shape[2],dtype=torch.bool,device=q.device).tril(t0);return torch.softmax((q@K.transpose(2,3)*sc).masked_fill(~M,-torch.inf),-1)@V
class Att(torch.autograd.Function):
    @staticmethod
    def ch(q): B,H,T,d=q.shape;w=max(16,2**27//(B*H*T));return [(i,min(T,i+w)) for i in range(0,T,w)]
    @staticmethod
    def forward(ctx,q,k,v,sc):
        ctx.save_for_backward(q,k,v);ctx.sc=sc;r=q.shape[1]//k.shape[1];f=lambda x,e:x[:,:,:e].repeat_interleave(r,1);return torch.cat([satt(q[:,:,i:e],f(k,e),f(v,e),i,sc) for i,e in Att.ch(q)],2)
    @staticmethod
    def backward(ctx,do):
        q,k,v=ctx.saved_tensors;r=q.shape[1]//k.shape[1];dq,dk,dv=(torch.zeros_like(z) for z in(q,k,v))
        for i,e in Att.ch(q):
            with torch.enable_grad(): x=[q[:,:,i:e].detach().requires_grad_(),k[:,:,:e].detach().requires_grad_(),v[:,:,:e].detach().requires_grad_()];o=satt(x[0],x[1].repeat_interleave(r,1),x[2].repeat_interleave(r,1),i,ctx.sc);gr=torch.autograd.grad(o,x,do[:,:,i:e])
            dq[:,:,i:e]=gr[0];dk[:,:,:e]+=gr[1];dv[:,:,:e]+=gr[2]
        return dq,dk,dv,None
def att(mod,q,k,v,mask,dropout=0.,scaling=None,**kw):
    """causal attention in chunks of queries (fp32 has no low-memory kernel); right-padded batches need no mask. One function, so that a checkpointed layer keeps nothing of it"""
    return Att.apply(q,k,v,scaling or q.shape[-1]**-.5).transpose(1,2).contiguous(),None
def load():
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS as AF
    if os.environ.get('SATT','1')=='1': AF['sdpa']=att
    m=AutoModelForCausalLM.from_pretrained(D+'models/q35_4b_w4awqclipstd_bf16',dtype=torch.float32,device_map=dev,attn_implementation='sdpa').eval();j=0
    for i,l in enumerate(m.model.layers):
        if m.model.config.layer_types[i]=='linear_attention': l.linear_attn._o=l.linear_attn.forward;l.linear_attn.forward=types.MethodType(lambda self,hidden_states,*a,_j=j,**k:fw(self,_j,hidden_states),l.linear_attn);j+=1
    assert j==24;[p.requires_grad_(False) for p in m.parameters()];return m
def tail(m,h,y):
    l=torch.log_softmax(m.lm_head(h).float(),-1);return l[...,CL].clone(),l.gather(-1,y[...,None])[...,0]
def run(m,X,co,grad=True,ob='H'):
    """X rows; co [3,24,32] numpy or [B,3,24,32]; returns H, N [B], grads [B,2,3,24,32]"""
    B=len(X);co=torch.tensor(np.broadcast_to(co,(B,3,24,32)).copy(),dtype=torch.float32,device=dev)
    for j in range(24): CO[j]=co[:,:,j].transpose(0,1).contiguous().requires_grad_(grad)
    q=[(x['prompt_ids'],x['hist'][:min(x['meta']['think'] or len(x['hist']),TM or 10**9)]) for x in X];T=max(len(a)+len(b) for a,b in q);I=torch.zeros(B,T,dtype=torch.long);M=torch.zeros(B,T-1)
    for i,(a,b) in enumerate(q): I[i,:len(a)+len(b)]=torch.tensor(a+b);M[i,len(a)-1:len(a)+len(b)-1]=1
    I=I.to(dev);M=M.to(dev);md=m.model
    with torch.set_grad_enabled(grad):
        h=md.embed_tokens(I[:,:-1])
        if grad: h.requires_grad_();m.gradient_checkpointing_enable(gradient_checkpointing_kwargs=dict(use_reentrant=False));m.train()
        else: m.eval()
        h=md(inputs_embeds=h,use_cache=False).last_hidden_state;w=max(64,4096//B);r=[(ck.checkpoint(tail,m,h[:,i:i+w],I[:,1+i:1+i+w],use_reentrant=False) if grad else tail(m,h[:,i:i+w],I[:,1+i:1+i+w])) for i in range(0,T-1,w)]
        pc,ow=(torch.cat([z[u] for z in r],1) for u in(0,1));H=torch.logsumexp(pc.masked_fill(M==0,-1e9),1);N=(ow*M).sum(1);out=[H.detach().double().cpu().numpy(),N.detach().double().cpu().numpy()]
        if not grad: return *out,None
        gr=torch.autograd.grad((H if ob=='H' else N).sum(),CO);gr=torch.stack(gr,2).transpose(0,1).cpu().numpy()
    del h,r,pc,ow,H,N
    if ob=='H' and 'N' in os.environ.get('OBJ','H'): return *out,np.stack([gr,run(m,X,co.cpu().numpy(),True,'N')[2][:,1]],1)
    return *out,np.stack([gr,gr*0] if ob=='H' else [gr*0,gr],1)
def rows(S,st): R=[x for s in S.split(',') for x in json.load(open(D+f'E-0191/specs/{s}.json'))['rows'] if st=='-' or x['meta'].get('set')==st];return sorted(R,key=lambda x:len(x['prompt_ids'])+len(x['hist']))
def cpu():
    global dev;dev='cpu';torch.manual_seed(0);torch.set_default_dtype(torch.float64);T,n,K=150,5,12;R=torch.randn;U=torch.rand;k=R(T,n,K);k=k/k.norm(dim=-1,keepdim=True);x=[R(T,n,K),k,R(T,n,K),.85+.15*U(T,n),U(T,n),torch.zeros(3,n)];do=R(T,n,K);o=[]
    for z in('','1'):
        os.environ['SLOW']=z;y=[u.clone().requires_grad_() for u in x];o.append(torch.autograd.grad(Scan.apply(*y),y,do))
    for n_,u,w in zip(('q','k','v','g','be','abc'),*o): print('hand adjoint against autograd',n_,float((u-w).abs().max()/w.abs().max()));assert (u-w).abs().max()<1e-9*w.abs().max()
    q,k,v=(R(2,h,70,8).requires_grad_() for h in(4,2,2));d=R(2,4,70,8);y=Att.apply(q,k,v,.3);f=lambda z:z.repeat_interleave(2,1);y2=F.scaled_dot_product_attention(q,f(k),f(v),is_causal=True,scale=.3);e=max(float((a-b).abs().max()) for a,b in zip((y,*torch.autograd.grad(y,(q,k,v),d)),(y2,*torch.autograd.grad(y2,(q,k,v),d))));print('attention against torch',e);assert e<1e-9
if __name__=='__main__':
    if sys.argv[1]=='cpu': cpu();sys.exit()
    m=load();z0=np.zeros((3,24,32),np.float32)
    if sys.argv[1]=='test':
        TM=TM or 500;X=rows(*sys.argv[2:4])[:2];H,N,G=run(m,X,z0);t0=time.time();print('H',H,'N',N,'peak GB',torch.cuda.max_memory_allocated()/2**30)
        S=[(l.linear_attn.forward,l.linear_attn) for l in m.model.layers if hasattr(l,'linear_attn') and l.linear_attn is not None and hasattr(l.linear_attn,'_o')]
        for f,q in S: q.forward=q._o
        Ho,No,_=run(m,X,z0,False);print('stock model: H',Ho,'N',No)
        for f,q in S: q.forward=f
        o=np.argsort(-abs(G[:,0]).sum(0).ravel());T=[(0,17,28),(0,10,12)]+[tuple(int(v) for v in np.unravel_index(i,(3,24,32))) for i in o[[0,1,5]]]
        for c in T:
            for e in(.004,.016):
                r=[]
                for s in(1,-1): z=z0.copy();z[c]=s*e;h,n,_=run(m,X,z,False);r.append((h,n))
                print('abc'[c[0]],c[1:],'step',e,'finite difference H',((r[0][0]-r[1][0])/2/e).round(4),'gradient',G[(slice(None),0,*c)].round(4),'| N',((r[0][1]-r[1][1])/2/e).round(3),G[(slice(None),1,*c)].round(3),flush=True)
        sys.exit()
    out,sp,st,lo,hi=sys.argv[1:6];B=int(sys.argv[6]) if len(sys.argv)>6 else 8;X=rows(sp,st)[int(lo):int(hi)];L=os.environ.get('LAW');z=z0
    if L: y=np.load(D+f'E-0191/out/coef/{L}_lin.npz');z=np.stack([y[n] for n in 'abc']).astype(np.float32)*float(os.environ.get('SCALE',1))
    A=[]
    for i in range(0,len(X),B): t=time.time();A.append(run(m,X[i:i+B],z));print(i,len(X),'tokens',len(X[min(i+B,len(X))-1]['hist']),f'{time.time()-t:.0f} s peak {torch.cuda.max_memory_allocated()/2**30:.0f} GB','H',A[-1][0].round(2).tolist(),flush=True)
    np.savez(out,H=np.concatenate([a[0] for a in A]),N=np.concatenate([a[1] for a in A]),G=np.concatenate([a[2] for a in A]).astype(np.float32),rid=[x['rid'] for x in X],ref=z);print('ok')
