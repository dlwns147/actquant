"""tap194a.py = tap194.py with another objective (step 44): H = -sum of log p(own token) over the structural tokens of the answer (meta.mask of specs/s44.json), the break hazard of the required structure. As tap194.py OUT.npz SPEC[,SPEC] SET LO HI [B]: step 9, second form. Effect of a REAL law on every head = sum over t of (dH/dy_t) . (y_law,t - y_exact,t), y = the head's output after its RMSNorm and gate, y_law from the head's own state under that law (its inputs as in the exact run). First order only in what the rest of the model does with the change; saturation and the norm are exact.
Laws (one scan, stacked): F = the 22's own a, -0.05 elsewhere (every head forgets), then the mean write laws of the plans in env LAWS. Saves E [law, text, 24, 32], H per text. tap194.py cpu = check on a small case"""
import sys,os,time,json,numpy as np,torch
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)));import grad194 as G
F=G.F;dev='cuda';LN=['F']+os.environ.get('LAWS','HX1017 DB7 W5S').split();E={};SEEN=set();LAW=None
@torch.no_grad()
def alt(q,k,v,g,be,co):
    """readouts [L,T,n,V] under laws co [3,L,n]"""
    L=co.shape[1];T,n,K=q.shape;r=lambda z:z.repeat(L,*[1]*(z.dim()-1));c=co.reshape(3,L*n);S=torch.zeros(L*n,K,v.shape[-1],device=q.device);P=torch.zeros(L*n,8,K,device=q.device);V=torch.zeros(L*n,8,v.shape[-1],device=q.device);o=torch.empty(T,L*n,v.shape[-1],device=q.device)
    for t in range(T): S,P,V,o[t]=G.step(S,P,V,r(q[t]),r(k[t]),r(v[t]),r(g[t]),r(be[t]),*c)
    return o.reshape(T,L,n,-1).transpose(0,1)
class Tap(torch.autograd.Function):
    """identity; D [L,B,T,32,V] goes through the checkpoint hooks (the node of the first pass is the one that runs backward: an attribute would keep the first pass's empty D)"""
    @staticmethod
    def forward(ctx,y,D,j): ctx.save_for_backward(D);ctx.j=j;return y.view_as(y)
    @staticmethod
    def backward(ctx,g): E[ctx.j]=torch.stack([(g*d).sum(-1) for d in ctx.saved_tensors[0]]);return g,None,None
def fw(self,j,x):
    B,T,_=x.shape;C=self.conv_dim;m=self.in_proj_qkv(x).transpose(1,2);z=self.in_proj_z(x);be=self.in_proj_b(x).float().sigmoid();g=(-self.A_log.float().exp()*F.softplus(self.in_proj_a(x).float()+self.dt_bias)).exp()
    m=F.silu(F.conv1d(m,self.conv1d.weight,None,padding=self.conv1d.kernel_size[0]-1,groups=C)[...,:T]).transpose(1,2);q,k,v=torch.split(m,[self.key_dim,self.key_dim,self.value_dim],-1);rp=self.num_v_heads//self.num_k_heads
    n2=lambda y:G.MQ.l2norm(y.reshape(B,T,-1,self.head_k_dim).float(),dim=-1,eps=1e-6).repeat_interleave(rp,2);f=lambda y:y.transpose(0,1).reshape(T,B*32,*y.shape[3:]).contiguous();A=(f(n2(q)/self.head_k_dim**.5),f(n2(k)),f(v.reshape(B,T,32,-1).float()),f(g),f(be))
    o=G.Scan.apply(*A,torch.zeros(3,B*32,device=x.device));nz=lambda o:self.norm(o.reshape(T,B,32,-1).transpose(0,1).reshape(-1,self.head_v_dim),z.reshape(-1,self.head_v_dim)).reshape(B,T,32,-1);y=nz(o);D=y.new_zeros(1).expand(len(LN),*y.shape)
    if j in SEEN:
        with torch.no_grad(): co=torch.tensor(LAW[:,:,j],dtype=torch.float32,device=x.device)[:,:,None].expand(3,len(LN),B,32).reshape(3,len(LN),B*32);D=torch.stack([(nz(a)-y).detach() for a in alt(*[u.detach() for u in A],co)])
    SEEN.add(j);return self.out_proj(Tap.apply(y,D,j).reshape(B,T,-1))
if __name__=='__main__':
    c=lambda n:np.stack([np.load(G.D+f'E-0191/out/coef/{n}_lin.npz')[x] for x in 'abc']).astype(np.float32);l=c('L22');l[0]=np.where(l[0]<-.01,l[0],-.05);LAW=np.stack([l]+[c(n) for n in LN[1:]],1);G.fw=fw
    out,sp,st,lo,hi=sys.argv[1:6];B=int(sys.argv[6]) if len(sys.argv)>6 else 4;m=G.load();md=m.model;X=G.rows(sp,st)[int(lo):int(hi)];TM=int(os.environ.get('TMAX',0)) or 10**9;md.gradient_checkpointing_enable(gradient_checkpointing_kwargs=dict(use_reentrant=False));md.train();R=[]
    for i in range(0,len(X),B):
        t0=time.time();x=X[i:i+B];b=len(x);q=[(y['prompt_ids'],y['hist'][:min(y['meta']['think'] or len(y['hist']),TM)]) for y in x];T=max(len(u)+len(w) for u,w in q);I=torch.zeros(b,T,dtype=torch.long);M=torch.zeros(b,T-1)
        for r,(u,w) in enumerate(q): I[r,:len(u)+len(w)]=torch.tensor(u+w);M[r,[len(u)-1+i for i in x[r]['meta']['mask']]]=1
        I,M=I.to(dev),M.to(dev);SEEN.clear();E.clear();y=md(inputs_embeds=md.embed_tokens(I[:,:-1]).requires_grad_(),use_cache=False).last_hidden_state;pc=torch.cat([G.ck.checkpoint(G.tail,m,y[:,a:a+512],I[:,1+a:513+a],use_reentrant=False)[1] for a in range(0,T-1,512)],1);H=-(pc*M).sum(1);H.sum().backward();e=torch.stack([E[j] for j in range(24)],3)
        R.append((H.detach().double().cpu().numpy(),e.sum(2).cpu().numpy()));print(i,len(X),'tokens',T,f'{time.time()-t0:.0f} s peak {torch.cuda.max_memory_allocated()/2**30:.0f} GB','sum per law',R[-1][1].sum((2,3)).mean(1).round(2).tolist(),'17.28',R[-1][1][0,:,17,28].round(2).tolist(),flush=True);torch.cuda.reset_peak_memory_stats()
    np.savez(out,laws=LN,H=np.concatenate([r[0] for r in R]),E=np.concatenate([r[1] for r in R],1).astype(np.float32),rid=[x['rid'] for x in X],law=LAW);print('ok')
