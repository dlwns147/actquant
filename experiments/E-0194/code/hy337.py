"""hy337.py run SPEC | test (container): step 337 (round i24, Gemini; owed 28, KV half) = hy333b.py for KV units: MEASURED one-cut KL of every KV unit (attention layer, K | V, KV head) at 4, 3, 2 bit on the texts the prices were taken on.
The unit is coded as the price pass codes it (hy323p.kv_price: groups of 128, rotated by D H, 4 > 3 > 2 from what is stored; a query at place p reads K coded below p // 128 * 128 and V below p - 128), alone, all blocks of the text from its first token; every layer after it recomputed, nothing linearised, no label draws. FP32, embedding factor, gates of hy333b.py; test: on random tensors the coded read equals attention over the coded keys / values query by query
out E-0194/b/SPEC.jsonl.kv1.npz: kl_i [layer, role, KV head, 3 widths] summed over tokens, T_i, P_i"""
import sys,os,json,time,copy,importlib,numpy as np,torch
import hy323p as Y,hy324 as X,emb327
g=Y.g;A_=Y.A_;KW=Y.KW;SEG=Y.SEG
def coded(q,k,v,sc,cut,rot):
    """q [b, Hq, T, D], k, v [b, Hk, N, D] exact; row r reads unit cut[r] = (role, KV head, width index) coded, None = exact"""
    b,Hk,N,D=k.shape;T=q.shape[2];P=N-T;ra=q.shape[1]//Hk;EK,EV=torch.zeros_like(k,dtype=torch.float32),torch.zeros_like(v,dtype=torch.float32)
    for r,c in enumerate(cut):
        if c is None: continue
        o,h,w=c;x=(k,v)[o][r,h:h+1].float();X=rot.f(x,o);n=N//SEG*SEG if o==0 else N;y=None
        for i in range(w+1): y=Y.kcode(X[:,:n],'KV'[o],KW[i]) if y is None else Y.klower(y,'KV'[o],KW[i])
        z=torch.zeros_like(X);z[:,:n]=rot.b(y,o)-x[:,:n];(EK,EV)[o][r,h]=z[0]
    j=torch.arange(N,device=q.device);pl=torch.arange(P,N,device=q.device);O=[];kk,vv,ek,ev=(Y.rep(t.float(),ra) for t in(k,v,EK,EV))
    for a in range(0,T,SEG):
        p=pl[a:a+SEG,None];u=q[:,:,a:a+SEG].float();s=u@kk.transpose(-1,-2)+(u@ek.transpose(-1,-2))*(j[None]<p//SEG*SEG);A=(s*sc).masked_fill(~(j[None]<=p),-torch.inf).softmax(-1);O.append(A@vv+(A*(j[None]<p-SEG))@ev)
    return torch.cat(O,2).to(q.dtype)
def test():
    torch.manual_seed(0);D,P,T,Hk,Hq=16,300,200,2,4;N=P+T;R=torch.randn;q,k,v=R(1,Hq,T,D),R(1,Hk,N,D),R(1,Hk,N,D);rot=Y.Rot('a',0,D,'cpu');cut=[None,(0,1,0),(0,0,2),(1,1,1),(1,0,2)];b=len(cut);e=lambda t:t.expand(b,-1,-1,-1);o=coded(e(q),e(k),e(v),.25,cut,rot)
    for r,c in enumerate(cut):
        for t in(0,83,84,150,199):
            p=P+t;K,V=k.clone(),v.clone()
            if c is not None:
                w,x=c[2],(k,v)[c[0]][0,c[1]:c[1]+1];lim=p//128*128 if c[0]==0 else max(0,p-128);X=rot.f(x,c[0]);n=N//128*128 if c[0]==0 else N;y=Y.kcode(X[:,:n],'KV'[c[0]],4)
                for i in range(w): y=Y.klower(y,'KV'[c[0]],KW[i+1])
                (K,V)[c[0]][0,c[1],:lim]=rot.b(y,c[0])[0,:lim]
            z=Y.sdpa(q[:,:,t:t+1],K[:,:,:p+1],V[:,:,:p+1],None,.25);assert torch.allclose(z[0,:,0],o[r,:,t],atol=2e-5),(r,t,float((z[0,:,0]-o[r,:,t]).abs().max()))
    print('TEST PASS')
def patch3(model):
    mod=importlib.import_module(type(model).__module__);s0,a0=mod.mamba2_scan_forward,mod.eager_attention_forward;chunk=mod.mamba2_chunk_scan
    def scan(m,x,B,C,dt,cache,**kw):
        if g.mode not in('cap','one'): return s0(m,x,B,C,dt,cache,**kw)
        b,T=x.shape[:2];j=m.layer_idx;i_=g.sl[j];S=g.S[j].expand(b,-1,-1,-1);q=2*m.chunk_size;Z=[]
        for i in range(0,T,q):
            y,S=chunk(x[:,i:i+q].reshape(b,-1,m.num_heads,m.head_dim),dt[:,i:i+q],-torch.exp(m.A_log.float()),B[:,i:i+q].reshape(b,-1,m.n_groups,m.ssm_state_size),C[:,i:i+q].reshape(b,-1,m.n_groups,m.ssm_state_size),chunk_size=m.chunk_size,D=None,z=None,return_final_states=True,dt_bias=m.dt_bias,dt_softplus=True,initial_states=S,dt_limit=m.time_step_limit);Z.append(y)
        y=torch.cat(Z,1)
        if g.mode=='cap': g.W[i_]=(g.S[j][0].float().transpose(-1,-2).cpu(),*(w.float().cpu() for w in Y.split(m,x,B,C,dt)))
        return (y+x.view(b,T,m.num_heads,m.head_dim).float()*m.D.float()[:,None]).to(dt.dtype).view(b,T,-1)
    def att(m,q,k,v,mask,scaling=None,dropout=0.,**kw):
        if g.mode not in('cap','one'): return a0(m,q,k,v,mask,scaling=scaling,dropout=dropout,**kw)
        sc=scaling if scaling is not None else m.scaling
        if g.mode=='one' and g.al[m.layer_idx]==g.l: return coded(q,k,v,sc,g.cut,g.rot).transpose(1,2),None
        n=k.shape[2];T=q.shape[2];j=torch.arange(n,device=q.device);M=j[None]<=torch.arange(n-T,n,device=q.device)[:,None]
        return torch.cat([Y.sdpa(q[:,:,i:i+256],k,v,M[i:i+256],sc) for i in range(0,T,256)],2).transpose(1,2),None
    mod.mamba2_scan_forward=scan;mod.eager_attention_forward=att
    for i,L in enumerate(model.model.layers):
        def f(h,*a,_i=i,_f=L.forward,**k):
            if g.mode=='cap': g.h[_i]=h
            if g.mode=='one':
                if _i<g.l: return (h,)
                if _i==g.l: h=g.h[_i].expand(h.shape[0],-1,-1)
            return _f(h,*a,**k)
        L.forward=f
def klr(z):
    """last hidden [b, T, D] -> KL to g.z0 a row"""
    o=torch.zeros(len(z),dtype=torch.float64,device=z.device)
    for i in range(0,z.shape[1],256): y=g.head(z[:,i:i+256]).float();p=torch.log_softmax(g.z0[i:i+256].float(),-1);o+=(p.exp()*(p-torch.log_softmax(y,-1))).sum(-1).double().sum(-1)
    return o.cpu().numpy()
def run(n,part=0,of=1):
    J=json.load(open(A_+f'E-0191/specs/{n}.json'));model=Y.load(J['model'],torch.float32);emb327.fix(model);patch3(model);T=J['T'];emb=model.get_input_embeddings();BS=int(os.environ.get('BS',6));mul=model.model.lm_head_multiplier;g.head=lambda y:model.lm_head(y)*mul;Ln,H=len(g.M),g.M[0].num_heads;out={};O=A_+f'E-0194/b/{n}'+(f'.p{part}' if of>1 else '')+'.jsonl.kv1.npz'
    for i,x in enumerate(J['rows']):
        t0=time.time();lg,c,P=Y.prompt(model,x);gen=torch.tensor(x['gen'][:T],device='cuda');T_=len(gen);cp=copy.deepcopy(c)
        with torch.no_grad(): g.z0=model(input_ids=gen[None],past_key_values=cp,use_cache=True).logits[0]
        g.S={j:s.float() for j,s in g.S.items()};g.h={};g.W={};e0=emb(gen[None])
        def fwd(mode,b=1):
            cc=copy.deepcopy(c)
            if b>1: Y.widen(cc,b)
            g.mode=mode
            with torch.no_grad(): z=model.model(inputs_embeds=e0.expand(b,-1,-1),past_key_values=cc,use_cache=True).last_hidden_state
            g.mode=None;return z
        z=fwd('cap');k0=float(klr(z)[0])/T_;print(x['rid'],'exact pass against the model, KL a token %.2e'%k0,flush=True);assert k0<=1e-6,'pass is not the model';g.z0=torch.cat([g.head(z[0,a:a+256]) for a in range(0,T_,256)]).float();del z,cp;torch.cuda.empty_cache()
        Na,Hk=len(g.A),c.layers[g.A[0].layer_idx].keys.shape[1];Dk=c.layers[g.A[0].layer_idx].keys.shape[3];g.W={}
        for l in(0,Na//2): g.l=l;g.rot=Y.Rot(g.group,l,Dk,'cuda');g.cut=[None]*2;f=klr(fwd('one',2))/T_;print('floor from layer',l,f,flush=True);assert f.max()<=1e-7,'floor'
        K=np.full((Na,2,Hk,3),np.nan);t1=time.time()
        for l in range(Na):
            g.l=l;g.rot=Y.Rot(g.group,l,Dk,'cuda');U=[(o,h,w) for w in range(3) for o in(0,1) for h in range(Hk)]
            for a in range(0,len(U),BS):
                g.cut=U[a:a+BS];k=klr(fwd('one',len(g.cut)))
                for c_,q in zip(g.cut,k): K[(l,*c_)]=q
            print(f'layer {l} max 4 3 2 bit',np.nanmax(K[l],(0,1)).round(4).tolist(),f'| {time.time()-t1:.0f} s, peak GB {torch.cuda.max_memory_allocated()/2**30:.1f}',flush=True)
        out[f'kl_{i}'],out[f'T_{i}'],out[f'P_{i}']=K,T_,P;np.savez_compressed(O,rids=[q['rid'] for q in J['rows'][:i+1]],**out);print(x['rid'],'prompt',P,'tokens',T_,'sum over units, KL a token at 4 3 2 bit',(K.sum((0,1,2))/T_).round(5).tolist(),f'| {t1-t0:.0f} + {time.time()-t1:.0f} s',flush=True);del c;g.h={};torch.cuda.empty_cache()
    print('[hy337] DONE',flush=True)
if __name__=='__main__': test() if sys.argv[1]=='test' else run(sys.argv[2])
