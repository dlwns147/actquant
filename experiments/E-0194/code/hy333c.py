"""hy333c.py = hy333b.py at 3 bit only, out *.one3.npz (p170: 95.7 % of the cuts into 2 bit start from 3)
hy333b.py = hy333.py with the logits taken 256 tokens at a time (4 rows of whole logits did not fit, r4355)
hy333.py test | run SPEC [PART OF] (container): step 333, arm M* of round i23 (owed 28): MEASURED one-cut KL of every single state head at 4 and 2 bit, on the texts the stored-path price was taken on.
The stored read error of a head and width (hy324.read_err: its own codec recursion on exact inputs) is ADDED to that head's exact read, alone; every layer after it is recomputed, nothing linearised, no label draws: KL(exact || changed) summed over the tokens of the text. FP32 (BF16 has a floor of .0005 a token). Embedding factor put back (emb327).
Layers before the changed one are skipped (their exact output is kept), BS heads of a layer go side by side. Gates on every text: the exact pass is the model on token ids (KL <= 1e-6 a token); a batch row with no error, started at layer 0 and in the middle, gives a floor <= 1e-7 a token
out E-0194/b/SPEC[.pPART].jsonl.one.npz: kl_i [layer, head, 2 widths] (sum over tokens; nan = another part's), T_i"""
import sys,os,json,time,copy,importlib,numpy as np,torch
import hy323p as Y,hy324 as X,emb327
g=Y.g;A_=Y.A_;MW=(3,)
def patch3(model):
    mod=importlib.import_module(type(model).__module__);s0,a0=mod.mamba2_scan_forward,mod.eager_attention_forward;chunk=mod.mamba2_chunk_scan
    def scan(m,x,B,C,dt,cache,**kw):
        if g.mode not in('cap','one'): return s0(m,x,B,C,dt,cache,**kw)
        b,T=x.shape[:2];j=m.layer_idx;i_=g.sl[j];S=g.S[j].expand(b,-1,-1,-1);q=2*m.chunk_size;Z=[]
        for i in range(0,T,q):
            y,S=chunk(x[:,i:i+q].reshape(b,-1,m.num_heads,m.head_dim),dt[:,i:i+q],-torch.exp(m.A_log.float()),B[:,i:i+q].reshape(b,-1,m.n_groups,m.ssm_state_size),C[:,i:i+q].reshape(b,-1,m.n_groups,m.ssm_state_size),chunk_size=m.chunk_size,D=None,z=None,return_final_states=True,dt_bias=m.dt_bias,dt_softplus=True,initial_states=S,dt_limit=m.time_step_limit);Z.append(y)
        y=torch.cat(Z,1)
        if g.mode=='cap': g.W[i_]=(g.S[j][0].float().transpose(-1,-2).cpu(),*(w.float().cpu() for w in Y.split(m,x,B,C,dt)))
        elif i_==g.l:
            for r,(h,w) in enumerate(g.cut):
                if h is not None: y[r,:,h]+=g.D[w,:,h]
        return (y+x.view(b,T,m.num_heads,m.head_dim).float()*m.D.float()[:,None]).to(dt.dtype).view(b,T,-1)
    def att(m,q,k,v,mask,scaling=None,dropout=0.,**kw):
        if g.mode not in('cap','one'): return a0(m,q,k,v,mask,scaling=scaling,dropout=dropout,**kw)
        sc=scaling if scaling is not None else m.scaling;n=k.shape[2];T=q.shape[2];j=torch.arange(n,device=q.device);M=j[None]<=torch.arange(n-T,n,device=q.device)[:,None]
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
    J=json.load(open(A_+f'E-0191/specs/{n}.json'));model=Y.load(J['model'],torch.float32);emb327.fix(model);patch3(model);T=J['T'];emb=model.get_input_embeddings();BS=int(os.environ.get('BS',6));mul=model.model.lm_head_multiplier;g.head=lambda y:model.lm_head(y)*mul;Ln,H=len(g.M),g.M[0].num_heads;out={};O=A_+f'E-0194/b/{n}'+(f'.p{part}' if of>1 else '')+'.jsonl.one3.npz'
    for i,x in enumerate(J['rows']):
        t0=time.time();lg,c,P=Y.prompt(model,x);gen=torch.tensor(x['gen'][:T],device='cuda');T_=len(gen);cp=copy.deepcopy(c)
        with torch.no_grad(): g.z0=model(input_ids=gen[None],past_key_values=cp,use_cache=True).logits[0]
        g.S={j:s.float() for j,s in g.S.items()};g.W={};g.h={};e0=emb(gen[None])
        def fwd(mode,b=1):
            cc=copy.deepcopy(c)
            if b>1: Y.widen(cc,b)
            g.mode=mode
            with torch.no_grad(): z=model.model(inputs_embeds=e0.expand(b,-1,-1),past_key_values=cc,use_cache=True).last_hidden_state
            g.mode=None;return z
        z=fwd('cap');k0=float(klr(z)[0])/T_;print(x['rid'],'exact pass against the model, KL a token %.2e'%k0,flush=True);assert k0<=1e-6,'pass is not the model';g.z0=torch.cat([g.head(z[0,a:a+256]) for a in range(0,T_,256)]).float();del z,cp;torch.cuda.empty_cache()
        for l in(0,Ln//2): g.l=l;g.cut=[(None,0)]*2;f=klr(fwd('one',2))/T_;print('floor from layer',l,f,flush=True);assert f.max()<=1e-7,'floor'
        K=np.full((Ln,H,len(MW)),np.nan);t1=time.time()
        for l in range(part,Ln,of):
            D=X.read_err(*[w.cuda() for w in g.W[l]]);g.D=D[[Y.SW.index(w) for w in MW]];del D;g.l=l;U=[(h,w) for w in range(len(MW)) for h in range(H)]
            for a in range(0,len(U),BS):
                g.cut=U[a:a+BS];k=klr(fwd('one',len(g.cut)))
                for (h,w),q in zip(g.cut,k): K[l,h,w]=q
            print(f'layer {l} max 3 bit {np.nanmax(K[l,:,0]):.3g} | {time.time()-t1:.0f} s, peak GB {torch.cuda.max_memory_allocated()/2**30:.1f}',flush=True)
        out[f'kl_{i}'],out[f'T_{i}']=K,T_;np.savez_compressed(O,rids=[q['rid'] for q in J['rows'][:i+1]],**out);print(x['rid'],'prompt',P,'tokens',T_,'sum over heads, KL a token at 3 bit',(np.nansum(K,(0,1))/T_).round(5).tolist(),f'| {t1-t0:.0f} + {time.time()-t1:.0f} s',flush=True);del c;g.W={};g.h={};torch.cuda.empty_cache()
    print('[hy333] DONE',flush=True)
if __name__=='__main__': run(sys.argv[2],*map(int,sys.argv[3:]))
