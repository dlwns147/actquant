"""hyb322e.py SPEC = hyb322c.py with a CODEC name a arm, [bits, P, name] (review 1231-0345 D2, D3: at 3 and 2 bit rounding seldom does not help on Mamba-2, so is it the representation?), about equal bytes:
  rc    the present one: row scale x column scale (N + V fp16 = 416 B at 128 x 80; 2 bit: a row scale per 40 values)
  cm    min / max a column over the N = 128 rows the read sums over (2 fp16 a column = 320 B)
  rcH, cmH  the same after a rotation of the N axis, D H (fixed random signs, Hadamard), undone at the read; exact for a state with one decay a head, where B and C may be rotated instead of the state
  rcHH  rc after rotating N and, in blocks of 16, V
hyb322c.py SPEC (= hyb322.py, prompt read once and the cache widened) (container aqrl_e187; transformers step path): step 322 b, state codec on a hybrid of another family (Mamba-2: nemotron_h, falcon_h1, granitemoehybrid), given text, uncompressed weights and KV
SPEC.json {model: DIR, arms: [[bits, P], ..], rows: [{rid, prompt_ids, gen}], T}. One text at a time; the batch = the arms (row 0 exact); every arm reads the same tokens. Prompt exact, then the state is encoded once (fold arms and every-write arms alike)
STORE  matrix part M coded, 8 writes beside it as (u = dt x, B, log decay) with u, B in FP8 (largest value / 448 a vector), decay in fp32; a read = decayed M + the writes, the present write exact
  P = 1  = PW as in the baselines: queue always 8 deep, the oldest write goes into M and M is coded again at EVERY write
  P = 9  = fill: eight writes wait, the ninth folds all: M coded once in 9 writes. Same bytes
CODEC  our state codec without its GDN parts (no RSR basis, no dither, no write correction): scale a row (axis N, the axis the read sums over) = fp16 sqrt mean |x| (2 bit: a group of about 32: 40 where the head dim is 80), column scale fp16 refitted once, nearest; 2 bit levels -3 -1 1 3
OUT b/SPEC.jsonl.kl.npz: kl [text, arm, token] = KL(exact || arm), nll, top1 agreement; ref = KL(whole forward || exact row) of 256 tokens = check of this path. LAST LINE '[hyb322] DONE'
test = CPU check of codec shapes, of P = 1 / 9 against a plain slow replay, of 16 bit = exact"""
import json,math,os,sys,time,numpy as np,torch
A_='/SSD/actquant_rloop/';hf=lambda x:x.clamp(-65504,65504).half().float();dv=lambda a,b:torch.where(b!=0,a/torch.where(b!=0,b,1.),0.)
def fp8(x):
    s=x.abs().amax(-1,keepdim=True).float()/448;return (dv(x.float(),s).clamp(-448,448).to(torch.float8_e4m3fn).float())*s
def codec(x,b):
    """x [.., N (read axis = rows), V] fp32 -> decoded"""
    if b>=16: return x
    two=b==2;N,V=x.shape[-2:];gr=V//round(V/32);assert V%gr==0;qm=3. if two else float(2**(b-1)-1);y=x.unflatten(-1,(-1,gr)) if two else x[...,None,:];r=hf(y.abs().mean(-1).clamp_min(1e-20).sqrt());r=r.repeat_interleave(gr,-1) if two else r;y0=dv(x,r)
    en=(lambda y:torch.where(y>=0,1.,-1.)*torch.where(y.abs()>=2,3.,1.)) if two else (lambda y:torch.round(y).clamp(-qm,qm))
    c=hf(y0.abs().amax(-2,keepdim=True)/qm);v=r*en(dv(y0,c));den=(v*v).sum(-2,keepdim=True);c=hf(torch.where(den>0,(v*x).sum(-2,keepdim=True)/den.clamp_min(1e-30),c));return r*c*en(dv(y0,c))
def _h(n):
    H=torch.ones(1,1)
    while len(H)<n: H=torch.cat([torch.cat([H,H],1),torch.cat([H,-H],1)],0)
    assert len(H)==n;return torch.where(torch.rand(n,generator=torch.Generator().manual_seed(n))<.5,-1.,1.)[:,None]*H/n**.5     # x -> H.T x along the axis
_R={}
def rot(n,dev):
    if n not in _R: _R[n]=_h(n).to(dev)
    return _R[n]
def cm(x,b):
    lo,hi=hf(x.amin(-2,keepdim=True)),x.amax(-2,keepdim=True);d=hf(((hi-lo)/(2**b-1)).clamp_min(1e-7));return ((x-lo)/d).round().clamp(0,2**b-1)*d+lo
def code(x,b,k):
    if b>=16: return x
    if 'H' in k: x=rot(x.shape[-2],x.device).T@x
    if k=='rcHH': x=(x.unflatten(-1,(-1,16))@rot(16,x.device)).flatten(-2)
    y=cm(x,b) if k[:2]=='cm' else codec(x,b)
    if k=='rcHH': y=(y.unflatten(-1,(-1,16))@rot(16,x.device).T).flatten(-2)
    return rot(x.shape[-2],x.device)@y if 'H' in k else y
class Store:
    """state of one layer, [arms, H, N, V]; S = what the next read decays, M and ring only for P = 1"""
    def __init__(s,S,arms):
        s.arms=arms;s.S=S.clone();s.g={}
        for i,(b,P,k) in enumerate(arms):
            if b<16: s.g.setdefault((b,P,k),[]).append(i)
        s.g={k:torch.tensor(v,device=S.device) for k,v in s.g.items()};s.p1={}
        for (b,P,k),i in s.g.items():
            s.S[i]=code(S[i],b,k)
            if P==1: s.p1[b,P,k]=dict(M=s.S[i].clone(),q=[])
        s.n=0
    def write(s,la,u,B):
        """la [arms, H] log decay, u [arms, H, V], B [arms, H, N] -> state read by this token (its own write exact)"""
        D=s.S*la.exp()[...,None,None];R=D+B[...,:,None]*u[...,None,:];U,Bq=fp8(u),fp8(B);s.S=D+Bq[...,:,None]*U[...,None,:];s.n+=1
        for (b,P,k),i in s.g.items():
            if P==1:
                t=s.p1[b,P,k];t['q'].append((la[i],U[i],Bq[i]))
                if len(t['q'])>8:
                    l,u0,b0=t['q'].pop(0);X=t['M']*l.exp()[...,None,None]+b0[...,:,None]*u0[...,None,:];M=code(X,b,k);s.S[i]+=(M-X)*sum(q[0] for q in t['q']).exp()[...,None,None];t['M']=M
            elif s.n%P==0: s.S[i]=code(s.S[i],b,k)
        for i,(b,P,k) in enumerate(s.arms):
            if b>=16: s.S[i]=R[i]
        return R
def widen(c,k):
    f=lambda z:z.repeat_interleave(k,0) if torch.is_tensor(z) and z.dim()>1 and z.shape[0]==1 else z
    for l in c.layers:
        for a,z in list(vars(l).items()):
            if torch.is_tensor(z): setattr(l,a,f(z))
            elif isinstance(z,list): setattr(l,a,[f(y) for y in z])
            elif isinstance(z,dict): setattr(l,a,{q:f(y) for q,y in z.items()})
            if a=='max_batch_size': setattr(l,a,k)
CTX=dict(on=False,st={},arms=None)
def patch(mod):
    orig=mod.mamba2_scan_forward
    def scan(m,x,B,C,dt,cache,**kw):
        if not(CTX['on'] and x.shape[1]==1): return orig(m,x,B,C,dt,cache,**kw)
        b=x.shape[0];H,V,N,Gr=m.num_heads,m.head_dim,m.ssm_state_size,m.n_groups;j=m.layer_idx;ex=lambda z:z.view(b,Gr,N).float().repeat_interleave(H//Gr,1)
        if j not in CTX['st']: CTX['st'][j]=Store(cache.get_recurrent_state(j,state_idx=0).float().transpose(-1,-2),CTX['arms'])
        x=x.view(b,H,V).float();d=torch.nn.functional.softplus(dt[:,0].float()+m.dt_bias.float());la=-d*torch.exp(m.A_log.float());S=CTX['st'][j].write(la,d[...,None]*x,ex(B));y=(ex(C)[...,:,None]*S).sum(-2)+x*m.D.float()[:,None]
        return y.to(dt.dtype).view(b,1,-1)
    mod.mamba2_scan_forward=scan
def test():
    torch.manual_seed(0);A,H,N,V=6,3,128,64;arms=[(16,1,'rc'),(4,1,'rcH'),(4,9,'cmH'),(2,9,'cm'),(2,1,'rcHH'),(8,9,'rc')];S=torch.randn(1,H,N,V).expand(A,-1,-1,-1);s=Store(S,arms);R=torch.randn;L=[(-.2*R(1,H).abs().expand(A,H),R(1,H,V).expand(A,-1,-1),R(1,H,N).expand(A,-1,-1)) for _ in range(40)];got=[s.write(*w) for w in L]
    o=lambda a,b:b[...,:,None]*a[...,None,:];e=S[0].clone()
    for i,(b,P,k) in enumerate(arms):
        M=code(S[0],b,k);q=[]
        for t,(l,u,B) in enumerate(L):
            l,u,B=l[0],u[0],B[0];X=M
            for l1,u1,b1 in q: X=X*l1.exp()[:,None,None]+o(u1,b1)
            r=X*l.exp()[:,None,None]+o(u,B);assert torch.allclose(got[t][i],r,atol=2e-4),(b,P,t,float((got[t][i]-r).abs().max()));q.append((l,fp8(u) if b<16 else u,fp8(B) if b<16 else B))
            if b>=16 or P==1 and len(q)>8: l1,u1,b1=q.pop(0);M=code(M*l1.exp()[:,None,None]+o(u1,b1),b,k)
            elif P==9 and len(q)==9:
                for l1,u1,b1 in q: M=M*l1.exp()[:,None,None]+o(u1,b1)
                M=code(M,b,k);q=[]
        x=got[-1];print(arms[i],'error of the last read %.4f'%float((x[i]-x[0]).norm()/x[0].norm()))
    x=torch.randn(2,3,128,80);assert torch.allclose(code(x,14,'rcH'),x,atol=2e-3) and torch.allclose(code(x,14,'rcHH'),x,atol=2e-3) and torch.allclose(code(x,14,'cmH'),x,atol=2e-2);print('TEST PASS')
@torch.no_grad()
def main(n):
    import importlib;from transformers import AutoModelForCausalLM,AutoConfig
    J=json.load(open(A_+f'E-0191/specs/{n}.json'));arms=[tuple(a) for a in J['arms']];assert arms[0][0]==16;T=J['T'];t0=time.time();mt=AutoConfig.from_pretrained(J['model']).model_type;model=AutoModelForCausalLM.from_pretrained(J['model'],dtype=torch.bfloat16,device_map='cuda',use_kernels=False).eval();patch(importlib.import_module(f'transformers.models.{mt}.modeling_{mt}'));na=len(arms);out={k:np.full((len(J['rows']),na,T),np.nan,np.float32) for k in('kl','nll','top')};ref=np.full((len(J['rows']),256),np.nan)
    print(mt,'loaded',round(time.time()-t0),'s',flush=True)
    for r,x in enumerate(J['rows']):
        CTX.update(on=False,st={},arms=arms);p=torch.tensor([x['prompt_ids']],device='cuda');g=torch.tensor(x['gen'][:T],device='cuda');t1=time.time();o=model(input_ids=p,use_cache=True,logits_to_keep=1);c=o.past_key_values;widen(c,na);full=model(input_ids=torch.cat([p,g[None,:255]],1),use_cache=False,logits_to_keep=256).logits[0].float().log_softmax(-1);lg=o.logits[:,-1].float().expand(na,-1);CTX['on']=True
        for t in range(len(g)):
            l=lg.log_softmax(-1);q=l[:1];out['kl'][r,:,t]=(q.exp()*(q-l)).sum(-1).cpu();out['nll'][r,:,t]=-l[:,g[t]].cpu();out['top'][r,:,t]=(l.argmax(-1)==q.argmax(-1)).float().cpu()
            if t<256: ref[r,t]=float((full[t].exp()*(full[t]-l[0])).sum())
            if t+1<len(g): lg=model(input_ids=g[t].expand(na,1),past_key_values=c,use_cache=True,logits_to_keep=1).logits[:,-1].float()
        del c,o,full;CTX['st']={};torch.cuda.empty_cache();print(x['rid'],len(g),'tokens',round(time.time()-t1),'s ref %.4f'%np.nanmean(ref[r]),'mean KL',dict(zip([f'{b}/{P}/{k}' for b,P,k in arms],np.nanmean(out['kl'][r],-1).round(4).tolist())),'peak GB',round(torch.cuda.max_memory_allocated()/2**30,1),flush=True)
    np.savez(A_+f'E-0194/b/{n}.jsonl.kl.npz',ref=ref,arms=np.array([json.dumps(a) for a in arms]),rids=[x['rid'] for x in J['rows']],**out);print('[hyb322] DONE',flush=True)
if __name__=='__main__': test() if sys.argv[1]=='test' else main(sys.argv[1])
