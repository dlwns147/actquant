"""hy325.py SPEC (container): step 325, follow-up of i22 (level fails on Falcon-H1R-7B). hy324 read there: the stored read error of the EXACT trajectory, added at full size, does 2 to 9 x the damage of the real codec on 3 of 4 texts, so not the gradient but the ERROR (or the number format) is what the forecast gets wrong.
OPEN   d_l = C (stored - exact), recursion on the exact inputs of layer l (hy324's injection)
CLOSED the same recursion on the inputs layer l really gets once the layers below it carry their errors (= the deployed codec, FP32, whole text in one pass: inside a layer the inputs do not depend on its own state error)
Layer 0 is the same in both by construction. A single head alone is OPEN = CLOSED, so its KL is the measured one.
Groups at 4 bit: L0, layers 0-4, layers 5-, all; all at 3 bit. Per layer: |closed| / |open| and cosine of the read errors (all, 4 bit). Then every single head of layers 0-4 at 4 bit, measured (KL, one forward each): the step named by i22 for this outcome
FROZEN READING (12-31 09:1x, before output), all heads at 4 bit, texts of set A: (A) closed / measured (BF16 harness) in [.5, 2] on 6 of 8 and open / closed >= 2 on the texts where open / measured >= 2: the error changes with its inputs: a price must replay the layers in order. (B) closed within 1.5 of open while both >= 2 x measured: the harnesses differ (BF16 or the step path): find it before any new price. Else told as found"""
import sys,os,json,time,copy,numpy as np,torch
import hy324h as X
Y=X.Y;g=X.g;SW=X.SW;P9=X.P9;A_=X.A_;C_=type('c',(),{})();C_.on=False
def err1(S,la,u,B,C,b):
    """[T, H, V] stored minus exact read at one width"""
    T=la.shape[0];s=S;Z=Y.codec(S,b);fu,fB=Y.fp8(u),Y.fp8(B);o=torch.empty(T,S.shape[0],S.shape[2],device=S.device);L=la.exp()[...,None,None]
    for t in range(T):
        s=s*L[t];Z=Z*L[t];o[t]=(C[t][:,None,:]@(Z-s))[:,0];s=s+B[t][:,:,None]*u[t][:,None,:];Z=Z+fB[t][:,:,None]*fu[t][:,None,:]
        if (t+1)%P9==0: Z=Y.codec(Z,b)
    return o
def patch3(model):
    import importlib
    mod=importlib.import_module(type(model).__module__);f0=mod.mamba2_scan_forward
    def scan(m,x,B,C,dt,cache,**kw):
        y=f0(m,x,B,C,dt,cache,**kw)
        if not(C_.on and g.mode=='inj'): return y
        i=g.sl[m.layer_idx]
        if i not in C_.ls: return y
        d=err1(g.S[m.layer_idx][0].float().transpose(-1,-2),*Y.split(m,x,B,C,dt),C_.b)
        if C_.open is not None: o=C_.open[i][SW.index(C_.b)].cuda();C_.st[i]=(float(d.norm()/o.norm()),float((d*o).sum()/d.norm()/o.norm()))
        return (y.float()+d.reshape(1,d.shape[0],-1)).to(y.dtype)
    mod.mamba2_scan_forward=scan
def run(n):
    J=json.load(open(A_+f'E-0191/specs/{n}.json'));model=Y.load(J['model'],torch.float32);X.patch2(model);patch3(model);T=J['T'];emb=model.get_input_embeddings();Ln=len(g.M);H=g.M[0].num_heads;out={}
    for i,x in enumerate(J['rows']):
        t0=time.time();lg,c,P=Y.prompt(model,x);gen=torch.tensor(x['gen'][:T],device='cuda');T_=len(gen);g.S={j:s.float() for j,s in g.S.items()};g.W={};e0=emb(gen[None]).detach();on=torch.ones(Ln,H)
        @torch.no_grad()
        def fwd(b=4,sg=None,mode='inj',closed=None,open_=None):
            g.mode,g.w,g.tau,g.sg,g.gr=mode,SW.index(b),1.,(torch.zeros(Ln,H) if sg is None else sg),False;C_.on=closed is not None;C_.ls=closed;C_.b=b;C_.open=open_;C_.st={};z=model(inputs_embeds=e0,past_key_values=copy.deepcopy(c),use_cache=True).logits[0];g.mode=None;C_.on=False;return z
        z0=fwd(mode='cap').float().cpu();g.D={}
        for a in range(0,Ln,4):
            ls=range(a,min(Ln,a+4));r=X.read_err(*[torch.cat([g.W[l][k] for l in ls],0 if k==0 else 1).cuda() for k in range(5)])
            for q,l in enumerate(ls): g.D[l]=r[:,:,q*H:(q+1)*H].cpu()
            del r
        del g.W;R={};lay=lambda L:torch.zeros(Ln,H).index_fill(0,torch.tensor(list(L)),1.);st={}
        for nm,L in(('L0',range(1)),('L0-4',range(5)),('L5-',range(5,Ln)),('all',range(Ln))):
            for b in((4,3) if nm=='all' else (4,)):
                R[f'{nm}|{b}|open']=X.kl(z0,fwd(b,lay(L)))/T_;R[f'{nm}|{b}|closed']=X.kl(z0,fwd(b,closed=set(L),open_=g.D if nm=='all' else None))/T_
                if nm=='all': st[b]=dict(C_.st)
        S1={}
        for l in range(5):
            for h in range(H): o=torch.zeros(Ln,H);o[l,h]=1;S1[f'{l},{h}']=X.kl(z0,fwd(4,o))/T_
        out[x['rid']]=dict(R=R,layers={b:{l:v for l,v in s.items()} for b,s in st.items()},single4=S1)
        print(x['rid'],'KL a token',{k:float('%.4g'%v) for k,v in R.items()},'| layer: closed / open norm, cosine at 4 bit',{l:(round(v[0],2),round(v[1],2)) for l,v in st[4].items()},'| single heads, layers 0-4, sum %.4g, dearest'%sum(S1.values()),sorted(((float('%.3g'%v),k) for k,v in S1.items()),reverse=True)[:6],f'| {time.time()-t0:.0f} s, peak GB {torch.cuda.max_memory_allocated()/2**30:.1f}',flush=True)
        json.dump(out,open(A_+f'E-0194/b/{n}.jsonl.cl.json','w'));del c,z0;g.D={};torch.cuda.empty_cache()
    print('[hy322] DONE',flush=True)
def test():
    torch.manual_seed(0);R=torch.randn;T,H,N,V=30,2,16,32;W=(R(H,N,V),-R(T,H).abs()*.2,R(T,H,V),R(T,H,N),R(T,H,N));a=X.read_err(*W)
    for i,b in enumerate(SW): d=err1(*W,b);assert torch.allclose(d,a[i],atol=1e-3*float(a[i].abs().max())),b
    print('TEST PASS')
if __name__=='__main__': dict(test=test,run=lambda:run(sys.argv[2]))[sys.argv[1]]()
