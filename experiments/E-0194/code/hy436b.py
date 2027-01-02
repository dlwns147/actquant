"""hy436b.py = hy436.py with the gate kept in BF16 and only the checked reads kept (48 GB card, 8,192 tokens)
hy436.py replay SPEC (container aqrl_e187; step 436, round i55): is the TIME COHERENCE of the read error, not its size, what orders three write rules of the 8-bit state as their answers do? hy430.py's replay (imported: same recurrences, codes, inputs of the uncompressed state, nothing lowered), other readouts
RULES  W1 every write, R1 rolling, W9 once in 9, H = W1 HELD: the error matrix W1 had at the last fold token (t % 9 == 8), added to the exact state for 9 tokens (same size as W1's, other layout in time: the arm the causal test in answers would use)
ERROR  r_t = q_t' (state the rule reads - exact state), 128 a head; carried to first order through the head's own RMS norm and gate silu(z_t): x_t = w silu(z_t) (r - y <y, r> / |y|^2) / rms(y); then the head's slice of out_proj: what the layer output gets
D(L)   sum over disjoint windows of L tokens of |sum of out_proj_h x_t over the window|^2, per head (dh), and with the 32 heads of a layer added before squaring (dl); L = 1 9 64 512 4096; cnt = tokens covered
OUT    E-0194/b/SPEC.jsonl.sg436.npz. LAST LINE '[hy436] DONE'"""
import os,sys,json,time,numpy as np,torch
import hy430 as Z
Y,PP,NH,K,V=Z.Y,Z.PP,Z.NH,Z.K,Z.V;LS=[1,9,64,512,4096];ARMS=['W1','R1','W9','H'];ZZ={}
def rread(q,M,k,bk,v,a):
    """q' of hy430.view(M, the 8 waiting writes, oldest first) without building the matrix"""
    x=q;o=0.
    for i in range(k.shape[0]-1,-1,-1): d=(x*bk[i]).sum(-1,keepdim=True);o=o+d*Z.fp8(v[i],True);x=a[i][:,None]*(x-d*k[i])
    return o+(x[...,None]*M).sum(-2)
def text(S0,q,k,v,a,b,z,w,nw,G,Wo,Yr):
    F=type('F',(),{n:staticmethod(f) for n,f in Z.FN.items()});T,h=q.shape[:2];dev=q.device;bk=b[...,None]*k;M0=F.enc(S0[None],w)[0].clone();S=S0.clone();M=M0.expand(3,-1,-1,-1).clone();P=torch.zeros(3,h,8,K,device=dev);U=torch.zeros(3,h,8,V,device=dev);R=M0.clone();W=M0.clone();C=M0.clone();cq=torch.tensor([1,0,0],device=dev).bool().view(3,1,1,1);ci=torch.tensor([1,1,0],device=dev).bool().view(3,1,1,1);He=M0-S0;g0=torch.zeros_like(S);bad=0.
    rd=lambda X,t:(q[t][...,None]*X).sum(-2);c=torch.zeros(len(LS),4,h,V,device=dev,dtype=torch.float64);dh=torch.zeros(len(LS),4,h,device=dev,dtype=torch.float64);dl=torch.zeros(len(LS),4,h//32,device=dev,dtype=torch.float64);raw=torch.zeros(4,h,device=dev,dtype=torch.float64);sg=torch.zeros(h,device=dev,dtype=torch.float64);cnt=np.zeros(len(LS))
    for t in range(T):
        x=(k[t],bk[t],v[t],a[t]);S=F.exact(S,g0,g0,*x)[0].clone();M,P,U=(y.clone() for y in F.queue(M,P,U,*x,w,cq,ci)[:3])
        if t>=8: o=t-8;R=F.roll(R,k[o],bk[o],v[o],a[o],w)[0].clone()
        Wn,Wf,C=(y.clone() for y in F.fill(W,C,*x))
        if t%9==8: W=F.enc(Wf[None],w)[0].clone();C=W.clone();He=M[0]+P[0].transpose(-1,-2)@U[0]-S
        else: W=Wn
        y=rd(S,t);m=slice(max(0,t-7),t+1);r1=rread(q[t],R,k[m],bk[m],v[m],a[m]);e=torch.stack([rd(M[0]-S,t)+((P[0]*q[t][:,None]).sum(-1,keepdim=True)*U[0]).sum(-2),r1-y,rd(W,t)-y,rd(He,t)])
        if t in(5,100): f=rd(Z.view(R,k[m],bk[m],v[m],a[m]),t);assert float((f-r1).norm()/f.norm())<1e-4,('R1 read',t)
        if t%32==31: bad=max(bad,float((y-Yr[t//32]).norm()/Yr[t//32].norm()))
        y2=(y*y).sum(-1,keepdim=True)+V*1e-6;xe=nw*torch.nn.functional.silu(z[t].float())*(e-y*(y*e).sum(-1,keepdim=True)/y2)*(V/y2).sqrt();raw+=(e*e).sum(-1);sg+=y2[:,0];c+=xe.double()
        for i,L in enumerate(LS):
            if t%L==L-1: s=c[i].float();dh[i]+=torch.einsum('ahv,hvu,ahu->ah',s,G,s);dl[i]+=torch.einsum('ljv,alv->alj',Wo,s.view(4,h//32,32*V)).square().sum(-1);c[i]=0;cnt[i]+=L
    return dh,dl,raw,sg,cnt,bad
def replay(n):
    t0=time.time();J=json.load(open(Y.A_+f'E-0191/specs/{n}.json'));out=Y.A_+f'E-0194/b/{n}.jsonl.sg436.npz';assert not os.path.exists(out),out;model=Y.load(J['model']);m=PP.patch(model);rec=[x.layer_idx for x in m];dev=model.device;w=Y.const()['w'].reshape(NH,K).to(dev);CP=PP.CP;O=[];assert len(rec)==24;print('model',round(time.time()-t0),'s',flush=True)
    for x in m: x.in_proj_z.register_forward_hook(lambda s,a,o,j=x.layer_idx:ZZ.__setitem__(j,o.detach()[0].clone()) if CP.on else None)
    nw=torch.cat([x.norm.weight.detach().float().view(1,1,-1).expand(1,32,-1) for x in m],1)[0];Wo=torch.stack([x.out_proj.weight.detach().float() for x in m]);G=torch.cat([torch.einsum('jhv,jhu->hvu',*[x.out_proj.weight.detach().float().view(-1,32,V)]*2) for x in m]);Z.FN.update({a:torch.compile(f,dynamic=False) for a,f in Z.FN.items()})
    with torch.no_grad():
        for x in J['rows']:
            t0=time.time();p=torch.tensor([x['prompt_ids']],device=dev);g=torch.tensor([x['gen'][:J['T']]],device=dev);N=g.shape[1];CP.on=False;CP.X,CP.S,CP.Y={},{},{};c=model.model(input_ids=p,use_cache=True).past_key_values;CP.on=True;model.model(input_ids=g,past_key_values=c,use_cache=True);CP.on=False;del c;I=[[] for _ in range(5)]
            for j in rec:
                for a,y in zip(I,Y.heads(*[y[:,None].transpose(0,0) for y in CP.X[j]])): a.append(y)
            q,k,v,a,b=(torch.cat(y,1) for y in I);S0=torch.cat([CP.S[j][0] for j in rec]);Yr=torch.cat([CP.Y[j][31::32].float() for j in rec],1);z=torch.cat([ZZ[j].view(N,32,V) for j in rec],1);CP.X,CP.S,CP.Y={},{},{};ZZ.clear();del I,y;torch.cuda.empty_cache();r=text(S0,q,k,v,a,b,z,w,nw,G,Wo,Yr);assert r[5]<2e-3,('exact recurrence against the module',r[5]);O.append([y.cpu().numpy() if torch.is_tensor(y) else y for y in r[:5]]+[N]);d=O[-1][0].sum(-1)/np.maximum(O[-1][4],1)[:,None]
            print(x['rid'],'tokens',N,f'| CHECK exact against the module {r[5]:.1e} | {time.time()-t0:.0f} s | D(L) / (L tokens of W1 at L = 1)',{L:dict(zip(ARMS,(d[i]/d[0,0]).round(3).tolist())) for i,L in enumerate(LS) if O[-1][4][i]},flush=True);assert np.isfinite(O[-1][0]).all();del q,k,v,a,b,z,Yr,r
    np.savez_compressed(out,**{n_:np.stack([o[i] for o in O]) for i,n_ in enumerate(('dh','dl','raw','sg','cnt','n'))},rids=[x['rid'] for x in J['rows']],arms=ARMS,Ls=LS);print('[hy436] DONE',flush=True)
if __name__=='__main__': replay(sys.argv[2])
