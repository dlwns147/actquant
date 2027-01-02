"""hy430.py (container aqrl_e187; step 430, round i50): THE SIGNED ERROR of five write rules of the 8-bit state, Qwen3.5-4B, on exact-state texts, ALL RULES GIVEN THE SAME LAYER INPUTS (those of the uncompressed state); nothing lowered, no generation
usage  replay SPEC | test (CPU)
HOW    price380.py's forward (imported) gives q k v g beta of all 24 layers for a whole text from the prompt's exact state; then one loop over the tokens, 768 heads side by side
RULES  W1  every write: matrix and the 8 waiting left vectors coded again at every token (hy417.each row P)
       A   as W1, a waiting left vector coded FP8 once when written, then carried exactly (hy417.each row A)
       AK  as A, the left vector as R1's slots give it (key and beta BF16, no FP8)
       R1  rolling (kern405.py): the matrix takes the transition and the write of 8 tokens ago, rounded at every token; 8 writes wait as written
       W9  once in 9 (hy377.adv / encf)
       All start from the prompt's state coded once at 8 bit. Nearest level, no dither, no correction. AK against R1 = WHEN the transition is applied; A against AK = the FP8 of a new left vector; W1 against A = coding the waiting ones again
STATE  S_t = A_t S_(t-1) + B_t, A_t = a_t (I - beta_t k_t k_t'), B_t = beta_t k_t v_t'
STATS  rt [5 rules, 768, window, 7], every 8th token (W9: every fold): e = Q(X) - X, d = (I - A) M what the step(s) take away from the matrix M, B = what comes in: <e,d> |d|^2 <e,B> |B|^2 <d,B> |e|^2 count. r = <e,d> / |d|^2 > 0: rounding puts back what should go
       wl [3, 768, window, 7] W1 A AK, same tokens: the re-coding error Ew of the waiting left vectors: <Ew,dw> |dw|^2 <Ew,Y> |Y|^2 |Ew|^2 (Y = the waiting writes, dw = what the step takes from them), <i,B> |B|^2 (i = error of the new left vector times v)
       sl [5, 768, window, 16], every 32nd token: E = state the rule reads - S. G = dS / d(1 - forgetting) : G_t = A_t G + (I - A_t) S_(t-1), the state's answer to a forgetting made weaker by one part; N = S less what is left of the prompt's state (answer to a stronger write). |E|^2 <E,S> |S|^2 <E,G> |G|^2 <E,N> |N|^2 <G,N>, with the token's query q: |qE|^2 <qE,qS> |qS|^2 <qE,qG> |qG|^2, x, x^2 (x = <E,S>/|S|^2), count
       rho, omega of E ~ rho G + omega N: the share of the forgetting undone, the share by which writes are stronger
       ga [768, window, 2] sum of log a, count
OUT    E-0194/b/SPEC.jsonl.sg430.npz: rt wl sl ga with a text axis in front, rids, plen, n. LAST LINE '[hy430] DONE'"""
import os,sys,json,time,numpy as np,torch
import price380 as PP
Y=PP.hy;K,V,NH,WIN=128,128,768,1024;hf,fp8=Y.hf,Y.fp8;ARMS=['W1','A','AK','R1','W9'];PP.CP.Y={}
near=lambda y:torch.round(y).clamp(-127,127)
def enc(X,w): r=hf((X.abs().mean(-1,keepdim=True).clamp_min(1e-20)/w[...,None]).sqrt());c=Y.refit(X,w[...,None],r,127.,near);return r*c*near(X/r/c)
def adv(X,k,bk,a): return a[...,None,None]*(X-bk[...,None]*(k[...,None]*X).sum(-2,keepdim=True))
op=lambda x,y:x[...,None]*y[...,None,:]
def exact(S,G,Z,k,bk,v,a): A=adv(S,k,bk,a);return A+op(bk,v),adv(G,k,bk,a)+(S-A),adv(Z,k,bk,a)
def queue(M,P,U,k,bk,v,a,w,cq,ci):
    """W1 A AK -> new M P U, X, AM, left vectors before their coding"""
    AM=adv(M,k,bk,a);Ap=a[...,None,None]*(P-(P*k[:,None,:]).sum(-1,keepdim=True)*bk[:,None,:]);R=torch.where(cq,fp8(Ap),Ap);X=AM+op(R[...,0,:],U[...,0,:])
    L=torch.where(ci[...,0],fp8(bk),bk.expand(3,-1,-1));return enc(X,w),torch.cat([R[...,1:,:],L[...,None,:]],-2),torch.cat([U[...,1:,:],fp8(v).expand(3,-1,-1)[...,None,:]],-2),X,AM,Ap,R,L
def roll(M,k,bk,v,a,w): AM=adv(M,k,bk,a);X=AM+op(bk,fp8(v,True));return enc(X,w),X,AM
def fill(T,C,k,bk,v,a): return adv(T,k,bk,a)+op(bk,fp8(v,True)),adv(T,k,bk,a)+op(bk,v),adv(C,k,bk,a)
def view(M,k,bk,v,a):
    """R1's state: the 8 waiting transitions (oldest first) over the matrix"""
    for i in range(k.shape[0]): M=adv(M,k[i],bk[i],a[i])+op(bk[i],fp8(v[i],True))
    return M
sm=lambda x:x.flatten(-2).sum(-1)
def rstat(Q,X,AM,M): e,d,B=Q-X,M-AM,X-AM;return torch.stack([sm(e*d),sm(d*d),sm(e*B),sm(B*B),sm(d*B),sm(e*e),torch.ones_like(sm(e))],-1)
def wstat(Ap,R,P,U,L,bk,v):
    gu=U@U.transpose(-1,-2);f=lambda x,y:sm((x@y.transpose(-1,-2))*gu);e,d=R-Ap,P-Ap;vh=fp8(v);i=(L*bk).sum(-1)*(vh*v).sum(-1)-(bk*bk).sum(-1)*(v*v).sum(-1);return torch.stack([f(e,d),f(d,d),f(e,P),f(P,P),f(e,e),i,((bk*bk).sum(-1)*(v*v).sum(-1)).expand(3,-1)],-1)
def sstat(T,S,G,Z,q):
    E,N=T-S,S-Z;f=lambda x:(q[...,None]*x).sum(-2);qE,qS,qG=f(E),f(S),f(G);z=lambda x:x.expand(T.shape[0],-1);ss=sm(S*S);es=sm(E*S);x=es/ss.clamp_min(1e-30);d=lambda a,b:(a*b).sum(-1)
    return torch.stack([sm(E*E),es,z(ss),sm(E*G),z(sm(G*G)),sm(E*N),z(sm(N*N)),z(sm(G*N)),d(qE,qE),d(qE,qS),z(d(qS,qS)),d(qE,qG),z(d(qG,qG)),x,x*x,torch.ones_like(x)],-1)
FN=dict(exact=exact,queue=queue,roll=roll,fill=fill,view=view,rstat=rstat,wstat=wstat,sstat=sstat,enc=enc)
def text(S0,q,k,v,a,b,w,Yr=None,keep=None):
    """S0 [NH, K, V]; q k v [T, NH, .] FP32 as hy373.heads gives them, a b [T, NH]; w [NH, K]"""
    F=type('F',(),{n:staticmethod(f) for n,f in FN.items()});T,h=q.shape[:2];dev=q.device;nw=-(-T//WIN);z64=lambda *s:torch.zeros(*s,device=dev,dtype=torch.float64);rt,wl,sl,ga=z64(5,h,nw,7),z64(3,h,nw,7),z64(5,h,nw,16),z64(h,nw,2)
    bk=b[...,None]*k;M0=F.enc(S0[None],w)[0].clone();S=S0.clone();G=torch.zeros_like(S);Z=S0.clone();M=M0.expand(3,-1,-1,-1).clone();P=torch.zeros(3,h,8,K,device=dev);U=torch.zeros(3,h,8,V,device=dev);R=M0.clone();W=M0.clone();C=M0.clone();Mp=M0.clone();cq=torch.tensor([1,0,0],device=dev).bool().view(3,1,1,1);ci=torch.tensor([1,1,0],device=dev).bool().view(3,1,1,1);bad=0.
    for t in range(T):
        x=(k[t],bk[t],v[t],a[t]);S,G,Z=(y.clone() for y in F.exact(S,G,Z,*x));st=t%8==7;wi=t//WIN
        M1,P1,U1,X,AM,Ap,Rc,L=(y.clone() for y in F.queue(M,P,U,*x,w,cq,ci))
        if st: rt[:3,:,wi]+=F.rstat(M1,X,AM,M);wl[:,:,wi]+=F.wstat(Ap,Rc,P,U,L,bk[t],v[t])
        M,P,U=M1,P1,U1
        if t>=8:
            o=t-8;R1,X,AM=(y.clone() for y in F.roll(R,k[o],bk[o],v[o],a[o],w))
            if st: rt[3,:,wi]+=F.rstat(R1[None],X[None],AM[None],R[None])[0]
            R=R1
        Wn,Wf,C=(y.clone() for y in F.fill(W,C,*x))
        if t%9==8: W=F.enc(Wf[None],w)[0].clone();rt[4,:,wi]+=F.rstat(W[None],Wf[None],C[None],Mp[None])[0];C=W.clone();Mp=W
        else: W=Wn
        ga[:,wi,0]+=a[t].log();ga[:,wi,1]+=1
        if t%32==31:
            s=slice(t-7,t+1);E5=torch.cat([M+P.transpose(-1,-2)@U,F.view(R,k[s],bk[s],v[s],a[s])[None],W[None]]);sl[:,:,wi]+=F.sstat(E5,S,G,Z,q[t])
            if Yr is not None: y=(q[t][...,None]*S).sum(-2);bad=max(bad,float((y-Yr[t]).norm()/Yr[t].norm()))
        if keep is not None: keep.append([y.clone() for y in(M,P,U,R,W,S)])
    return rt,wl,sl,ga,bad
def replay(n):
    t0=time.time();J=json.load(open(Y.A_+f'E-0191/specs/{n}.json'));out=Y.A_+f'E-0194/b/{n}.jsonl.sg430.npz';assert not os.path.exists(out),out;model=Y.load(J['model']);m=PP.patch(model);rec=[x.layer_idx for x in m];dev=model.device;w=Y.const()['w'].reshape(NH,K).to(dev);O=[];assert len(rec)==24;print('model',round(time.time()-t0),'s',flush=True);CP=PP.CP
    if not os.environ.get('EAGER'): FN.update({a:torch.compile(f,dynamic=False) for a,f in FN.items()})
    with torch.no_grad():
        for i,x in enumerate(J['rows']):
            t0=time.time();p=torch.tensor([x['prompt_ids']],device=dev);g=torch.tensor([x['gen'][:J['T']]],device=dev);N=g.shape[1];CP.on=False;CP.X,CP.S,CP.Y={},{},{}
            own=model.model(input_ids=torch.cat([p,g],1),use_cache=False).last_hidden_state[0,-256:].clone();c=model.model(input_ids=p,use_cache=True).past_key_values;CP.on=True;h=model.model(input_ids=g,past_key_values=c,use_cache=True).last_hidden_state[0,-256:];CP.on=False
            l=lambda y:model.lm_head(y).float().log_softmax(-1);u,o=l(own),l(h);kl=float((u.exp()*(u-o)).sum(-1).mean());assert kl<2e-3,('the captured pass is not the model',kl);del c,own,h,u,o;t1=time.time()
            I=[[] for _ in range(5)]
            for j in rec:
                X=[y[:,None].transpose(0,0) for y in CP.X[j]]      # [T, 1, heads, .]
                for a,y in zip(I,Y.heads(*X)): a.append(y)
            q,k,v,a,b=(torch.cat(y,1) for y in I);S0=torch.cat([CP.S[j][0] for j in rec]);Yr=torch.cat([CP.Y[j].float() for j in rec],1);CP.X,CP.S,CP.Y={},{},{}
            r=text(S0,q,k,v,a,b,w,Yr);assert r[4]<2e-3,('exact recurrence against the module',r[4]);O.append([y.cpu().numpy() for y in r[:4]]);torch.cuda.synchronize();s=r[2].sum(2);f=s[...,1]/s[...,2]
            print(x['rid'],'prompt',p.shape[1],'tokens',N,f'| CHECK captured pass KL {kl:.5f}, exact recurrence against the module {r[4]:.1e} | s forward {t1-t0:.0f} replay {time.time()-t1:.0f} | peak GB {torch.cuda.max_memory_allocated()/2**30:.1f} | median <E,S>/|S|^2',dict(zip(ARMS,f.median(1).values.cpu().numpy().round(5).tolist())),'read error',dict(zip(ARMS,(s[...,8]/s[...,10]).median(1).values.cpu().numpy().round(5).tolist())),flush=True);assert torch.isfinite(s).all();del q,k,v,a,b,Yr,r,I
    nw=max(o[0].shape[2] for o in O);pad=lambda y,ax:np.pad(y,[(0,nw-y.shape[ax]) if z==ax else (0,0) for z in range(y.ndim)]);np.savez_compressed(out,rt=np.stack([pad(o[0],2) for o in O]),wl=np.stack([pad(o[1],2) for o in O]),sl=np.stack([pad(o[2],2) for o in O]),ga=np.stack([pad(o[3],1) for o in O]),rids=[x['rid'] for x in J['rows']],plen=[len(x['prompt_ids']) for x in J['rows']],n=[min(J['T'],len(x['gen'])) for x in J['rows']],arms=ARMS);print('[hy430] DONE',flush=True)
def test():
    """CPU, 32 heads, 60 tokens: W1, A = hy417.each, W9 = hy377.adv / encf bit for bit; R1 against the plain recurrence with the rounding of hy377.enc; encode = hy377.enc"""
    import hy417 as Z7;X7=Z7.X7;torch.manual_seed(0);h,T=32,60;f=lambda *s:torch.randn(*s);ks=f(1,1,16,K)*.7;w=.5+torch.rand(h,K)
    raw=[((f(1,1,16,K)).bfloat16(),(f(1,1,16,K)*.6+ks).bfloat16(),f(1,1,h,V).bfloat16(),torch.log(1-.1*torch.rand(1,1,h)),(torch.rand(1,1,h)*.5).bfloat16()) for _ in range(T)]
    q,k,v,a,b=(torch.cat(y) for y in zip(*[Y.heads(*r) for r in raw]));S0=f(h,K,6)@f(h,6,V)*.1+f(h,K,V)*.05;keep=[];Yr=[];S=S0
    for t in range(T): S=exact(S,S,S,k[t],b[t][...,None]*k[t],v[t],a[t])[0];Yr.append((q[t][...,None]*S).sum(-2))
    r=text(S0,q,k,v,a,b,w,torch.stack(Yr),keep);assert r[4]<1e-5
    two=torch.zeros(2,h,1,1).bool();qm=torch.full((2,h,1,1),127.);z=torch.zeros(2,1,1,1);d=torch.tensor([0.,1.]).view(-1,1,1,1);psi=Y.psi32(3,'cpu');e7=lambda X:X7.enc(X[None],w,two[:1],qm[:1],z[:1].bool(),z[:1],0.,0,None,z[:1].bool(),None,0)[0][0]
    assert torch.equal(e7(S0),enc(S0[None],w)[0]);M=e7(S0).expand(2,-1,-1,-1).clone();P,U=torch.zeros(2,h,8,K),torch.zeros(2,h,8,V);W=e7(S0);R=e7(S0)
    for t in range(T):
        y=[x.expand(2,*x.shape[1:]) for x in raw[t]];M,P,U,_,_,_=Z7.each(M,P,U,*y,w,two,qm,z.bool(),d,psi,torch.tensor(9));kp=keep[t]
        for n,(p,g) in dict(M=(M,kp[0][:2]),P=(P,kp[1][:2]),U=(U,kp[2][:2])).items(): assert torch.equal(p,g),(n,t,float((p-g).abs().max()))
        do=t%9==8;T9,_=X7.adv(W[None],*raw[t],torch.full((h,1),do));W=e7(T9[0]) if do else T9[0];assert torch.equal(W,kp[4]) ,('W9',t,float((W-kp[4]).abs().max()))
        if t>=8: o=t-8;kk,bb=k[o].double(),b[o].double()[:,None];X=a[o].double()[:,None,None]*(R.double()-(bb*kk)[...,None]*(kk[:,None]@R.double()))+(bb*kk)[...,None]*fp8(v[o],True).double()[:,None];R=e7(X.float())
        df=(R-kp[3]).abs();st=R.abs().amax(-1,keepdim=True)/100;assert float((df>1e-4*R.abs().amax()).float().mean())<5e-3 and (df<=2*st+1e-6).all(),('R1',t,float(df.max()));R=kp[3]      # a level on an edge may turn: go on from ours
    s=r[2].sum(2);assert torch.isfinite(s).all() and (r[0][...,6].sum(-1)>0).all();E=keep[-1];V8=view(E[3],k[-8:],(b[...,None]*k)[-8:],v[-8:],a[-8:])
    print('rel error at the end: W1 A AK',[round(float((E[0][i]+E[1][i].transpose(-1,-2)@E[2][i]-E[5]).norm()/E[5].norm()),5) for i in range(3)],'R1',round(float((V8-E[5]).norm()/E[5].norm()),5),'W9',round(float((E[4]-E[5]).norm()/E[5].norm()),5))
    # tangents: forgetting weaker by 1e-3 of itself, writes stronger by 1e-3, in double
    def run(f_,o_): 
        S=S0.double()
        for t in range(T): x=(k[t].double(),b[t].double()[...,None]*k[t].double(),v[t].double(),a[t].double());A=adv(S,x[0],x[1],x[3]);S=A+f_*(S-A)+(1+o_)*op(x[1],x[2])
        return S
    G=torch.zeros(h,K,V);Z=S0;S=S0
    for t in range(T): S,G,Z=exact(S,G,Z,k[t],b[t][...,None]*k[t],v[t],a[t])
    B=run(0,0);assert float((((run(1e-4,0)-B)*1e4-G).norm()/G.norm()))<5e-3 and float(((run(0,1e-4)-B)*1e4-(S-Z)).norm()/(S-Z).norm())<5e-3;print('TEST OK')
if __name__=='__main__':
    if sys.argv[1]=='test': test()
    else: replay(sys.argv[2])
