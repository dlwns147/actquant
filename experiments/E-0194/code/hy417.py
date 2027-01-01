"""hy417.py (container aqrl_e187; step 417, round i41): hy410.py's replay (imported, not edited) with one more write rule and the built-up error taken apart.
usage  replay SPEC | test (CPU)
ARMS   P/1  every write: the matrix and the eight waiting left vectors are coded again at every token (the plain code of all arms of the tables)
       A/1  as P/1, but a waiting left vector is NOT coded again: coded FP8 once when written, its later erases and decay carried exactly (in a store: the vectors as written + an 8 x 8 triangle of factors); the matrix is still coded at every token
       P/9  once in 9 writes (published rule)
STATS  every 32nd token, a head: E = (matrix + waiting writes) - exact state S. Sums a window of 512 tokens of: |E|^2, <E, S>, |S|^2, |E|^2 and |S|^2 in the loudest value channel of S, |q E|^2, <q E, q S>, |q S|^2 (q = the query of the token). -> E-0194/b/SPEC.jsonl.st417.npz st [arm, 768 heads, window, 9 (last = count)]
LAST LINE '[hy417] DONE'"""
import os,re,sys,json,numpy as np,torch
import hy410 as X0
X7,Y=X0.X7,X0.Y;fp8,bf,phase=Y.fp8,Y.bf,Y.phase;K,V,H=Y.K,Y.V,Y.H
X7.CODE['A']=(0,0,0,1);X7.ORDER='PA';X7.RX=re.compile(r'^([PA])/([19])(\+?)$')      # the 4th entry (dither on) is read only where the 3rd (dither's formula) is 1: here it marks the rows whose waiting writes stay as written
ST={}
def each(M,P,U,q,k,v,g,b,w,two,qm,form,dith,psi,t):
    """hy410.each; rows with dith = 1 keep Ap in place of FP8(Ap)"""
    q,k,v,x2,b=Y.heads(q,k,v,g,b);bk=b[...,None]*k;c=(q*bk).sum(-1);u=x2[...,None]*(q-c[...,None]*k);x2=x2[...,None,None]
    A=x2*(M-bk[...,None]*(k[...,None]*M).sum(-2,keepdim=True));Ap=x2*(P-(P*k[...,None,:]).sum(-1,keepdim=True)*bk[...,None,:]);R=torch.where(dith>0,Ap,fp8(Ap));Q=q[...,None,:]
    o=bf(c[...,None]*v+(u[...,None]*M).sum(-2)+((P*u[...,None,:]).sum(-1,keepdim=True)*U).sum(-2));o=bf(o+(((R-Ap)*Q).sum(-1,keepdim=True)*U).sum(-2))
    X=A+R[...,0,:,None]*U[...,0,None,:];M,_=X7.enc(X,w,two,qm,form,dith*0,phase(t,psi),0,None,form,None,0)
    return M,torch.cat([R[...,1:,:],fp8(bk)[...,None,:]],-2),torch.cat([U[...,1:,:],fp8(v)[...,None,:]],-2),o,X,torch.cat([Ap[...,1:,:],bk[...,None,:]],-2)
def corr(R,L,P,U,kd): return P,U,torch.zeros(*P.shape[:2],8,device=P.device)      # no correction here
X0.corr=corr
class Layer(X0.Layer):
    def step(s,orig,q,k,v,g,b,kw):
        t=s.n;O=super().step(orig,q,k,v,g,b,kw)
        if t%32==31:
            S=s.S0[0].float();Q=Y.heads(q[:1],k[:1],v[:1],g[:1],b[:1])[0][0].float();c=(S*S).sum(-2).argmax(-1);ix=c[:,None,None].expand(-1,K,1);qS=(Q[...,None]*S).sum(-2);a=0
            for i,G in enumerate(s.G):
                T=s.M[i].float()
                if G.rule=='1': T=T+s.P[i].float().transpose(-1,-2)@s.Q[i].float()
                E=T-S;qE=(Q[...,None]*E).sum(-2);f=lambda x:(x*x);z=lambda x:x.expand(G.n,-1)
                r=torch.stack([f(E).sum((-2,-1)),(E*S).sum((-2,-1)),z(f(S).sum((-2,-1))),f(E.gather(-1,ix[None].expand(G.n,-1,-1,-1))).sum((-2,-1)),z(f(S.gather(-1,ix)).sum((-2,-1))),f(qE).sum(-1),(qE*qS).sum(-1),z(f(qS).sum(-1)),torch.ones(G.n,H,device=S.device)],-1).double()
                d=ST.setdefault((s.j,i),torch.zeros(G.n,H,-(-X7.CUR.N//512),9,device=S.device,dtype=torch.float64));d[:,:,t//512]+=r
        return O
X0.EACH[0]=each;X7.Layer=Layer
if hasattr(Y,'Layer'): Y.Layer=Layer
def test():
    torch.manual_seed(0);R=lambda *s:torch.randn(*s);n=2;w=.5+torch.rand(H,K);psi=Y.psi32(3,'cpu');t=torch.tensor(9);z=torch.zeros(n,1,1,1);d=torch.tensor([0.,1.]).view(-1,1,1,1);two=torch.zeros(n,H,1,1).bool();two[:,:9]=True;qm=torch.where(two,3.,7.);f=z.bool()
    one=lambda x:x[:1].expand(n,*x.shape[1:]).clone();M=one(R(n,H,K,6)@R(n,H,6,V)*.1+R(n,H,K,V)*.05);P,U=one(fp8(R(n,H,8,K)*.05)),one(fp8(R(n,H,8,V)));y=tuple(one(v) for v in(R(n,1,16,K).bfloat16(),R(n,1,16,K).bfloat16(),R(n,1,H,V).bfloat16(),torch.log(1-.1*torch.rand(n,1,H)),torch.rand(n,1,H).bfloat16()))
    import importlib;src=open(X0.__file__).read();ns=dict(Y=Y,X7=X7,fp8=fp8,bf=bf,phase=phase,torch=torch);exec(src[src.index('def each('):src.index('sq=lambda')],ns)
    a=each(M,P,U,*y,w,two,qm,f,d,psi,t);b=ns['each'](M,P,U,*y,w,two,qm,f,z,psi,t)
    assert all(torch.equal(p[0],q[0]) for p,q in zip(a,b)),'row P is not hy410.each'
    assert torch.equal(a[1][1][:,:7],b[5][1][:,:7]) and torch.equal(a[1][1][:,7],b[1][1][:,7]),'row A must keep the seven older vectors exact and code the new one';assert not torch.equal(a[1][0],a[1][1]);print('TEST OK')
if __name__=='__main__':
    if sys.argv[1]=='test': test();sys.exit()
    n=sys.argv[2];J=json.load(open(Y.A_+f'E-0191/specs/{n}.json'));assert len(J['rows'])==1
    if not os.environ.get('EAGER'): X0.EACH[0]=torch.compile(each,dynamic=False)
    X7.replay(n);nm=[a for r in '19' for a in X0.Grp(r,[a for a in J['arms'] if a.endswith('/'+r)],'cpu').names];L=sorted({k[0] for k in ST});I=sorted({k[1] for k in ST})
    st=np.concatenate([np.concatenate([ST[j,i].cpu().numpy() for j in L],1) for i in I],0);assert st.shape[:2]==(len(nm),768),(st.shape,nm);np.savez_compressed(Y.A_+f'E-0194/b/{n}.jsonl.st417.npz',st=st,arms=nm)
    for a,x in zip(nm,st):
        print(a,'by window: |E|^2/|S|^2',np.round(np.median(x[...,0]/x[...,2],0),4).tolist(),'| shrink <E,S>/|S|^2',np.round(np.median(x[...,1]/x[...,2],0),4).tolist(),'| loud share',np.round(np.median(x[...,3]/x[...,0],0),3).tolist(),'| read error',np.round(np.median(x[...,5]/x[...,7],0),4).tolist())
    print('[hy417] DONE',flush=True)
