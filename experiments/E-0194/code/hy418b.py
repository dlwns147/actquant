"""hy418b.py = hy418.py with G repaired: the kept grid of step 418 overflowed (after a strong decay the scale is tiny and new writes saturate or divide by zero: arms 10 to 25 x worse or not finite). Now a head keeps its grid at a token only if that gives a smaller squared error of this one encode than a fresh fit does; the share kept is printed
hy418.py (container aqrl_e187; step 418): hy417.py's replay and statistics (imported, not edited) with the matrix's GRID taken apart from its rounding, and a control with unrounded writes.
usage  replay SPEC | test (CPU)
ARMS of the rule 'every write' (/1); P/9 = once in 9 writes, as before
 P  plain: row and column scales fitted again at every token, matrix, waiting left vectors re-coded
 A  waiting writes as written (hy417)
 G  the GRID IS KEPT: scales fitted once in 9 writes (and at a cut); between, the decay of the head goes into the scale exactly, so an entry that no write changed keeps its code; rounding still at every token
 H  A and G together
 R  as A, and the new write enters unrounded (k beta, v as the model gives them): the control for the write's own precision
Cost of G: one decay factor a head (4 B), fewer fits. STATS, OUT, LAST LINE as hy417 with 418"""
import sys,json,os,numpy as np,torch,re
import hy417 as X17
X0,X7,Y=X17.X0,X17.X7,X17.Y;fp8,bf,hf=Y.fp8,Y.bf,Y.hf;K,V,H=Y.K,Y.V,Y.H
MODE=dict(P=0,A=1,G=2,H=3,R=5);X7.CODE.update({c:(0,0,0,m) for c,m in MODE.items()});X7.ORDER='PAGHR';X7.RX=re.compile(r'^([PAGHR])/([19])(\+?)$')      # the 4th entry is read only with dither's formula, which no arm here has
def grid(X,w,two,qm):
    """hy377.enc's scales"""
    wb=w[...,None];m=X.abs();r=torch.where(two,hf((m.unflatten(-1,(4,32)).mean(-1).clamp_min(1e-20)/wb).sqrt()).repeat_interleave(32,-1),hf((m.mean(-1,keepdim=True).clamp_min(1e-20)/wb).sqrt()));return r,Y.refit(X,wb,r,qm,lambda y:near(y,two,qm))
def near(y,two,qm): return torch.where(two,torch.where(y>=0,1.,-1.)*torch.where(y.abs()>=2,3.,1.),torch.maximum(torch.minimum(torch.round(y),qm),-qm))
def each(M,P,U,q,k,v,g,b,w,two,qm,mode,r0,c0,keep):
    """hy417.each; mode [n,1,1,1]; r0, c0 = the scales of the last encode; keep [h] = heads whose grid may stand at this token"""
    q,k,v,x2,b=Y.heads(q,k,v,g,b);bk=b[...,None]*k;c=(q*bk).sum(-1);u=x2[...,None]*(q-c[...,None]*k);x2=x2[...,None,None];raw=(mode==1)|(mode==3)|(mode==5);R5=(mode==5)[...,0];kp=((mode==2)|(mode==3))&keep[None,:,None,None]
    A=x2*(M-bk[...,None]*(k[...,None]*M).sum(-2,keepdim=True));Ap=x2*(P-(P*k[...,None,:]).sum(-1,keepdim=True)*bk[...,None,:]);R=torch.where(raw,Ap,fp8(Ap));Q=q[...,None,:]
    o=bf(c[...,None]*v+(u[...,None]*M).sum(-2)+((P*u[...,None,:]).sum(-1,keepdim=True)*U).sum(-2));o=bf(o+(((R-Ap)*Q).sum(-1,keepdim=True)*U).sum(-2))
    X=A+R[...,0,:,None]*U[...,0,None,:];r,cc=grid(X,w,two,qm);M=r*cc*near(X/r/cc,two,qm);r1=(r0*x2).clamp_min(1e-12);M1=r1*c0*near(X/r1/c0,two,qm);e1=((M1-X)**2).sum((-2,-1),keepdim=True);kp=kp&torch.isfinite(e1)&(e1<((M-X)**2).sum((-2,-1),keepdim=True));M=torch.where(kp,M1,M);r=torch.where(kp,r1,r);cc=torch.where(kp,c0,cc)
    return M,torch.cat([R[...,1:,:],torch.where(R5,bk,fp8(bk))[...,None,:]],-2),torch.cat([U[...,1:,:],torch.where(R5,v,fp8(v))[...,None,:]],-2),o,r,cc,kp
F=[each];KEPT={}
class Mid(X0.Layer):
    def lower(s,e):
        X7.Layer.__mro__  # hy377's own cut below (hy410's adds corrections that no arm here has)
        BASE.lower(s,e);s.cutnow=sorted({h for _,x in e for h in x})
    def step(s,orig,q,k,v,g,b,kw):
        s.cutnow=[];e=s.cut.get(s.plen+s.n)
        if e: s.lower(e)
        if s.n==0: s.sc={};s.kp=torch.ones(H,dtype=torch.bool,device=s.S0.device);s.no=torch.zeros_like(s.kp)
        o,s.S0=orig(q[:1],k[:1],v[:1],g=g[:1],beta=b[:1],initial_state=s.S0,output_final_state=True,**kw);O=[o];a=1;do=s.fn==8;B=do.tobytes();kp=s.no if s.n%9==0 else s.kp
        if s.cutnow and s.n%9: kp=kp.clone();kp[torch.tensor(s.cutnow,device=kp.device)]=False
        for i,G in enumerate(s.G):
            y=[x[a:a+G.n] for x in(q,k,v,g,b)];a+=G.n
            if G.rule=='1':
                if i not in s.sc: n=G.n;s.sc[i]=(torch.ones(n,H,K,V,device=s.S0.device),torch.ones(n,H,1,V,device=s.S0.device))
                s.M[i],s.P[i],s.Q[i],o,r,c,kk=F[0](s.M[i],s.P[i],s.Q[i],*y,s.w,s.two[i],s.qm[i],G.dith,*s.sc[i],kp);s.sc[i]=(r,c);KEPT[i]=KEPT.get(i,0)+kk.double().mean((1,2,3));KEPT['n']=KEPT.get('n',0)+1
            else:
                dm,ix=s.ix.get(B) or s.index(B,s.S0.device);s.M[i],o=X7.FN['adv'](s.M[i],*y,dm)
                if ix is not None: M,_=X7.FN['encf'](s.M[i][:,ix],s.w[ix],s.two[i][:,ix],s.qm[i][:,ix],G.form,G.dith,G.rs2,s.psi[ix],(s.ph[ix]+1)[:,None,None],G.a,None);T=s.M[i].clone();T[:,ix]=M;s.M[i]=T
            O.append(o.to(O[0].dtype)[:,None])
        ix=(s.ix.get(B) or (None,None))[1]
        if ix is not None: s.ph[ix]=s.ph[ix]+1
        s.fn=np.where(do,0,s.fn+1);s.n+=1;s.t1+=1;return torch.cat(O)
BASE=X0.Layer.__mro__[1]      # hy377.Layer
class Layer(X17.Layer,Mid): pass
X7.Layer=Layer
if hasattr(Y,'Layer'): Y.Layer=Layer
def test():
    torch.manual_seed(0);R=lambda *s:torch.randn(*s);w=.5+torch.rand(H,K);ml=[0,1,2,3,5];n=5;mode=torch.tensor(ml).float().view(-1,1,1,1);two=torch.zeros(n,H,1,1).bool();two[:,:9]=True;qm=torch.where(two,3.,7.);psi=Y.psi32(3,'cpu');t=torch.tensor(9);z=torch.zeros(n,1,1,1)
    one=lambda x:x[:1].expand(n,*x.shape[1:]).clone();M=one(R(n,H,K,6)@R(n,H,6,V)*.1+R(n,H,K,V)*.05);P,U=one(fp8(R(n,H,8,K)*.05)),one(fp8(R(n,H,8,V)));y=tuple(one(v) for v in(R(n,1,16,K).bfloat16(),R(n,1,16,K).bfloat16(),R(n,1,H,V).bfloat16(),torch.log(1-.1*torch.rand(n,1,H)),torch.rand(n,1,H).bfloat16()))
    r0,c0=grid(M,w,two,qm);M=r0*c0*near(M/r0/c0,two,qm);kp=torch.ones(H).bool();a=each(M,P,U,*y,w,two,qm,mode,r0.expand(n,H,K,V),c0,kp);d=torch.tensor([0.,1.,0.,1.,1.]).view(-1,1,1,1);b=X17.each(M,P,U,*y,w,two,qm,z.bool(),d,psi,t)
    for i in(0,1): assert all(torch.equal(p[i],q[i]) for p,q in zip(a[:4],b[:4])),('row',ml[i],'is not hy417')
    e=each(M,P,U,*y,w,two,qm,mode,r0.expand(n,H,K,V),c0,~kp);assert torch.equal(e[0][2],b[0][0]) and torch.equal(e[0][3],b[0][1]),'without keep G is P, H is A'
    yz=(y[0],y[1],y[2],y[3],torch.zeros_like(y[4]));Uz=U*0;f=each(M,P,Uz,*yz,w,two,qm,mode,r0.expand(n,H,K,V),c0,kp);x2=y[3][:,0].float().exp()[...,None,None];assert torch.allclose(f[0][2],M[2]*x2[2],rtol=1e-6) ,'nothing written: the kept grid must give the codes back';print('pure decay, relative change of the matrix: plain %.2e, kept grid %.2e'%tuple(float((f[0][i]-M[i]*x2[i]).norm()/M[i].norm()) for i in(0,2)))
    assert torch.equal(a[2][4][:,7],y[2][4,0].float()) and not torch.equal(a[2][0][:,7],a[2][4][:,7]);print('TEST OK')
if __name__=='__main__':
    if sys.argv[1]=='test': test();sys.exit()
    n=sys.argv[2];J=json.load(open(Y.A_+f'E-0191/specs/{n}.json'));assert len(J['rows'])==1
    if not os.environ.get('EAGER'): F[0]=torch.compile(each,dynamic=False)
    X7.replay(n);ST=X17.ST;nm=[a for r in '19' for a in X0.Grp(r,[a for a in J['arms'] if a.endswith('/'+r)],'cpu').names if any(x.endswith('/'+r) for x in J['arms'])];L=sorted({k[0] for k in ST});I=sorted({k[1] for k in ST})
    st=np.concatenate([np.concatenate([ST[j,i].cpu().numpy() for j in L],1) for i in I],0);assert st.shape[:2]==(len(nm),768),(st.shape,nm);np.savez_compressed(Y.A_+f'E-0194/b/{n}.jsonl.st417.npz',st=st,arms=nm)
    for a,x in zip(nm,st): print(a,'by window: |E|^2/|S|^2',np.round(np.nanmedian(x[...,0]/x[...,2],0),4).tolist(),'| read error',np.round(np.nanmedian(x[...,5]/x[...,7],0),4).tolist())
    print('kept share by arm',(KEPT[0]/(KEPT['n'])).tolist(),nm);print('[hy418] DONE',flush=True)
