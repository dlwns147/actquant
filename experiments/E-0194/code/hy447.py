"""hy447.py (container aqrl_e187; step 447, round i62, Gemini's cause): hy418b.py's replay (imported, not edited) with ONE value channel a head kept exact in the matrix. An ideal form, not a code of equal bytes.
usage  replay SPEC | test (CPU)
ARMS of 'every write' (/1); P/9 = once in 9 writes, as before
 P  plain: the whole matrix coded again at every token
 L  as P, but the head's LOUDEST value channel (largest column energy of the matrix before the encode) stays as it is, at tokens and at width cuts
 C  control: the SECOND loudest channel stays exact in its place
 J  the reverse: only the loudest channel is coded, the 127 others stay exact
The eight waiting writes are coded as in P in every arm (FP8, every token). STATS, OUT as hy417 with 447; printed: share of tokens at which the loudest channel is the one of the token before
LAST LINE '[hy447] DONE'"""
import sys,json,os,re,numpy as np,torch
import hy418b as X18
X17,X0,X7,Y=X18.X17,X18.X0,X18.X7,X18.Y;fp8,bf=Y.fp8,Y.bf;K,V,H=Y.K,Y.V,Y.H;grid,near=X18.grid,X18.near
MODE=dict(P=0,L=1,C=2,J=3);X7.CODE.update({c:(0,0,0,m) for c,m in MODE.items()});X7.ORDER='PLCJ';X7.RX=re.compile(r'^([PLCJ])/([19])(\+?)$')
def mix(X,M,mode):
    """X before, M after the encode [n, h, K, V]; mode [n, 1, 1, 1] -> what is stored, one-hot of the loudest channel [n, h, 1, V]"""
    i=(X*X).sum(-2).topk(2,-1).indices;e=torch.nn.functional.one_hot(i,V).to(torch.bool);l,c=e[...,0,:][...,None,:],e[...,1,:][...,None,:]
    return torch.where(((mode==1)&l)|((mode==2)&c)|((mode==3)&~l),X,M),l.float()
def each(M,P,U,q,k,v,g,b,w,two,qm,mode,r0,c0,keep):
    """hy418b.each, rows P, with mix; c0 = the loudest channel of the token before"""
    q,k,v,x2,b=Y.heads(q,k,v,g,b);bk=b[...,None]*k;c=(q*bk).sum(-1);u=x2[...,None]*(q-c[...,None]*k);x2=x2[...,None,None]
    A=x2*(M-bk[...,None]*(k[...,None]*M).sum(-2,keepdim=True));Ap=x2*(P-(P*k[...,None,:]).sum(-1,keepdim=True)*bk[...,None,:]);R=fp8(Ap);Q=q[...,None,:]
    o=bf(c[...,None]*v+(u[...,None]*M).sum(-2)+((P*u[...,None,:]).sum(-1,keepdim=True)*U).sum(-2));o=bf(o+(((R-Ap)*Q).sum(-1,keepdim=True)*U).sum(-2))
    X=A+R[...,0,:,None]*U[...,0,None,:];r,cc=grid(X,w,two,qm);M,l=mix(X,r*cc*near(X/r/cc,two,qm),mode)
    return M,torch.cat([R[...,1:,:],fp8(bk)[...,None,:]],-2),torch.cat([U[...,1:,:],fp8(v)[...,None,:]],-2),o,r0,l,(l==c0).all(-1,keepdim=True)
X18.F[0]=each
class Layer(X18.Layer):
    def lower(s,e):
        o=[m.clone() if G.rule=='1' else None for m,G in zip(s.M,s.G)];super().lower(e)
        for i,G in enumerate(s.G):
            if G.rule=='1': s.M[i]=mix(o[i],s.M[i],G.dith)[0]
X7.Layer=Layer
if hasattr(Y,'Layer'): Y.Layer=Layer
def test():
    torch.manual_seed(0);R=lambda *s:torch.randn(*s);w=.5+torch.rand(H,K);n=4;mode=torch.arange(4.).view(-1,1,1,1);two=torch.zeros(n,H,1,1).bool();two[:,:9]=True;qm=torch.where(two,3.,7.);one=lambda x:x[:1].expand(n,*x.shape[1:]).clone()
    G=R(n,H,K,6)@R(n,H,6,V)*.1+R(n,H,K,V)*.05;G[...,5]*=900;G[...,70]*=100;M=one(G);P,U=one(fp8(R(n,H,8,K)*.05)),one(fp8(R(n,H,8,V)));y=tuple(one(v) for v in(R(n,1,16,K).bfloat16(),R(n,1,16,K).bfloat16(),R(n,1,H,V).bfloat16(),torch.log(1-.1*torch.rand(n,1,H)),torch.rand(n,1,H).bfloat16()))
    r0,c0=torch.ones(n,H,K,V),torch.zeros(n,H,1,V);c0[...,5]=1;kp=torch.ones(H).bool();a=each(M,P,U,*y,w,two,qm,mode,r0,c0,kp);b=X18.each(M,P,U,*y,w,two,qm,mode*0,r0,torch.ones(n,H,1,V),~kp)
    assert all(torch.equal(p[0],q[0]) for p,q in zip(a[:4],b[:4])),'row P is not hy418b';assert all(torch.equal(a[j][i],a[j][0]) for j in(1,2,3) for i in(1,2,3)),'only the matrix may differ';assert a[6].all(),'loudest channel is 5'
    X=each(M,P,U,*y,w,two,qm,mode*0+1,r0,c0,kp)[0];d=lambda p,q:(p!=q).any(-2);D=d(a[0],a[0][:1])
    assert D[1].sum(-1).max()==1 and D[1][:,5].all() and D[2][:,70].all() and D[2].sum(-1).max()==1 and not D[3][:,5].any() and D[3].sum(-1).min()>100
    assert torch.equal(a[0][1][...,5],X[0][...,5]);print('differing channels L C J',[D[i].sum(-1).float().mean().item() for i in(1,2,3)]);print('TEST OK')
if __name__=='__main__':
    if sys.argv[1]=='test': test();sys.exit()
    n=sys.argv[2];J=json.load(open(Y.A_+f'E-0191/specs/{n}.json'));assert len(J['rows'])==1
    if not os.environ.get('EAGER'): X18.F[0]=torch.compile(each,dynamic=False)
    X7.replay(n);ST=X17.ST;nm=[a for r in '19' for a in X0.Grp(r,[a for a in J['arms'] if a.endswith('/'+r)],'cpu').names];L=sorted({k[0] for k in ST});I=sorted({k[1] for k in ST})
    st=np.concatenate([np.concatenate([ST[j,i].cpu().numpy() for j in L],1) for i in I],0);assert st.shape[:2]==(len(nm),768),(st.shape,nm);np.savez_compressed(Y.A_+f'E-0194/b/{n}.jsonl.st447.npz',st=st,arms=nm)
    for a,x in zip(nm,st): print(a,'|E|^2/|S|^2',np.round(np.nanmedian(x[...,0]/x[...,2],0),4).tolist(),'| loud share',np.round(np.nanmedian(x[...,3]/x[...,0],0),3).tolist(),'| read error',np.round(np.nanmedian(x[...,5]/x[...,7],0),4).tolist())
    K9=X18.KEPT;print('loudest channel as at the token before, share by arm',[(K9[0]/K9['n']).tolist()],nm[:4]);print('[hy447] DONE',flush=True)
