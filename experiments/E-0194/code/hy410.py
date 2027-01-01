"""hy410.py (container aqrl_e187; step 410, round i39): hy377.py (imported, not edited) + THE ROUNDING ERROR OF THE MATRIX CAUGHT BY THE WAITING WRITES. Qwen3.5-4B, KL to the uncompressed state under the real gradual .50 cuts, KV exact
usage  replay SPEC | test (CPU)
STATE  S = Q(A) + sum_s p_s u_s' : p_s left (key side), u_s right (value side) FP8 vectors of the 8 waiting writes, oldest first. After every encode R = X - Q(X) (X = the matrix with the evicted write in it), l_s = the left vectors before their FP8 coding
ARM    <code>/<rule>, state code nearest everywhere (the rivals' and the method's plain code P)
 P  plain                                       U  plain, never cut
 K  newest write takes it:  p_8 = fp8(l_8 + R u_8 / |u_8|^2), at every encode, a cut included
 W  as K, only at the encode of a cut           L  as K, the oldest waiting write
 E  all eight:  P = fp8(L + (U U' + e I)^-1 U R'), least squares                B  as E, never cut
 V  newest, the other side:  u_8 = fp8(u_8 + R' p_8 / |p_8|^2)                  Z  all eight, the other side
 kept a head only where |R + (L - P)' U|^2 falls (decoded FP8 on both sides); zero vectors skipped. No byte added
 P/9 once in 9 writes, plain (published rule)
NOT the engine: as hy377.py says. e = 1e-4 of the mean of the Gram diagonal
OUT    hy377's file; energy shares by arm and width printed: caught = 1 - |R left| ^2 / |R|^2 for the newest right vector, the newest left one, all eight right, all eight left (before FP8, of every arm's own residual), kept = share of heads x tokens where the correction was taken, err = total squared error after / before it. White noise would give 1/128, 1/128, 8/128, 8/128. LAST LINE '[hy377] DONE'"""
import os,re,sys,json,numpy as np,torch
import hy377 as X7
Y=X7.Y;fp8,bf,phase=Y.fp8,Y.bf,Y.phase;K,V,H=Y.K,Y.V,Y.H
for c in 'KWLEBVZ': X7.CODE[c]=(0,0,0,0)
X7.ORDER='PKWLEVZUB';X7.RX=re.compile(r'^([PKWLEVZUB])/([19])(\+?)$');WI={8:0,6:1,4:2,3:3,2:4};ST={}
def each(M,P,U,q,k,v,g,b,w,two,qm,form,dith,psi,t):
    """hy377.each for codes without RSR and write correction, giving back X and the left vectors before FP8"""
    q,k,v,x2,b=Y.heads(q,k,v,g,b);bk=b[...,None]*k;c=(q*bk).sum(-1);u=x2[...,None]*(q-c[...,None]*k);x2=x2[...,None,None]
    A=x2*(M-bk[...,None]*(k[...,None]*M).sum(-2,keepdim=True));Ap=x2*(P-(P*k[...,None,:]).sum(-1,keepdim=True)*bk[...,None,:]);R=fp8(Ap);Q=q[...,None,:]
    o=bf(c[...,None]*v+(u[...,None]*M).sum(-2)+((P*u[...,None,:]).sum(-1,keepdim=True)*U).sum(-2));o=bf(o+(((R-Ap)*Q).sum(-1,keepdim=True)*U).sum(-2))
    X=A+R[...,0,:,None]*U[...,0,None,:];M,_=X7.enc(X,w,two,qm,form,dith,phase(t,psi),0,None,form,None,0)
    return M,torch.cat([R[...,1:,:],fp8(bk)[...,None,:]],-2),torch.cat([U[...,1:,:],fp8(v)[...,None,:]],-2),o,X,torch.cat([Ap[...,1:,:],bk[...,None,:]],-2)
sq=lambda x:(x*x).sum((-2,-1))
def ls(G,Yy):
    d=G.diagonal(dim1=-2,dim2=-1).mean(-1)[...,None,None];C,_=torch.linalg.cholesky_ex(G+(1e-4*d+1e-20)*torch.eye(8,device=G.device));return torch.cholesky_solve(Yy,C)
def corr(R,L,P,U,kd):
    """R [n, h, K, V], L, P [n, h, 8, K], U [n, h, 8, V], kd = a letter a row -> P, U corrected, stats [n, h, 7]"""
    YR=U@R.transpose(-1,-2);YL=P@R;AR=ls(U@U.transpose(-1,-2),YR);AL=ls(P@P.transpose(-1,-2),YL);nu=(U*U).sum(-1,keepdim=True).clamp_min(1e-30);np_=(P*P).sum(-1,keepdim=True).clamp_min(1e-30)
    P2,U2=P.clone(),U.clone()
    for i,c in enumerate(kd):
        if c in 'KW': P2[i,:,7]=fp8(L[i,:,7]+YR[i,:,7]/nu[i,:,7])
        elif c=='L': P2[i,:,0]=fp8(L[i,:,0]+YR[i,:,0]/nu[i,:,0])
        elif c in 'EB': P2[i]=fp8(L[i]+AR[i])
        elif c=='V': U2[i,:,7]=fp8(U[i,:,7]+YL[i,:,7]/np_[i,:,7])
        elif c=='Z': U2[i]=fp8(U[i]+AL[i])
    T=R+L.transpose(-1,-2)@U;e0=sq(T-P.transpose(-1,-2)@U);e1=sq(T-P2.transpose(-1,-2)@U2);ok=(e1<e0)&torch.isfinite(e1);m=ok[...,None,None];r=sq(R)
    return torch.where(m,P2,P),torch.where(m,U2,U),torch.stack([r,(YR[:,:,7]**2).sum(-1)/nu[:,:,7,0],(YL[:,:,7]**2).sum(-1)/np_[:,:,7,0],(YR*AR).sum((-2,-1)),(YL*AL).sum((-2,-1)),ok.float(),torch.where(ok,e1,e0),e0],-1)
def note(G,i,x,wd,where,hs=None):
    """x [n, h, 8] added to the sums of arm and width"""
    d=ST.setdefault(where,torch.zeros(len(G.names),5,9,device=x.device,dtype=torch.float64));x=torch.cat([x,torch.ones_like(x[...,:1])],-1);d.index_add_(1,wd,torch.nan_to_num(x).double())
class Grp(X7.Grp):
    def __init__(s,rule,names,dev): super().__init__(rule,names,dev);s.kd=''.join(n[0] for n in s.names);s.fo=[i for i,n in enumerate(s.names) if n[0] not in 'UB']
class Layer(X7.Layer):
    def wi(s,G,d): 
        if getattr(s,'_w',None) is None or s._k!=s.wd.tobytes(): s._k=s.wd.tobytes();s._w=torch.tensor([WI[int(x)] for x in s.wd],device=d)
        return s._w
    def lower(s,e):
        o=[m.clone() if G.rule=='1' else None for m,G in zip(s.M,s.G)];super().lower(e);hs=sorted({h for _,x in e for h in x});ix=torch.tensor(hs,device=s.S0.device)
        for i,G in enumerate(s.G):
            if G.rule!='1': continue
            p,u,st=corr((o[i]-s.M[i])[:,ix],s.P[i][:,ix],s.P[i][:,ix],s.Q[i][:,ix],G.kd);f=torch.tensor([c not in 'PUB' for c in G.kd],device=ix.device).view(-1,1,1,1)
            s.P[i]=s.P[i].clone();s.Q[i]=s.Q[i].clone();s.P[i][:,ix]=torch.where(f,p,s.P[i][:,ix]);s.Q[i][:,ix]=torch.where(f,u,s.Q[i][:,ix]);note(G,i,st,s.wi(G,ix.device)[ix],'cut')
    def step(s,orig,q,k,v,g,b,kw):
        e=s.cut.get(s.plen+s.n)
        if e: s.lower(e)
        o,s.S0=orig(q[:1],k[:1],v[:1],g=g[:1],beta=b[:1],initial_state=s.S0,output_final_state=True,**kw);O=[o];a=1;do=s.fn==8;B=do.tobytes()
        for i,G in enumerate(s.G):
            y=[x[a:a+G.n] for x in(q,k,v,g,b)];a+=G.n
            if G.rule=='1':
                s.M[i],P,U,o,X,L=EACH[0](s.M[i],s.P[i],s.Q[i],*y,s.w,s.two[i],s.qm[i],G.form,G.dith,s.psi,s.t1);p,u,st=corr(X-s.M[i],L,P,U,G.kd);f=torch.tensor([c not in 'PUW' for c in G.kd],device=p.device).view(-1,1,1,1) if s.n==0 or not hasattr(G,'f') else G.f;G.f=f
                s.P[i],s.Q[i]=torch.where(f,p,P),torch.where(f,u,U);note(G,i,st,s.wi(G,p.device),'write')
            else:
                dm,ix=s.ix.get(B) or s.index(B,s.S0.device);s.M[i],o=X7.FN['adv'](s.M[i],*y,dm)
                if ix is not None: M,_=X7.FN['encf'](s.M[i][:,ix],s.w[ix],s.two[i][:,ix],s.qm[i][:,ix],G.form,G.dith,G.rs2,s.psi[ix],(s.ph[ix]+1)[:,None,None],G.a,None);T=s.M[i].clone();T[:,ix]=M;s.M[i]=T
            O.append(o.to(O[0].dtype)[:,None])
        ix=(s.ix.get(B) or (None,None))[1]
        if ix is not None: s.ph[ix]=s.ph[ix]+1
        s.fn=np.where(do,0,s.fn+1);s.n+=1;s.t1+=1;return torch.cat(O)
EACH=[each];X7.Grp=Grp;X7.Layer=Layer
if hasattr(Y,'Layer'): Y.Layer=Layer
def test():
    """CPU: each = hy377.each bit for bit; corr against a dense least squares; the kept error never larger; white residual gives 1/128 and 8/128; two tokens of a layer, arm P = hy377's own"""
    torch.manual_seed(0);R=lambda *s:torch.randn(*s);n=7;w=.5+torch.rand(H,K);psi=Y.psi32(3,'cpu');t=torch.tensor(9);z=torch.zeros(n,1,1,1);two=torch.zeros(n,H,1,1).bool();two[:,:9]=True;qm=torch.where(two,3.,7.)
    M=R(n,H,K,6)@R(n,H,6,V)*.1+R(n,H,K,V)*.05;P,U=fp8(R(n,H,8,K)*.05),fp8(R(n,H,8,V));y=(R(n,1,16,K).bfloat16(),R(n,1,16,K).bfloat16(),R(n,1,H,V).bfloat16(),torch.log(1-.1*torch.rand(n,1,H)),torch.rand(n,1,H).bfloat16())
    a=each(M,P,U,*y,w,two,qm,z.bool(),z,psi,t);b=X7.each(M,P,U,*y,w,two,qm,z.bool(),z,z.bool(),psi,t,n,None,torch.zeros(H,1,1),torch.zeros(H,1,1),0);assert all(torch.equal(p,q) for p,q in zip(a[:4],b[:4])),'each'
    Rr=a[4]-a[0];p,u,st=corr(Rr,a[5],a[1],a[2],'PKLEVZW');assert torch.equal(p[0],a[1][0]) and torch.equal(u[0],a[2][0])
    for i in range(3): s_=torch.linalg.lstsq(a[2][3,i].T.double(),Rr[3,i].T.double()).solution;c=sq((Rr[3,i].T.double()-a[2][3,i].T.double()@s_));assert abs(float(c)/float(st[3,i,0]-st[3,i,3])-1)<2e-3,(float(c),float(st[3,i,0]-st[3,i,3]))
    T=lambda P_,U_:sq(Rr+a[5].transpose(-1,-2)@a[2]-P_.transpose(-1,-2)@U_);assert (T(p,u)<=T(a[1],a[2])*(1+1e-5)).all();N=R(n,H,K,V);_,_,s2=corr(N,a[5],a[1],a[2],'P'*n);f=(s2[...,1:5].sum((0,1))/s2[...,0].sum()*128).tolist();print('white residual x 128:',np.round(f,2));assert abs(f[0]-1)<.1 and abs(f[2]-8)<.3 and abs(f[3]-8)<.3
    print('kept',st[...,5].mean(1).tolist());print('error after / before',(st[...,6].sum(1)/st[...,7].sum(1)).tolist());print('TEST OK')
if __name__=='__main__':
    if sys.argv[1]=='test': test();sys.exit()
    # hy377 compiles FN and runs its own warm-up on hy377.each; ours is compiled at its first call
    if not os.environ.get('EAGER'): EACH[0]=torch.compile(each,dynamic=False)
    nm=json.load(open(Y.A_+f'E-0191/specs/{sys.argv[2]}.json'))['arms'];X7.replay(sys.argv[2])
    for k,d in ST.items():
        d=d.cpu().numpy();ar=Grp('1',[a for a in nm if a.endswith('/1')],'cpu').names
        for i,a in enumerate(ar):
            for j,wd in enumerate((8,6,4,3,2)):
                r=d[i,j]
                if r[8]>0: print(f'[hy410] {k} {a} {wd} bit: caught newest right {r[1]/r[0]:.4f} newest left {r[2]/r[0]:.4f} eight right {r[3]/r[0]:.4f} eight left {r[4]/r[0]:.4f} | kept {r[5]/r[8]:.3f} err {r[6]/max(r[7],1e-30):.4f} | heads x tokens {int(r[8])}')
    print('[hy410] DONE',flush=True)
