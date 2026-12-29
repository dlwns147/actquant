"""chk271f.py (GPU): (1) one write from the SAME stored state through price102.write and price271f.pre / rsrk / post: entries whose stored value differs, by width; the row walk alone on the same input, against price102.rsr
(2) is a long run comparable at all? the old code against the old code with its first state moved by 1e-7: S1 and I after 256 closed-loop writes, beside new against old"""
import sys;sys.argv=['x'];import torch,price271f as F
Q,W,K,V=F.Q,F.W,128,128;torch.manual_seed(0);d='cuda';n=32;T=256;R=lambda *s:torch.randn(*s,device=d);c=Q.sel(Q.Const().rows(5,torch.arange(32,device=d)),W);cc=(c['w'],c['psi'],c['U'],c['h'],c['a'])
k=R(T,n,K);k=k/k.norm(dim=-1,keepdim=True);v=R(T,n,V);q=R(T,n,K)/K**.5;g=.85+.15*torch.rand(T,n,device=d);be=torch.rand(T,n,device=d);do=R(T,n,V);t0=torch.full((n,),300,device=d);S0=R(n,K,V)*.2;L=R(T,n,K,V)
x_=torch.cat([torch.randn(4096,256,device=d)*torch.exp(torch.randn(4096,1,device=d)*6),torch.zeros(1,256,device=d)]);print('own rounding = casts: half',torch.equal(F.Qf.hf(x_),x_.half().float()) if x_.abs().max()<65504 else torch.equal(F.Qf.hf(x_.clamp(-6e4,6e4)),x_.clamp(-6e4,6e4).half().float()),'fp8',torch.equal(F.fp8b(x_),Q.fp8(x_)))
bad=torch.zeros(5,device=d);big=0.;fl=0;S=S0;M=F.narrow(S,c,t0-1);P=torch.zeros(n,8,K,device=d);U=torch.zeros(n,8,V,device=d)
new=lambda M,P,U,S,t:F.pre(M,P,U,S,q[t],k[t],v[t],g[t],be[t],do[t],t0+t,*cc)
for t in range(T):
    M1,P1,U1,e,_,qe=Q.write(M,P,U,k[t],v[t],g[t],be[t],t0+t,W,c);r,o,alt,e0,dl,G,C_,U5,AE,Qe,P2,U2=new(M,P,U,S,t);f=F.rsr(e0,dl,G,C_,U5);M2,s,g2,S2=F.post(o,alt,f,AE,Qe,L[t],S,k[t],v[t],g[t],be[t])
    bad+=((M1-M2).abs()>1e-4*M1.abs().amax((-1,-2),keepdim=True)).float().mean((1,2,3));big=max(big,float((P1-P2).abs().max()),float((U1-U2).abs().max()))
    if t in(0,99): X=o-e0;y=Q.rsr(o,alt,G!=0,X,U5);fl+=int((y!=torch.where(f,alt,o)).sum())
    M,P,U,S=M1,P1,U1,S2
print('one write, share of stored entries that differ, 2 3 4 6 8 bit:',[f'{x:.1e}' for x in(bad/T).tolist()],'| queue differs by',big,'| row walk alone, entries that differ in 2 writes:',fl)
def run(kind,eps=0.):
    S=S0*(1+eps);M=F.narrow(S,c,t0-1);P=torch.zeros(n,8,K,device=d);U=torch.zeros(n,8,V,device=d);s1=0;I=0;GG=0
    for t in range(T):
        nz=lambda y:y*(1+eps*torch.randn_like(y)) if eps else y;M,P,U=nz(M),nz(P),nz(U)
        if kind=='old': M,P,U,e,_,qe=Q.write(M,P,U,k[t],v[t],g[t],be[t],t0+t,W,c);z=L[t]*(e+qe);s=z.sum((-1,-2),dtype=torch.float64);g2=z.square().sum((-1,-2),dtype=torch.float64);S=F.adv(S,k[t],v[t],g[t],be[t])
        else: r,o,alt,e0,dl,G,C_,U5,AE,Qe,P,U=new(M,P,U,S,t);M,s,g2,S=F.post(o,alt,F.rsr(e0,dl,G,C_,U5),AE,Qe,L[t],S,k[t],v[t],g[t],be[t]);s,g2=s.view(5,n),g2.view(5,n)
        s1=s1+s;I=I+s*s;GG=GG+g2
    return s1,I,GG
a,b,p=run('old'),run('new'),run('old',1e-7);r=lambda x,y:[f'{float((x[i]-y[i]).abs().mean()/y[i].abs().mean()):.0e}' for i in range(5)]
for nm,i in(('S1',0),('I',1),('G',2)): print(nm,'mean relative difference by width: new against old',r(b[i],a[i]),'| old against old with 1e-7 noise on what it reads at every write',r(p[i],a[i]),'| sum over heads of I or G, new / old',[round(float(b[i][j].sum()/a[i][j].sum()),4) for j in range(5)])
