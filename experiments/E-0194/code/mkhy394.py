"""mkhy394.py (host, once): hy394.py = hy373.py + rounding kinds z and g (step 394, i31's second question, prior k106)
 z = 2612.29580 App. E, stalls only: nearest, but an entry whose nearest code is the code it already has is rounded stochastically | g = z only where the lost part p (in steps) > (1 - a) / 2, a = the head's own decay gate since its last encode (Gemini, i31)
 'code it already has' = the last coded value on the new grid (row and column scales move a little at each encode), nearest of it = nearest of the new value; the prompt's state: nearest. Both live in the s slots: a masked-out entry gets the draw .5, which is nearest"""
s=open('hy373.py').read()
def r(a,b,n=1):
    global s
    assert s.count(a)==n,(s.count(a),a);s=s.replace(a,b)
r('"""hy373.py (container','"""hy394.py = hy373.py + kinds z (stalls only, 2612.29580 App. E) and g (z where the lost part > (1 - decay) / 2), see mkhy394.py; made by it\nhy373.py (container')
r('def enc(X,w,qm,L,d,Uw,U2,Ur):','''def gate(U,y,yo,step,a,k):
    """k 0 = s: U as it is | 1 = z | 2 = g; y, yo new and stored value on the grid, step = distance of two levels; yo None = first encode, nearest for z, g"""
    if yo is None: return torch.where(k>0,.5,U)
    f=lambda v:torch.floor(v/step+(.5 if step==1 else 1.5));lost=(f(yo)==f(y));return torch.where((k==0)|(lost&((k==1)|((y-yo).abs()/step>(1-a[...,None,None])/2))),U,.5)
def enc(X,w,qm,L,d,Uw,U2,Ur,ko=None,old=None,ret=None):''')
r('if ws: z=torch.cat([z,torch.floor(y[a:]+Uw)])','if ws: z=torch.cat([z,torch.floor(y[a:]+(Uw if ko is None else gate(Uw,y[a:],None if old is None else old[a:nw]/r[a:]/c[a:],1,None if ret is None else ret[a:nw],ko[0])))])')
r('if ts: O.append(sp[a:b]*(((y[a:b]+3)*.5+U2)','if ts: O.append(sp[a:b]*(((y[a:b]+3)*.5+(U2 if ko is None else gate(U2,y[a:b],None if old is None else old[nw+a:nw+b]/sp[a:b],2,None if ret is None else ret[nw+a:nw+b],ko[1])))')
r('def each(M,P,U,q,k,v,g,b,w,qm,L,psi,t,Uw,U2,Ur):','def each(M,P,U,q,k,v,g,b,w,qm,L,psi,t,Uw,U2,Ur,ko=None):')
r('w,qm,L,phase(t,psi),Uw,U2,Ur);return M,torch.cat','w,qm,L,phase(t,psi),Uw,U2,Ur,ko,M,a);return M,torch.cat')
r('def fold(T,q,k,v,g,b,w,qm,L,psi,t,Uw,U2,Ur,do:bool):','def fold(T,q,k,v,g,b,w,qm,L,psi,t,Uw,U2,Ur,do:bool,ko=None,old=None,ret=None):')
r('w,qm,L,phase(t,psi),Uw,U2,Ur);return T,o,ex','w,qm,L,phase(t,psi),Uw,U2,Ur,ko,old,None if ret is None else ret*a);return T,o,ex')
r("RX=re.compile(r'^([nsdr])","RX=re.compile(r'^([nsdrzg])")
r("wide('s'),two('n'),two('s'),","wide('s')+wide('z')+wide('g'),two('n'),two('s')+two('z')+two('g'),")
r("s.dev=dev\n","s.dev=dev;q=[' szg'.index(n[0])-1 for n in s.names if n[0] in 'szg'];kk=lambda x:torch.tensor(x or [0],device=dev).view(-1,1,1,1);s.ko=(kk(q[:s.L[2]]),kk(q[s.L[2]:])) if any(q) else None\n")
r('*s.draws(g),torch.zeros(1,H,K,8,device=s.dev))[0]','*s.draws(g),torch.zeros(1,H,K,8,device=s.dev),s.ko)[0]')
r("s.M=[g.start(s.S0,s.w,s.psi,s.t1-1,gen) for g in G]","s.M=[g.start(s.S0,s.w,s.psi,s.t1-1,gen) for g in G];s.old=[m.clone() for m in s.M];s.ra=[torch.ones(g.n,H,device=d) for g in G]")
r('*G.draws(s.gen),s.U)\n','*G.draws(s.gen),s.U,G.ko)\n')
r("            else: s.M[i],o,ex=FOLD(s.M[i],*y,s.w,G.qm,G.L,s.psi,s.t9,*(G.draws(s.gen) if f else(None,None)),s.U,f)\n","""            else:
                s.M[i],o,ex=FOLD(s.M[i],*y,s.w,G.qm,G.L,s.psi,s.t9,*(G.draws(s.gen) if f else(None,None)),s.U,f,G.ko,s.old[i],s.ra[i])
                if G.ko is not None:
                    s.ra[i]=torch.ones_like(s.ra[i]) if f else s.ra[i]*y[3][:,0].float().exp()
                    if f: s.old[i]=s.M[i].clone()
""")
r('*G_.draws(g),U)[0]','*G_.draws(g),U,G_.ko)[0]')
r('n0,*d,U) if do is None else f[1](M,*y,w,G_.qm,G_.L,psi,n0,*d,U,do))','n0,*d,U,G_.ko) if do is None else f[1](M,*y,w,G_.qm,G_.L,psi,n0,*d,U,do,G_.ko,M*.99,torch.full((n,H),.97,device=dev)))')
s=s.replace("[hy373] DONE","[hy394] DONE")
r("chk(torch.equal(f('n4/1'),f('n4/1+'))","tgate();chk(torch.equal(f('n4/1'),f('n4/1+'))")
r('def tot(L,G,n):','''def tgate():
    """gate against a loop written apart: stall, threshold, all else nearest; 4 and 2 bit"""
    torch.manual_seed(5);w=.5+torch.rand(H,K);d=phase(torch.tensor(9),psi32(3,'cpu'))
    for b in(4,2):
        G=Grp('1',[f'{k}{b}/1' for k in 'nszg'],'cpu');B=(torch.randn(1,H,K,6)@torch.randn(1,H,6,V))*.3+torch.randn(1,H,K,V)*.2;U=torch.rand(3,H,K,V);Z=lambda X,old=None,a=None:enc(X.expand(4,-1,-1,-1),w,G.qm,G.L,d,U if b>2 else None,U if b==2 else None,torch.zeros(H,K,8),G.ko,old,a)[0]
        M=Z(B);chk(torch.equal(M[0],M[2]) and torch.equal(M[0],M[3]) and not torch.equal(M[0],M[1]),f'{b} bit, first encode: z, g = nearest, s not');a=torch.rand(4,H)*.3+.7;X=M[0]*.985+.02*torch.randn(H,K,V);O=Z(X[None],M,a);n=O[0]
        # levels of the new grid read off the nearest row's own output: value / smallest step of its column is not needed, only which entries moved
        q=lambda x,sp:(torch.round(x/sp).clamp(-7,7) if b==4 else torch.where(x>=0,1.,-1.)*torch.where((x/sp).abs()>=2,3.,1.))
        wb=w[...,None]
        if b==4: r_=hf((X.abs().mean(-1,keepdim=True).clamp_min(1e-20)/wb).sqrt());near=lambda y:torch.round(y).clamp(-7,7);c=refit(X[None],wb,r_[None],torch.tensor(7.),near)[0]
        else: r_=hf((X.abs().unflatten(-1,(4,32)).mean(-1).clamp_min(1e-20)/wb).sqrt()).repeat_interleave(32,-1);c=refit(X[None],wb,r_[None],3.,lambda y:torch.where(y>=0,1.,-1.)*torch.where(y.abs()>=2,3.,1.))[0]
        sp=r_*c;st=1 if b==4 else 2;lost=q(M[0],sp)==q(X,sp);p=((X-M[0])/sp).abs()/st
        for i,k in((2,'z'),(3,'g')):
            on=lost&((k=='z')|(p>(1-a[i][:,None,None])/2));want=torch.where(on,O[1]*0+sp*((torch.floor(X/sp+U[i-1]).clamp(-7,7)) if b==4 else ((X/sp+3)*.5+U[i-1]).floor().clamp(0,3)*2-3),n);bad=float(((want-O[i]).abs()>1e-4*sp.abs()).float().mean());chk(bad<2e-3,f'{b} bit {k}: stochastic on {float(on.float().mean()):.3f} of the entries, stalled {float(lost.float().mean()):.3f}, moved off nearest {float((O[i]!=n).float().mean()):.4f}, differs from the loop {bad:.1e}')
def tot(L,G,n):''')
r("ALL=['exact']+[f'{k}{b}/{r}' for r in '19' for b in W for k in 'nsr']","ALL=['exact']+[f'{k}{b}/{r}' for r in '19' for b in W for k in 'nsrzg']")
open('hy394.py','x').write(s)
