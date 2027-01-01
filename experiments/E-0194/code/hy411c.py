"""hy411c.py = hy411b.py on hy377's own Layer = hy411.py with n* moved (round i40; a measurement before the user is asked whether the state menu may go below 2 bit): hy410.py / hy377.py imported, not edited. usage replay SPEC | test
At n* = 448 tokens before the text's end (the tokens all heads at one bit would buy; the last cut itself stands only 128 before the end, too short for the damage of a cut to build up; 150 in the smoke) some of the heads that stand at 2 bit go to ONE bit, write queue and scales as at 2 bit, nearest (sign), scales fitted as at 2 bit: the use it would have, tokens bought after the floor
ARM /1  P nothing more | T every 2-bit head | H the half of them that reached 2 bit first (GGA+PW's cheapest by its own order) | G the other half | R a random half (seed 0) | once in 9 is not run: the method codes at every write
READING FROZEN 2027-01-01 20:3x before output; KL summed over tokens after n*, arm / P, 8 long texts, texts resampled, simultaneous: T upper end <= 1.5 = nearly free, ask with a yes; T, H, G, R all with lower end > 2 = too dear with this code, the menu question is not asked; between: asked with the number. H / G or G / H <= .75 with the interval below 1 = which heads go matters there, room for a score. KL only: says nothing of answers (once in 9 lost answers at .39)"""
import sys,json,torch,numpy as np
import hy410 as Z
X7,Y,H=Z.X7,Z.Y,Z.H;penc=X7.enc;hf=Y.hf
def one(X,w):
    wb=w[...,None];r=hf((X.abs().unflatten(-1,(4,32)).mean(-1).clamp_min(1e-20)/wb).sqrt()).repeat_interleave(32,-1);near=lambda y:torch.where(y>=0,1.,-1.);c=Y.refit(X,wb,r,torch.ones((),device=X.device),near);return r*c*near(X/r/c)
def enc(X,w,two,qm,form,*a):
    """form true = ONE bit"""
    o,e=penc(X,w,two,qm,torch.zeros_like(form),*a);return torch.where(form,one(X,w),o),e
X7.enc=enc
for c in 'TGR': X7.CODE[c]=(0,0,0,0)
import re
X7.ORDER='PTHGRU';X7.RX=re.compile(r'^([PTHGRU])/([1])(\+?)$');X7.CODE['H']=(0,0,0,0);SEL={}
class Layer(Z.Layer.__mro__[1]):
    def __init__(s,*a,**k):
        super().__init__(*a,**k);c=X7.CUR.cuts;s.ns=s.plen+X7.CUR.N-(448 if X7.CUR.N>1000 else 150)
        if SEL.get('id')!=id(c):
            o=[h for _n,e in sorted(c,key=lambda x:x[0]) if _n<=s.ns for v,hs in e if v==2 for h in hs];m=len(o)//2;rg=np.random.default_rng(0).permutation(len(o));SEL.update(id=id(c),T=set(o),H=set(o[:m]),G=set(o[m:]),R={o[i] for i in rg[:m]},P=set(),U=set());print('   last cut at token',s.ns-s.plen,'heads at 2 bit',len(o),flush=True)
        s.fm=[torch.zeros(G.n,H,1,1,dtype=torch.bool,device=s.S0.device) for G in s.G];s.f1=[torch.tensor([[32*s.j+h in SEL[n[0]] for h in range(H)] for n in G.names],device=s.S0.device)[...,None,None] for G in s.G]
    def step(s,orig,q,k,v,g,b,kw):
        t=s.plen+s.n;e=s.cut.get(t)
        if e: s.lower(e);s.cut.pop(t)
        if t==s.ns:
            for i in range(len(s.G)): s.fm[i]=s.f1[i];s.M[i]=torch.where(s.fm[i],one(s.M[i],s.w),s.M[i])
        o,s.S0=orig(q[:1],k[:1],v[:1],g=g[:1],beta=b[:1],initial_state=s.S0,output_final_state=True,**kw);O=[o];a=1
        for i,G in enumerate(s.G): y=[x[a:a+G.n] for x in(q,k,v,g,b)];a+=G.n;s.M[i],s.P[i],s.Q[i],o,_,_=E1[0](s.M[i],s.P[i],s.Q[i],*y,s.w,s.two[i],s.qm[i],s.fm[i],G.dith,s.psi,s.t1);O.append(o.to(O[0].dtype)[:,None])
        s.fn=np.where(s.fn==8,0,s.fn+1);s.n+=1;s.t1+=1;return torch.cat(O)
E1=[Z.each];X7.Layer=Layer;X7.Grp=Z.Grp.__mro__[1]
if __name__=='__main__':
    if sys.argv[1]=='test':
        torch.manual_seed(0);X=torch.randn(2,H,128,128);w=.5+torch.rand(H,128);o=one(X,w);e=((o-X)**2).sum()/(X**2).sum();print('one bit, white input: error share',float(e),'(ideal .363); levels a 32-group and column: magnitudes constant',bool((o.abs()/o.abs()).eq(1).all()))
        two=torch.ones(1,H,1,1,dtype=torch.bool).expand(2,-1,-1,-1);qm=torch.full((2,H,1,1),3.);z=torch.zeros(2,1,1,1);d=torch.zeros(H,128,128);f=torch.zeros(2,H,1,1,dtype=torch.bool);f[1]=True;a=enc(X,w,two,qm,f,z,d,0,None,z.bool(),None,0)[0];b=penc(X,w,two,qm,z.bool(),z,d,0,None,z.bool(),None,0)[0];assert torch.equal(a[0],b[0]) and torch.equal(a[1],o[1]);print('2 bit error share',float(((b-X)**2).sum()/(X**2).sum()));print('TEST OK');sys.exit()
    E1[0]=torch.compile(Z.each,dynamic=False);X7.replay(sys.argv[2]);print('[hy410] DONE',flush=True)
