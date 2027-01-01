"""hy412.py (round i40, the codec looked at by the lead): hy410.py / hy377.py imported, not edited. usage replay SPEC | test
GGA+PW's column scale c starts at the largest entry / top code and is fitted ONCE by least squares on those codes. At 2 and 3 bit the start is far too coarse: on white input the error share is .203 / .077 after one fit, .130 / .059 after four more, .127 / .055 after eight more (ideal 4 levels .119). Alternating fits are an old tool (Lloyd; HQQ), NOT ours: this asks what the codec in use loses by stopping at one
ARM /1  P one fit | I two more | J eight more, at every width and every encode, prompt and cuts included
READING FROZEN 2027-01-01 20:3x before output, KL / P, 8 long texts, simultaneous: I or J <= .90 with the interval below 1 = a shared repair of the codec for ALL arms (told to the user before use, it departs from the published code), no claim; else the codec stays"""
import sys,re,torch
import hy410 as Z
X7,Y,H=Z.X7,Z.Y,Z.H;hf=Y.hf;penc=X7.enc
def fit(X,w,two,qm,it):
    wb=w[...,None];m=X.abs();r=torch.where(two,hf((m.unflatten(-1,(4,32)).mean(-1).clamp_min(1e-20)/wb).sqrt()).repeat_interleave(32,-1),hf((m.mean(-1,keepdim=True).clamp_min(1e-20)/wb).sqrt()));nr=lambda y:torch.where(two,torch.where(y>=0,1.,-1.)*torch.where(y.abs()>=2,3.,1.),torch.maximum(torch.minimum(torch.round(y),qm),-qm));c=Y.refit(X,wb,r,qm,nr);o=[]
    for i in range(max(it)+1):
        if i in it: o.append(r*c*nr(X/r/c))
        v=r*nr(X/r/c);wv=wb*wb*v;den=(wv*v).sum(-2,keepdim=True);c=hf(torch.where(den>0,(wv*X).sum(-2,keepdim=True)/den.clamp_min(1e-30),c))
    return o
def enc(X,w,two,qm,form,dith,*a):
    """dith (no dither arm here) carries the number of further fits of a row: 0, 2, 8"""
    o,e=penc(X,w,two,qm,form,torch.zeros_like(dith),*a);b,c=fit(X,w,two,qm,(2,8));return torch.where(dith==2,b,torch.where(dith==8,c,o)),e
X7.enc=enc;X7.CODE.update(I=(0,0,0,2),J=(0,0,0,8));X7.ORDER='PIJU';X7.RX=re.compile(r'^([PIJU])/([1])(\+?)$')
class Layer(Z.Layer.__mro__[1]):
    def step(s,orig,q,k,v,g,b,kw):
        e=s.cut.get(s.plen+s.n)
        if e: s.lower(e)
        o,s.S0=orig(q[:1],k[:1],v[:1],g=g[:1],beta=b[:1],initial_state=s.S0,output_final_state=True,**kw);O=[o];a=1
        for i,G in enumerate(s.G): y=[x[a:a+G.n] for x in(q,k,v,g,b)];a+=G.n;s.M[i],s.P[i],s.Q[i],o,_,_=E1[0](s.M[i],s.P[i],s.Q[i],*y,s.w,s.two[i],s.qm[i],G.form,G.dith,s.psi,s.t1);O.append(o.to(O[0].dtype)[:,None])
        s.fn=__import__('numpy').where(s.fn==8,0,s.fn+1);s.n+=1;s.t1+=1;return torch.cat(O)
E1=[Z.each];X7.Layer=Layer;X7.Grp=Z.Grp.__mro__[1]
if __name__=='__main__':
    if sys.argv[1]=='test':
        torch.manual_seed(0);X=torch.randn(3,H,128,128);w=.5+torch.rand(H,128);d=torch.tensor([0.,2.,8.]).view(-1,1,1,1);z=torch.zeros(3,1,1,1);p=torch.zeros(H,128,128)
        for b in(2,3,4,8):
            two=torch.full((3,H,1,1),b==2);qm=torch.full((3,H,1,1),3. if b==2 else 2.**(b-1)-1);a=enc(X,w,two,qm,z.bool(),d,p,0,None,z.bool(),None,0)[0];o=penc(X,w,two,qm,z.bool(),z,p,0,None,z.bool(),None,0)[0];assert torch.equal(a[0],o[0]);print(b,'bit, error share by row',[round(float(((a[i]-X[i])**2).sum()/(X[i]**2).sum()),5) for i in range(3)])
        print('TEST OK');sys.exit()
    E1[0]=torch.compile(Z.each,dynamic=False);X7.replay(sys.argv[2]);print('[hy410] DONE',flush=True)
