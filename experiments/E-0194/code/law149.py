"""law149.py (GPU; step 149, LAW CHECK): the law of one write of a plan WITH the extra loss of old content = brn12_191.py (its measure and brn11_191.py's text, not edited) + the scaling of rcmp78.py in every step (meta.res, meta.gate = 0: on throughout; res NONE: off throughout, then = brn12_191.py).
The true target stays T* = A(M0) + E of the matrix M0 stored BEFORE the scaling. The kernel's target is T = A(Y) + E with Y = the scaled matrix it decoded (cmp191's BUF Y), so T* = T + A(M0 - Y); em = stored - T*. Then a, b, c hold the extra loss: 1 + a* = (1 + a)(1 + x). Out OUT.gain.npz as brn12_191.py
usage, env as brn12_191.py (plan and constants by E168_PLAN, E191_CMP)"""
import os,sys,json,numpy as np
D0=os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..','E-0191','code'));sys.path.insert(0,D0)
import cmp191 as CM,torch
CM.KEEP_T=True;BN_=CM.BN;arg0=lambda n:sys.argv[sys.argv.index(n)+1];Rw=json.load(open(arg0('--spec')))['rows'];rs={x['meta']['res'] for x in Rw};assert len(rs)==1 and all(x['meta']['gate']==0 for x in Rw);rs=rs.pop()
X=np.zeros((24,32),np.float32) if rs=='NONE' else np.load(os.path.join(os.path.dirname(CM.coef_path('A2')),'RES78.npz'))[rs].astype(np.float32);assert (X<=0).all();FA={};inst0=BN_.install;cnt=[0]
def install():
    inst0();s0=BN_.ls126.step_ls;assert s0 is CM.step_cmp
    def step(GS,s,j,qc,kc,vc,gc,bc,o,L,d,*a):
        x=d['aux']
        if j not in FA:
            f=torch.zeros(x.shape[1],device=x.device)
            for h,(b,co,ao,nb,na) in enumerate(L.heads): nr=128*128//32 if b==2 else 128;f[ao+nr:ao+na]=float(X[j,h])
            FA[j]=f;cnt[0]+=1
        if rs!='NONE': x.copy_(x.float().mul_(1+FA[j]))
        return s0(GS,s,j,qc,kc,vc,gc,bc,o,L,d,*a)
    BN_.ls126.step_ls=step
BN_.install=install
f=os.path.join(D0,'brn11_191.py');src=open(f).read()
for a,b in(("c['T'].copy_(SS.reshape(-1)[","c['Y']=c.get('Y',None) if c.get('Y',None) is not None else torch.zeros_like(c['T']);c['Y'].copy_(CM.BUF['Y'].reshape(-1)[:N * H * 128 * 128].view(N, H, 128, 128)[0::3]);c['T'].copy_(CM.BUF['T'].reshape(-1)["),("T = c['T']; m0 = M0[j];","m0 = M0[j]; T = c['T'] + hou(m0 - c['Y']);")): assert src.count(a)==1,('brn11_191.py has changed',a);src=src.replace(a,b)
exec(compile(src,f,'exec'),globals())
CM.finish(arg('--out'));assert cnt[0]==24;print(f'[law149] extra loss {rs}, sum {X.sum():.2f}, on in every write',flush=True)
