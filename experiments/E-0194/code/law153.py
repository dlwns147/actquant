"""law153.py (GPU; step 150, law of KD's codec) = brn12_191.py's measure (brn11_191.py's text, not edited) with the doubled decay of joint153.py: in rows with meta dbl = 1 every head's log decay is gc * 2 in the kernels of the step.
OUT.gain.npz: gram = law against the ORIGINAL decay's target T* = A(M0) + E (brn11 keeps the undoubled gc), so the doubled decay shows in a; gram2 = against the doubled target A(A...) with g^2 (dbl = 0: gram2 = gram), so a, b, c there are the codec's own error.
No extra loss (meta.gate = 0, res NONE). usage, env as law149.py (plan and constants by E168_PLAN, E191_CMP)"""
import os,sys,json,numpy as np
D0=os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..','E-0191','code'));sys.path.insert(0,D0)
import cmp191 as CM,torch
CM.KEEP_T=True;BN_=CM.BN;arg0=lambda n:sys.argv[sys.argv.index(n)+1];Rw=json.load(open(arg0('--spec')))['rows'];ds={x['meta']['dbl'] for x in Rw};assert len(ds)==1 and all(x['meta']['res']=='NONE' for x in Rw);DBL=bool(ds.pop());inst0=BN_.install;GB={};cnt=[0]
def install():
    inst0();s0=BN_.ls126.step_ls;assert s0 is CM.step_cmp
    def step(GS,s,j,qc,kc,vc,gc,bc,*a):
        if j not in GB: GB[j]=torch.empty_like(gc);cnt[0]+=1
        g=GB[j];g.copy_(gc);g.mul_(2 if DBL else 1)
        return s0(GS,s,j,qc,kc,vc,g,bc,*a)
    BN_.ls126.step_ls=step
BN_.install=install
f=os.path.join(D0,'brn11_191.py');src=open(f).read()
for a,b in(("c['T'].copy_(SS.reshape(-1)[","c['Y']=c.get('Y',None) if c.get('Y',None) is not None else torch.zeros_like(c['T']);c['Y'].copy_(CM.BUF['Y'].reshape(-1)[:N * H * 128 * 128].view(N, H, 128, 128)[0::3]);c['T'].copy_(CM.BUF['T'].reshape(-1)["),
    ("T = c['T']; m0 = M0[j];","m0 = M0[j]; g2_ = ga if DBL else torch.ones_like(ga); T = c['T'] - g2_ * hou(c['Y']) + hou(m0);"),
    ("V4 = [m0, Dd, E, em]","V4 = [m0, Dd, E, em]; V5 = [m0, g2_ * AA - m0, E, em - (g2_ - 1) * AA]"),
    ("G['gram'][:, z, :, x, y] += q(V4[x], V4[y])","G['gram'][:, z, :, x, y] += q(V4[x], V4[y]); G['gram2'][:, z, :, x, y] += q(V5[x], V5[y])"),
    ("G['sum'] = torch.zeros(","G['gram2'] = nz(4, 4); G['sum'] = torch.zeros("),("gram=G['gram'].cpu().numpy(),","gram=G['gram'].cpu().numpy(), gram2=G['gram2'].cpu().numpy(),")):
    assert src.count(a)==1,('brn11_191.py has changed',a);src=src.replace(a,b)
if __name__=='__main__':
    exec(compile(src,f,'exec'),globals())
    CM.finish(arg('--out'));assert cnt[0]==24;print(f"[law153] log decay x {2 if DBL else 1} in every write",flush=True)
