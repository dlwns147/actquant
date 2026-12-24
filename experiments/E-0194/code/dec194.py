"""dec194.py = br190.py + the published forgetting (2612.29580, slowest 10 % of heads): log gate - DEC (env E194_DEC, default .0513 = 5 % per write) in the 77 heads of S77 at every generated token, before the kernel, in exact (mode 0) and low-bit rows alike; no bytes. The prompt (prefill) is not touched, as in arm S77. A counter in the graph checks that the change is applied in all 24 layers"""
import os,sys,numpy as np,torch
sys.path.insert(0,'/SSD/actquant_rloop/work/rloop/experiments/E-0190/code')
import br190 as BN
S77=np.load('/SSD/actquant_rloop/E-0191/out/coef/S77_lin.npz')['a']<-.01;assert S77.sum()==77;DEC=float(os.environ.get('E194_DEC','.0513'));ORD={};DL={};b0=BN.EI.build;inst=BN.install;s0=None
def step_dec(GS,s,j,qc,kc,vc,gc,bc,*a):
    if j not in DL: n=gc.numel()//32;DL[j]=(torch.tensor(S77[ORD[j]],device=gc.device).float().mul(-DEC).to(gc.dtype).repeat(n).view(gc.shape),torch.zeros((),device=gc.device));print(f'[dec194] layer {ORD[j]} gate log {tuple(gc.shape)} {gc.dtype} heads {int(S77[ORD[j]].sum())}',flush=True) if ORD[j] in(0,23) else None
    d,c=DL[j];c.add_(1);return s0(GS,s,j,qc,kc,vc,gc+d,bc,*a)
def install():
    global s0;inst();s0=BN.ls126.step_ls;BN.ls126.step_ls=step_dec
def build(*a,**k):
    e,c=b0(*a,**k);st=e.step
    def step(sl,t,m=None):
        if not ORD: ORD.update({j:i for i,j in enumerate(sl.state['S'])});assert len(ORD)==24
        step.n+=1;return st(sl,t,m)
    step.n=0;e.step=step;build.s=step;return e,c
if __name__=='__main__':
    if not any('rsr' in a for x in __import__('json').load(open(sys.argv[sys.argv.index('--spec')+1]))['rows'] for t in x.get('sched',[]) for a in t[1]): s0=BN.ls126.step_ls;BN.ls126.step_ls=step_dec   # exact rows only: br190 does not call install()
    BN.install=install;BN.EI.build=build;BN.main();c=[float(DL[j][1]) for j in DL];print(f'[dec194] layers {len(c)} steps {build.s.n} applied {min(c):.0f} to {max(c):.0f}',flush=True);assert len(c)==24 and min(c)>=build.s.n-2
