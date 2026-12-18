# E-0148 A2 step 1: derivation step-3 input through fq140._gga on CPU (Triton interpreter)
import os, sys
os.environ.setdefault('CUDA_VISIBLE_DEVICES','0')
import numpy as np, torch, triton, triton.language as tl
import triton.runtime.interpreter as I
_o=I._patch_lang_tensor
def _p(t,*a):
    _o(t,*a); t.__index__=lambda self: int(np.asarray(self.handle.data).reshape(-1)[0])
I._patch_lang_tensor=_p
sys.path.insert(0,'/SSD/actquant_rloop/work/rloop/experiments/E-0140/code')
import fq140
@triton.jit
def k(X,W,O,BL,FAST:tl.constexpr):
    B=tl.load(BL)
    kk=tl.arange(0,128); vv=tl.arange(0,128)
    off=kk[:,None]*128+vv[None,:]
    x=tl.load(X+off); w=tl.load(W+kk)
    tl.store(O+off, fq140._gga(x,w,B,128,128,FAST))
rows=np.array([9.0]+[4.515625]*63+[3.75390625]*64,dtype=np.float32)
x=torch.tensor(np.repeat(rows[:,None],128,1)).cuda(); w=torch.ones(128).cuda()
for fast in (1,0):
    o=torch.zeros(128,128).cuda()
    k[(1,)](x,w,o,torch.tensor([2],dtype=torch.int32).cuda(),fast)
    rr=torch.tensor([3.0]+[2.125]*63+[1.9375]*64).cuda()
    cc=(o[0,0]/rr[0]/3).item()
    z=(o/(rr[:,None]*cc)).round().abs()
    init=torch.tensor([3]+[3]*63+[1]*64).cuda()[:,None].expand(128,128)
    up=((z==3)&(init==1)).sum().item(); down=((z==1)&(init==3)).sum().item(); final=z
    cc=(o[0,0]/rr[0]/3).item()
    Ein=(x**2).sum().item(); Eout=(o**2).sum().item()
    print(f"FAST={fast} c={cc!r} (expect 0.81884765625) up={up} down={down} Eratio={Eout/Ein:.5f} normratio={(Eout/Ein)**.5:.5f} sign_ok={bool((o.sign()==x.sign()).all())} abs_codes_uniq={torch.unique(final).tolist()} maxabs_row_dev={float((o-o[:,:1]).abs().max())}")
