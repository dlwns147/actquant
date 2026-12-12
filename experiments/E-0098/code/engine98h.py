"""E-0098 exec_12: engine98g + identity-preserving speed cuts. Import FIRST (before hyb93b), like engine98f / engine98g.
Env switches (each default OFF = engine98g exactly):
  E98H_W4C=1   decode W4 linears at MF rows: w4c12.w4c (bf16 weight cached once per linear; same tiling / dot operands as engine98f's
               _w4mm, so the same bits when the cache equals the in-kernel dequant; unit12 tests it per linear).
  E98H_PRE=1   prefill W4 linears: F.linear(x, cached lin.dense()) instead of recomputing lin.dense() per call (same tensor values,
               same shape / strides -> same cuBLAS call). Needs the 'dense' cache source.
  E98H_SRC     'dense' (default) | 'tri': where the cache comes from (w4c12.SRC).
"""
import os
import torch.nn.functional as F
import engine98g as EG
import engine98f as EF
import engine93hq as Q
import w4c12 as WC

W4C = os.environ.get('E98H_W4C', '0') == '1'
PRE = os.environ.get('E98H_PRE', '0') == '1'
WC.SRC['mode'] = os.environ.get('E98H_SRC', 'dense')
assert not (PRE and WC.SRC['mode'] != 'dense')
MF = EF.MF


def _forward(self, x):
    if EF.ON['w4'] and EF.W4MODE == 'tri' and x.numel() // x.shape[-1] == MF:
        f = WC.w4c if W4C else EF.w4mm
        return f(x.reshape(MF, -1), self).view(*x.shape[:-1], self.out_features)
    return F.linear(x, WC.deqT(self) if PRE else self.dense())


Q.W4Linear.forward = _forward
build = EG.build
EngineG = EG.EngineG
CONFIG = dict(W4C=W4C, PRE=PRE, SRC=WC.SRC['mode'], MF=MF)
