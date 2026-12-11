"""p2: switch the Hadamard rotation off in the accepted engine without editing it. hyb93hp.hadamard(n, dev) is the only source of the rotation
(rot(), EnginePK.attend, EnginePKQ.attend, PKSliceQ.join call it through the hyb93hp module global / HP.hadamard); it now returns the identity.
rot(x) = (x.float() @ I).to(x.dtype) = x bitwise, q @ I = q.float(), o @ I.t() = o. Everything else (quantiser, kernels, sampler, window) is unchanged."""
import torch, hyb93hp as HP
_I = {}
def _eye(n, dev):
    k = (n, str(dev))
    if k not in _I: _I[k] = torch.eye(n, device=dev)
    return _I[k]
HP.hadamard = _eye
