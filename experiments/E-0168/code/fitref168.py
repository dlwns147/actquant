"""E-0168: prompt-end state encode = the frozen reference's own Triton fit (ref163.fit_parts), in statecodecs.fit_codes' return format
(recon, z, r_full, c [B,H,1,V], integer). Width-32 heads pass through as fp32 (as engine98y.fit_codes32)."""
import torch
import ref163 as _RF


def fit_codes_ref(x, bits, w, group=32, u=None):
    assert u is None
    x = x.float().contiguous(); b = bits.to(x.device); b32 = (b == 32)
    dec, rf, cc, zz = _RF.fit_parts(x, torch.where(b32, torch.full_like(b, 16), b).int().contiguous(), w.to(x.device).float().contiguous(), group)
    integer = (b != 16)[None, :, None, None]
    dec = torch.where(b32.to(dec.device)[None, :, None, None], x, dec)
    return dec, zz, rf, cc[:, :, None, :], integer
