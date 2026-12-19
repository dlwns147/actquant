"""E-0170: subtractive-dither phases, 32-bit integer arithmetic with exact wrap-around (torch reference; the Triton kernel uses the same formulas on uint32).
Formulas (all arithmetic mod 2^32):
  key(layer, head, i, j) = ((layer * 64 + head) * 128 + i) * 128 + j                          (heads < 64, K = V = 128)
  H(x)   = lowbias32: x ^= x >> 16; x *= 0x7FEB352D; x ^= x >> 15; x *= 0x846CA68B; x ^= x >> 16
  psi    = H(H(key) ^ 0xA5170001)                                                              (never stored)
  quad:  P_t = (t*t * 0x9E3779B9 + t * psi) mod 2^32 ;  d = (P_t >> 8) * 2^-24 - 1/2            (phi * 2^32 = 0x9E3779B9; t = encode count of the sequence, from 0)
  iid:   s = H(seed ^ H(t + 0x1234567)) ; u = H(key ^ s) ;  d = (u >> 8) * 2^-24 - 1/2        (seed = sequence seed)
  encode: z = level of {-3,-1,1,3} nearest to y + 2d, y = U / s (0 where s = 0), s = rf*c:  z = clamp(2*floor((y+2d)/2)+1, -3, 3)
  decode: x = s * clamp(z - 2d, -3, 3)
d is in [-1/2, 1/2 - 2^-24], exact in fp32."""
import torch
M32 = 0xFFFFFFFF
PHI32 = 0x9E3779B9


def H(x):
    x = x & M32
    x = x ^ (x >> 16); x = (x * 0x7FEB352D) & M32
    x = x ^ (x >> 15); x = (x * 0x846CA68B) & M32
    x = x ^ (x >> 16)
    return x


def keys(layer, heads, K, V, dev):
    h = heads.to(dev).long()[:, None, None]; i = torch.arange(K, device=dev)[None, :, None]; jj = torch.arange(V, device=dev)[None, None, :]
    return ((layer * 64 + h) * 128 + i) * 128 + jj


def psi32(key): return H(H(key) ^ 0xA5170001)


def to_d(P): return (P >> 8).float() * (2.0 ** -24) - 0.5


def dither_quad(t, psi):
    P = ((t * t * PHI32) & M32) + ((t * psi) & M32)
    return to_d(P & M32)


def dither_iid(t, key, seed):
    s = H(seed ^ int(H(torch.tensor(t + 0x1234567, dtype=torch.int64)).item()))
    return to_d(H(key ^ s))


def enc_dec(U, s, d):
    """U [n,H,K,V] fp32, s = rf*c same shape (or broadcast), d [H,K,V]: decoded value of the dithered encode."""
    y = torch.where(s != 0, U / s, torch.zeros_like(U))
    z = (2 * torch.floor((y + 2 * d) / 2) + 1).clamp(-3, 3)
    return s * (z - 2 * d).clamp(-3, 3)


# ---- E-0173: SR-q (DM = 3) and the phase-independent decode B2 (DM = 4) --------------------------------------------------------------
# SR-q: y = clamp(U/s, -3, 3), s = rf*c (unchanged fit, 0 where s = 0); l = min(2 floor((y+3)/2) - 3, 1); r = (y - l)/2 in [0, 1]; u = (P_t >> 8) 2^-24 with quad's P_t
#       z = l + 2 if u < r else l; decode x = s z (plain nearest decode, no phase).  E[z] = y, zero variance when y is a level.
# B2:   encode = quad (z = clamp(2 floor((y + 2d)/2) + 1, -3, 3), d = quad phase of t); decode x = s z (no -2d, no clamp).
def u_quad(t, psi):
    P = ((t * t * PHI32) & M32) + ((t * psi) & M32)
    return ((P & M32) >> 8).float() * (2.0 ** -24)


def z_srq(U, s, u):
    y = torch.where(s != 0, U / s, torch.zeros_like(U)).clamp(-3, 3)
    l = (2 * torch.floor((y + 3) * 0.5) - 3).clamp(max=1)
    r = (y - l) * 0.5
    return torch.where(u < r, l + 2, l)


def z_sub(U, s, d):
    y = torch.where(s != 0, U / s, torch.zeros_like(U))
    return (2 * torch.floor((y + 2 * d) * 0.5) + 1).clamp(-3, 3)


def enc_dec_srq(U, s, u): return s * z_srq(U, s, u)


def enc_dec_b2(U, s, d): return s * z_sub(U, s, d)


def dec_mode(DM, s, z, d):
    """decode of stored levels z: DM 1/2 subtractive (s clamp(z - 2d, -3, 3)); DM 3/4 plain s z"""
    return s * (z - 2 * d).clamp(-3, 3) if DM in (1, 2) else s * z


def enc_mode(DM, U, s, d):
    """(z, decoded) of the width-2 encode for DM 1 quad / 2 iid / 3 SR-q (u = d + 1/2) / 4 B2 (quad encode); d = phase in [-1/2, 1/2)"""
    z = z_srq(U, s, d + 0.5) if DM == 3 else z_sub(U, s, d)
    return z, dec_mode(DM, s, z, d)
