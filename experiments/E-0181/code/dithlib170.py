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
import os, torch
R2H = os.environ.get('E181_CODEC', '') == 'r2h'      # E-0181: R2H codec on every torch-side encode / decode (prefill piece ends, prompt end, join checks); default off = E-0170 codec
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


def psi32(key):
    if R2H:      # key = (layer * 64 + head) * 16384 + i * 128 + j  ->  psi = blk * 0x9E3779B9 + i * 0xC13FA9A9 + j * 0x91E10DA5 (mod 2^32), as V_R2H.py
        return ((key >> 14) * 0x9E3779B9 + ((key >> 7) & 127) * 0xC13FA9A9 + (key & 127) * 0x91E10DA5) & M32
    return H(H(key) ^ 0xA5170001)


def to_d(P):
    if R2H: return (P >> 9).float() * (2.0 ** -23) - 0.5      # 23 mantissa bits (V_R2H.py: bitcast(0x3F800000 | (P >> 9)) - 1.5)
    return (P >> 8).float() * (2.0 ** -24) - 0.5


def level_y(xf, rf, cc, s):
    """y = x / (rf c) for the dithered level; R2H: 2 * ((x * (0.5 * (1 / rf))) * (1 / c)) (reciprocal products, 0 where rf or c is 0), else IEEE x / s"""
    if not R2H: return torch.where(s != 0, xf / s, torch.zeros_like(xf))
    ri = torch.where(rf != 0, 0.5 * (1.0 / rf), torch.zeros_like(rf)); ci = torch.where(cc != 0, 1.0 / cc, torch.zeros_like(cc))
    return 2.0 * ((xf * ri) * ci)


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
