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


# ---- E-0175: the two published rounding rules on the width-2 grid {-3,-1,1,3} s (DM = 5 Weyl dither arXiv 2609.39185, DM = 6 plain stochastic rounding) --------------------
# Paper rule (Q_u(x) = s floor(x/s + u), eq. 2): u_{r,c,t} = { o_{r,c} + t alpha },  alpha = phi - 1,
#   o_{r,c} = { 0.7548776662 (r+1) + 0.5698402910 (c+1) + 0.1234567 l + 0.3141592 sigma }  (2-D R2 offsets, layer l, seed sigma = 0),
#   hardware form (Appendix B): 32-bit accumulator (A (r+1) + B (c+1) + L l + S sigma + t Phi) mod 2^32, u = (top 24 bits) / 2^24, Phi = 2654435769, A,B,L = constants * 2^32.
#   Encode only; decode is plain  x = s z  (nothing is subtracted).  Grid step in y = x/s units is 2 (levels -3,-1,1,3): k = clamp(floor((y + 3)/2 + u), 0, 3), z = 2k - 3.
#   Mapping to our state tile: l = layer, r = head*128 + K-row i (0-based, within the layer), c = V-column j, t = encode count of the sequence (as E-0170), sigma = 0.
# DM 6 (plain SR, NVIDIA Nemotron 3 / arXiv 2611.01864): same encode with u iid uniform from the counter hash of E-0170 iid:  u = (H(key ^ s) >> 8) 2^-24, s = H(seed ^ H(t + 0x1234567)).
A_W = round(0.7548776662 * 2 ** 32); B_W = round(0.5698402910 * 2 ** 32); L_W = round(0.1234567 * 2 ** 32); PHI_W = 2654435769


def u_weyl(t, key):
    """key = ((layer*64 + head)*128 + i)*128 + j (int64 tensor); returns u in [0,1) fp32 (exact), arithmetic mod 2^32"""
    R = key >> 7; c1 = (key & 127) + 1; lay = R >> 13; r1 = (R & 8191) + 1
    P = (r1 * A_W + c1 * B_W + lay * L_W + t * PHI_W) & M32
    return (P >> 8).float() * (2.0 ** -24)


def u_iid(t, key, seed): return dither_iid(t, key, seed) + 0.5


def z_uni(U, s, u):
    """published rule on the grid: z = 2 clamp(floor((y + 3)/2 + u), 0, 3) - 3, y = U / s (0 where s = 0); same fp32 operation order as the kernel"""
    y = torch.where(s != 0, U / s, torch.zeros_like(U))
    return (2 * torch.floor((y + 3.0) * 0.5 + u) - 3).clamp(-3, 3)


def dec_mode(DM, s, z, d):
    """decode of stored levels z: DM 1/2 subtractive (s clamp(z - 2d, -3, 3)); DM 5/6 plain s z"""
    return s * (z - 2 * d).clamp(-3, 3) if DM in (1, 2, 7) else s * z      # E-0180: DM 7 (weylsd) subtracts


def enc_mode(DM, U, s, d):
    """(z, decoded) of the width-2 encode for DM 1 quad / 2 iid (d = phase in [-1/2, 1/2)) / 5 Weyl / 6 SR (u = d + 1/2)"""
    z = z_uni(U, s, d + 0.5) if DM in (5, 6, 7) else z_sub(U, s, d)      # E-0180: DM 7 uses the DM 5 encoder
    return z, dec_mode(DM, s, z, d)


def z_sub(U, s, d):
    y = torch.where(s != 0, U / s, torch.zeros_like(U))
    return (2 * torch.floor((y + 2 * d) * 0.5) + 1).clamp(-3, 3)


def s_uni(U, s, u): return s * z_uni(U, s, u)
