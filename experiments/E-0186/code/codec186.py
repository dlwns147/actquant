"""E-0186 addendum B (deployed-style codec): the E-0185 state codec as a torch reference, assembled from EXISTING code, not re-derived.
Reused (sources byte-checked by test186b.py on CPU):
  fit_codes   = E-0067 code/statecodecs.py fit_codes, VERBATIM (lines 47-84). Its one dependency statequant.step_quant._half is not on this
                cluster; _half below is the engine's own (E-0098 gdn98k._half: clamp(2^-24, 65504) -> fp16 -> fp32, = E-0075 common._half).
  dither      = E-0180 code/dithlib170.py (byte copy, the env170_quad.sh engine's): quad subtractive dither (DM 1) on width-2 heads only.
  HX write    = E-0187 code/replay187.py run_chunk 'HX' branch + Codec.qdq + fp8_rows (CPU / torch-cast path) + quad: the deployed layout =
                stored matrix O re-encoded at EVERY write + the 8-slot PW queue (fp8 e4m3 key factor and value, fp32 amax/448 scales; key factors
                transported by A and re-rounded to fp8 each write; the oldest entry rolls into O before the encode).
Known differences from the E-0185 GPU engine (stated, not removed): (1) fit = statecodecs (torch) not fitref168 (Triton ref fit; E-0187
measured isolated level flips, 35 / 2,872 codec events, at fp32 summation-order ties); (2) fp8 = torch cast, not the Triton cast (E-0187 smoke:
0.4 % of queue codes differ at rounding ties); (3) codec weights w = 1 (no per-head plan exists outside Qwen3.5-4B HX1017); (4) uniform width.
GDN only: K = V = 128, heads < 64 (dither key layout), V divisible by the 2-bit group 32. Mamba-2 does not satisfy these (see prereg addendum B)."""
import torch
import dithlib170 as D

GROUP = 32; M = 8
M32 = 0xFFFFFFFF; PHI32 = 0x9E3779B9


def _half(x):
    return x.clamp(2 ** -24, 65504).half().float()


def fit_codes(x, bits, w, group=32, u=None):
    """step_quant.fit with the codes returned. x [B,H,K,V]; bits [H]; w [H,K]. Returns (recon, z, r_full, c, integer)."""
    x = x.float()
    b = bits.to(x.device)
    wb = w.to(x.device)[None, :, :, None]
    integer = (b != 16)[None, :, None, None]
    qmax = (2.0 ** (b.clamp_max(8).float() - 1) - 1)[None, :, None, None].expand(1, -1, x.shape[2], 1).clone()
    r = _half((x.abs().mean(-1, keepdim=True).clamp_min(1e-20) / wb).sqrt())
    r_full = r.expand_as(x).clone()
    two = b == 2
    if two.any():
        xg = x[:, two].reshape(*x[:, two].shape[:-1], -1, group)
        r2 = _half((xg.abs().mean(-1).clamp_min(1e-20) / wb[:, two]).sqrt())
        r_full[:, two] = r2.repeat_interleave(group, -1)
        qmax[:, two] = 3
    y0 = x / r_full
    c = _half(torch.where(integer, y0.abs() / qmax, 0).amax(-2, keepdim=True))

    def encode(cols, uu):
        y = y0 / cols
        if uu is None:
            z = torch.round(y).maximum(-qmax).minimum(qmax)
            if two.any():
                y2 = y[:, two]
                z[:, two] = torch.where(y2 >= 0, 1., -1.) * torch.where(y2.abs() >= 2, 3., 1.)
        else:
            z = torch.floor(y + uu).maximum(-qmax).minimum(qmax)
            if two.any():
                z[:, two] = (2 * torch.floor((y[:, two] + 1) / 2 + uu[:, two]) - 1).clamp(-3, 3)
        return z
    z = encode(c, None)
    vv = r_full * z
    ww = wb.square() * integer
    num = (ww * vv * x).sum(-2, keepdim=True)
    den = (ww * vv.square()).sum(-2, keepdim=True)
    c = _half(torch.where(den > 0, num / den.clamp_min(1e-30), c))
    z = encode(c, u)
    return torch.where(integer, r_full * c * z, x.half().float()), z, r_full, c, integer


def fp8_rows(x, scale16=False):
    """replay187.fp8_rows (torch cast path): amax / 448 scale, e4m3 cast -> decoded values (fp32)"""
    dt = x.dtype; x = x.float(); amax = x.abs().amax(-1); s = amax / 448.0
    if scale16: s = s.to(torch.float16).float()
    safe = torch.where(s > 0, s, torch.ones_like(s)); y = (x / safe[..., None]).clamp(-448.0, 448.0)
    c = y.to(torch.float8_e4m3fn)
    return (c.float() * torch.where(s > 0, safe, torch.zeros_like(safe))[..., None]).to(dt)


def quad(t, psi):
    """replay187.quad = dithlib170.dither_quad for per-state counts t [n] (int64) and psi [n, K, V] (int64)"""
    t = t.long()[:, None, None]
    P = (((t * t) & M32) * PHI32 & M32) + ((t * psi) & M32)
    return ((P & M32) >> 8).float() * (2.0 ** -24) - 0.5


def qdq(x, bits, w, t, psi):
    """replay187.Codec.qdq: x [n, K, V] fp32; bits [n]; w [n, K]; t [n] encode counts; psi [n, K, V] -> decoded [n, K, V]"""
    dt = x.dtype; x = x.float()
    dec, z, rf, c, integer = fit_codes(x[None], bits, w, GROUP, None)
    dec = dec[0].clone(); sp = (rf * c)[0]; two = bits == 2
    if bool(two.any()):
        i2 = two.nonzero()[:, 0]; d = quad(t[i2], psi[i2])
        _, dec2 = D.enc_mode(1, x[i2], sp[i2], d); dec[i2] = dec2
    return dec.to(dt)


class HX:
    """per (layer, row, head) deployed state: O [b, H, K, V], queue P [b, H, M, K], Vq [b, H, M, V] (decoded fp8 values, fp32)."""
    def __init__(s, H, K, V, bits, dev, w=None):
        s.H, s.K, s.V, s.dev = H, K, V, dev
        s.bits = torch.full((H,), int(bits), dtype=torch.long, device=dev)
        s.w = torch.ones(H, K, device=dev) if w is None else w.to(dev).float()
        s.psi = {}; s.st = {}

    def psi_of(s, j):
        if j not in s.psi: s.psi[j] = D.psi32(D.keys(j, torch.arange(s.H), s.K, s.V, s.dev))       # [H, K, V] (= replay187 Codec.psi)
        return s.psi[j]

    def init(s, j, S0):
        b = S0.shape[0]
        s.st[j] = dict(O=S0.float().clone(), P=torch.zeros(b, s.H, M, s.K, device=s.dev), Vq=torch.zeros(b, s.H, M, s.V, device=s.dev))

    def write(s, j, k, v, a, be, t):
        """one deployed write (replay187 'HX' arithmetic, per row): A X = a (X - be k (k^T X)); k, v [b, H, K|V]; a, be [b, H]; t = encode
        phase (int). Returns the new EFFECTIVE stored state O' + sum_m P_m Vq_m^T [b, H, K, V]."""
        st = s.st[j]; O, P, Vq = st['O'], st['P'], st['Vq']
        b = O.shape[0]; n = b * s.H
        O, P, Vq = O.reshape(n, s.K, s.V), P.reshape(n, M, s.K), Vq.reshape(n, M, s.V)
        kB, vB, aB, bB = k.reshape(n, s.K).float(), v.reshape(n, s.V).float(), a.reshape(n).float(), be.reshape(n).float()
        bk = bB[:, None] * kB
        Ap = aB[:, None, None] * (P - bk[:, None, :] * (kB[:, None, :] * P).sum(-1, keepdim=True)); Rv = fp8_rows(Ap)
        kO = torch.einsum('nk,nkv->nv', kB, O)
        om = aB[:, None, None] * (O - bk[:, :, None] * kO[:, None, :]) + Rv[:, 0, :, None] * Vq[:, 0, None, :]
        On = qdq(om, s.bits.repeat(b), s.w.repeat(b, 1), torch.full((n,), int(t), dtype=torch.long, device=s.dev), s.psi_of(j).repeat(b, 1, 1))
        P = torch.cat([Rv[:, 1:], fp8_rows(bk)[:, None]], 1); Vq = torch.cat([Vq[:, 1:], fp8_rows(vB)[:, None]], 1)
        st.update(O=On.reshape(b, s.H, s.K, s.V), P=P.reshape(b, s.H, M, s.K), Vq=Vq.reshape(b, s.H, M, s.V))
        return st['O'] + torch.einsum('bhmk,bhmv->bhkv', st['P'], st['Vq'])

    def set_exact(s, j, rows, S):
        """rows (bool [b]) leave the codec: O = S exactly, empty queue (EX row from t_b)"""
        st = s.st[j]; m = rows[:, None, None, None]
        st['O'] = torch.where(m, S.float(), st['O']); st['P'] = torch.where(m, torch.zeros_like(st['P']), st['P'])
        st['Vq'] = torch.where(m, torch.zeros_like(st['Vq']), st['Vq'])
