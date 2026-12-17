"""E-0143 p1 stage 1 (STB-M1 minimum): L21 h1/h29, widths 2/3/4, calibration trace 0, tokens 1..4096 after the prompt.
Reference S = fp32 recurrence (deployed _fdec kernel at width 32); replay X = deployed GGA+PW decode step (E-0128 code74 fq125 _fdec, queue carried),
prompt-end GGA via _fq MODE 0; inputs (k, v, g, beta) fixed (captured by cap143.py). Per token: norms, radial parts of J = X - Y split into
J_G + J_P + J_N + J_num (stb1 step 3), features. usage: python replay143.py <inputs.npz> <out.npz> [T]"""
import sys, json, time, importlib.util
import numpy as np
import torch

spec = importlib.util.spec_from_file_location('fq74', '/SSD/actquant_rloop/E-0128/code74/fq125.py'); fq = importlib.util.module_from_spec(spec); spec.loader.exec_module(fq)
H, K, V, M = 32, 128, 128, 8
HEADS = [1, 29]; WIDTHS = [2, 3, 4]
dev = 'cuda'
F8 = torch.float8_e4m3fn


def fp8(x):
    """fq125 _fp8 along the last axis -> (decoded codes, scale)."""
    s = x.abs().amax(-1) / 448.0
    safe = torch.where(s > 0, s, torch.ones_like(s))
    c = (x / safe[..., None]).clamp(-448, 448).to(F8)
    return c.float(), torch.where(s > 0, safe, torch.zeros_like(s))


class Codec:
    """one head set at one width; state slot 1 of 2."""

    def __init__(self, width, w):
        self.b, self.w = width, w
        self.ssm = torch.zeros(2, H, V, K, device=dev)
        self.Q = (torch.zeros(2, M, H, K, dtype=torch.uint8, device=dev), torch.zeros(2, M, H, device=dev),
                  torch.zeros(2, M, H, V, dtype=torch.uint8, device=dev), torch.zeros(2, M, H, device=dev))
        self.BW = torch.full((H,), width, dtype=torch.int32, device=dev)
        self.HL = torch.tensor(HEADS, dtype=torch.int32, device=dev)
        self.idx = torch.tensor([1], dtype=torch.int32, device=dev)
        self.o = torch.empty(1, H, V, dtype=torch.bfloat16, device=dev)

    def prompt_end(self, S0):
        self.ssm[1] = S0
        if self.b != 32:
            d = self.ssm
            BL = torch.full((len(HEADS),), self.b, dtype=torch.int32, device=dev)
            fq._fq[(len(HEADS),)](d, d.stride(0), d.stride(1), self.idx, self.HL, BL, self.w, d, d, d, 0, 0, 0, 0, 0, 0, d, d, d, 0, 0, *self.Q, 1.0,
                                  HC=len(HEADS), H=H, REP=1, K=K, V=V, M=M, MODE=0, FAST=fq.S['fast'], num_warps=fq.S['nw'], enable_fp_fusion=False)

    def step(self, k, v, g, b):
        """k [1, 16, K] normalised, v [1, H, V], g, b [1, H]"""
        fq._fdec[(len(HEADS),)](self.ssm, self.ssm.stride(0), self.ssm.stride(1), self.idx, self.BW, self.w, k, k, v, k.stride(0), k.stride(1),
                                k.stride(0), k.stride(1), v.stride(0), v.stride(1), g, b, self.o, *self.Q, K ** -0.5, self.HL,
                                H=H, REP=2, K=K, V=V, M=M, FAST=fq.S['fast'], SUBSET=1, HC=len(HEADS), NORM=0, num_warps=fq.S['nw'], enable_fp_fusion=False)

    def logical(self):
        return self.ssm[1, HEADS].transpose(-1, -2).clone()          # [h, K, V]

    def queue(self):
        P = self.Q[0][1][:, HEADS].view(F8).float() * self.Q[1][1][:, HEADS][..., None]      # [M, h, K]
        Vv = self.Q[2][1][:, HEADS].view(F8).float() * self.Q[3][1][:, HEADS][..., None]     # [M, h, V]
        return P.transpose(0, 1), Vv.transpose(0, 1)                                          # [h, M, K], [h, M, V]


def qw(codec_q, Z, w):
    """Q_w(Z) with the deployed kernel (_gga through _fq MODE 0) on a [h, K, V] tile."""
    codec_q.prompt_end(torch.zeros(H, V, K, device=dev).index_copy_(0, torch.tensor(HEADS, device=dev), Z.transpose(-1, -2).contiguous()))
    return codec_q.logical()


def scales(Z, Q, w, b):
    """row (group) and column scales the GGA fit used (replica of _gga's factors): max/min of each."""
    half = lambda x: x.clamp(5.960464477539063e-08, 65504.0).to(torch.float16).float()
    wh = w[HEADS]
    if b == 2:
        mg = Z.abs().reshape(len(HEADS), K, V // 32, 32).sum(-1) / 32
        rg = half((mg.clamp_min(1e-20) / wh[:, :, None]).sqrt())
        rr = rg[..., None].expand(-1, -1, -1, 32).reshape(len(HEADS), K, V)
    else:
        rf = half((Z.abs().sum(-1) / V).clamp_min(1e-20).div(wh).sqrt())
        rr = rf[..., None].expand(-1, -1, V)
    qmax = 3.0 if b == 2 else float((1 << (b - 1)) - 1)
    col = (Q / rr).abs().amax(1) / qmax                               # restored column scale (top code used)
    rr_range = rr.amax((1, 2)) / rr.amin((1, 2))
    col_range = col.amax(1) / col.amin(1).clamp_min(1e-30)
    rr_rel = rr.mean((1, 2)) * col.mean(1) * qmax / Z.pow(2).mean((1, 2)).sqrt()
    return rr_range, col_range, rr_rel


def dot(x, y): return (x.double() * y.double()).sum((1, 2))


FIELDS = ['Sp', 'S', 'Xp', 'Y', 'X', 'J2', 'YJ', 'YJ_G', 'YJ_P', 'YJ_N', 'YJ_num', 'JG', 'JP', 'JN', 'Jnum', 'p', 'q', 'd', 'rr_range', 'col_range', 'rr_rel', 'queue', 'qz_diff']


@torch.no_grad()
def run(inp, out, T):
    z = np.load(inp)
    w = torch.from_numpy(z['w']).to(dev).contiguous()
    k = torch.from_numpy(z['k']).to(dev); v = torch.from_numpy(z['v']).to(dev); g = torch.from_numpy(z['g']).to(dev); be = torch.from_numpy(z['b']).to(dev)
    S0 = torch.from_numpy(z['S0']).to(dev)
    T = min(T, k.shape[0]); hl = torch.tensor(HEADS, device=dev); khl = hl // 2
    ref = Codec(32, w); ref.prompt_end(S0)
    reps = {b: Codec(b, w) for b in WIDTHS}; qc = {b: Codec(b, w) for b in WIDTHS}
    for c in reps.values(): c.prompt_end(S0)
    St = S0[HEADS].transpose(-1, -2).double().clone()                  # torch fp64 recurrence (setup check)
    rec = {b: {f: torch.zeros(T, len(HEADS), dtype=torch.float64, device=dev) for f in FIELDS} for b in WIDTHS}
    r0 = {b: (dot(reps[b].logical(), reps[b].logical()) / dot(ref.logical(), ref.logical())).sqrt().cpu().numpy() for b in WIDTHS}
    e0 = {b: dot(reps[b].logical() - ref.logical(), reps[b].logical() - ref.logical()).sqrt().cpu().numpy() for b in WIDTHS}
    aa = g[:T][:, HEADS].exp().cpu().numpy(); bb = be[:T][:, HEADS].cpu().numpy()
    chk = dict(ref32_vs_torch=0.0, ref_vs_vllm=0.0, fp8_queue_mismatch=0.0, knorm_dev=float(((k[:T] ** 2).sum(-1) - 1).abs().max()))
    vs = {int(t): x for t, x in zip(z['vt'], z['vs'])}
    t0 = time.time()
    for t in range(T):
        kt, vt, gt, bt = k[t:t + 1].contiguous(), v[t:t + 1].contiguous(), g[t:t + 1].contiguous(), be[t:t + 1].contiguous()
        a = gt[0, hl].exp(); beta = bt[0, hl]; kk = kt[0, khl]; vv = vt[0, hl]; bk = beta[:, None] * kk
        Ad = lambda X, a=a.double(), bk=bk.double(), kk=kk.double(): a[:, None, None] * (X - bk[:, :, None] * torch.einsum('hk,hkv->hv', kk, X)[:, None, :])
        D = bk.double()[:, :, None] * vv.double()[:, None, :]
        Sp = ref.logical(); ref.step(kt, vt, gt, bt); S = ref.logical()
        St = Ad(St) + D
        for b in WIDTHS:
            c = reps[b]
            Xp = c.logical(); P, Vb = c.queue()
            c.step(kt, vt, gt, bt); X = c.logical()
            Y = Ad(Xp.double()) + D
            Ap = a[:, None, None] * (P - bk[:, None, :] * (kk[:, None, :] * P).sum(-1, keepdim=True))       # [h, M, K], kernel arithmetic
            Rc, Rs = fp8(Ap); R = Rc * Rs[..., None]
            Ax = a[:, None, None] * (Xp - bk[:, :, None] * torch.einsum('hk,hkv->hv', kk, Xp)[:, None, :])
            Z = Ax
            for j in range(M): Z = Z - Ap[:, j, :, None] * Vb[:, j, None, :]
            Z = Z + R[:, 0, :, None] * Vb[:, 0, None, :]
            Pn, Vn = c.queue()
            chk['fp8_queue_mismatch'] = max(chk['fp8_queue_mismatch'], float((Pn[:, :M - 1] - R[:, 1:]).abs().max()))
            Qz = qw(qc[b], Z, w)
            Okern = X.double() - torch.einsum('hjk,hjv->hkv', Pn.double(), Vn.double())
            J = X.double() - Y
            JG = Qz.double() - Z.double()
            JP = torch.einsum('hjk,hjv->hkv', R.double() - Ap.double(), Vb.double())
            JN = Pn[:, M - 1, :, None].double() * Vn[:, M - 1, None, :].double() - D
            Jn = J - JG - JP - JN
            Xpd = Xp.double(); nx = dot(Xpd, Xpd)
            r = rec[b]
            rrr, crr, rel = scales(Z, Qz, w, b)
            for f, val in (('Sp', dot(Sp, Sp).sqrt()), ('S', dot(S, S).sqrt()), ('Xp', nx.sqrt()), ('Y', dot(Y, Y).sqrt()), ('X', dot(X, X).sqrt()),
                           ('J2', dot(J, J)), ('YJ', dot(Y, J)), ('YJ_G', dot(Y, JG)), ('YJ_P', dot(Y, JP)), ('YJ_N', dot(Y, JN)), ('YJ_num', dot(Y, Jn)),
                           ('JG', dot(JG, JG).sqrt()), ('JP', dot(JP, JP).sqrt()), ('JN', dot(JN, JN).sqrt()), ('Jnum', dot(Jn, Jn).sqrt()),
                           ('p', torch.einsum('hk,hkv->hv', kk.double(), Xpd).square().sum(-1) / nx), ('q', dot(Ad(Xpd), D) / nx), ('d', (dot(D, D) / nx).sqrt()),
                           ('rr_range', rrr.double()), ('col_range', crr.double()), ('rr_rel', rel.double()),
                           ('queue', (lambda Qs: (dot(Qs, Qs) / nx).sqrt())(torch.einsum('hjk,hjv->hkv', P.double(), Vb.double()))),
                           ('qz_diff', (dot(Okern - Qz.double(), Okern - Qz.double()) / dot(Okern, Okern)).sqrt())):
                r[f][t] = val
        if (t + 1) % 256 == 0 or t + 1 == T:
            chk['ref32_vs_torch'] = max(chk['ref32_vs_torch'], float((S.double() - St).norm() / St.norm()))
            print(f't {t + 1} {time.time() - t0:.0f}s', flush=True)
        if t + 1 in vs:
            sv = torch.from_numpy(vs[t + 1]).to(dev)[HEADS].transpose(-1, -2)
            chk['ref_vs_vllm'] = max(chk['ref_vs_vllm'], float((sv - S).norm() / sv.norm()))
    d = {f'{f}_{b}': rec[b][f].cpu().numpy() for b in WIDTHS for f in FIELDS}
    for b in WIDTHS: d[f'r0_{b}'] = r0[b]; d[f'e0_{b}'] = e0[b]
    np.savez_compressed(out, a=aa, beta=bb, heads=np.array(HEADS), widths=np.array(WIDTHS), chk=np.array(json.dumps(chk)), **d)
    print('chk', chk)


if __name__ == '__main__':
    run(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 4096)
