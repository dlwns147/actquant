"""E-0160 p1 step 3: PACE-4/8 scale storage. Repository quantizers (statequant.quantizer.Quantizer, as pace48): lo = affine int4 g32 integer zero point, hi = int8 Hadamard g32; scale kept in
fp32 (paper harness / E-0156 p3) vs fp16 (the repository's scale_dtype='fp16': scale rounded to fp16 before the payload is rounded against it) vs bf16 (local subclass, same rule).
A: identical real prompt-end states (cap/ dumps, 96 rows x 24 layers): unequal codes, unequal decoded values, head-states with any change, max relative change per head, zero-point code range.
B: 2,048 decode steps (N=2 rows x layers 0, 11, 23) of the PACE schedule (INT8 k/v writes, rounding every 8 tokens) free running from the same state and the same inputs: relative change of the
state vs the fp32-scale trajectory (and a noise control: fp32-scale trajectory from a state perturbed by 1e-7 relative)."""
import sys, os, json, glob, torch
from dataclasses import dataclass
from statequant.quantizer import Quantizer
dev = 'cuda'

@dataclass(frozen=True)
class QBF(Quantizer):
    def _cast_scale(self, scale):
        return scale.to(torch.bfloat16).float().clamp_min(2. ** -24)

def mk(kind):
    kw = dict(axis='k', group=32, affine=True, zero_point='int')
    if kind == 'fp32': return Quantizer(4, **kw), Quantizer(8, rotation='hadamard', **kw)
    if kind == 'fp16': return Quantizer(4, scale_dtype='fp16', **kw), Quantizer(8, rotation='hadamard', scale_dtype='fp16', **kw)
    return QBF(4, **kw), QBF(8, rotation='hadamard', **kw)

def codes_of(Q, S):
    x = S.float()
    if Q.rotation: x = Q._rot(x)
    X = Q._groups(x); qmax = 2 ** Q.bits - 1
    lo, hi = X.amin(-1, keepdim=True), X.amax(-1, keepdim=True)
    scale = Q._cast_scale(((hi - lo) / qmax).clamp_min(1e-12)); zc = torch.round(lo / scale)
    return torch.round((X - zc * scale) / scale).clamp(0, qmax), scale, zc, qmax

masks = {int(k): v for k, v in json.load(open('/SSD/actquant_rloop/E-0156/results/pace48_masks.json'))['masks'].items()}
QS = {k: mk(k) for k in ('fp32', 'fp16', 'bf16')}

def quant(kind, S, j):
    lo, hi = QS[kind]; m = torch.tensor(masks[j], dtype=torch.bool, device=dev)[None, :, None, None]
    return torch.where(m, hi.fake(S), lo.fake(S))

res = dict(A={}, B=[])
# ---------------- A
acc = {}
def add(k, **kw):
    c = acc.setdefault(k, {})
    for a, b in kw.items(): c[a] = c.get(a, 0) + b if a != 'max_rel_head' else max(c.get(a, 0), b)
for f in sorted(glob.glob('/SSD/actquant_rloop/E-0160/states/pre_L*.pt')):
    d = torch.load(f); j = d['layer']; S = d['state'].to(dev).transpose(-1, -2).contiguous()          # canonical [R,H,K,V]
    m = torch.tensor(masks[j], dtype=torch.bool, device=dev)
    ref = quant('fp32', S, j)
    for kind in ('fp16', 'bf16'):
        out = quant(kind, S, j); df = (out - ref).abs().flatten(2).amax(-1); rel = df / ref.abs().flatten(2).amax(-1).clamp_min(1e-30)
        for name, Hsel in (('lo4', ~m), ('hi8', m)):
            Qs = QS[kind][0 if name == 'lo4' else 1]; Q0 = QS['fp32'][0 if name == 'lo4' else 1]
            c1, s1, z1, qm = codes_of(Q1 := Qs, S[:, Hsel]); c0, s0, z0, _ = codes_of(Q0, S[:, Hsel])
            add(f'{kind}_{name}', elems=c0.numel(), codes_unequal=int((c1 != c0).sum()), groups=s0.numel(), groups_scale_unequal=int((s1 != s0).sum()), groups_zc_unequal=int((z1 != z0).sum()),
                head_states=int(df[:, Hsel].numel()), head_states_decoded_changed=int((df[:, Hsel] > 0).sum()), max_rel_head=float(rel[:, Hsel].max()), elems_decoded_unequal=int((out[:, Hsel] != ref[:, Hsel]).sum()),
                elems_decoded_total=int(out[:, Hsel].numel()))
    for name, Hsel in (('lo4', ~m), ('hi8', m)):
        c0, s0, z0, qm = codes_of(QS['fp32'][0 if name == 'lo4' else 1], S[:, Hsel])
        add(f'zeropoint_{name}', groups=z0.numel(), zc_positive=int((z0 > 0).sum()), zc_below_minus_qmax=int((z0 < -qm).sum()), scale_below_2m24=int((s0 < 2. ** -24).sum()), scale_above_65504=int((s0 > 65504).sum()),
            scale_below_6e5=int((s0 < 6.1035e-05).sum()))
res['A'] = acc
# ---------------- B
def int8r(x):
    sc = x.abs().amax(-1, keepdim=True).clamp_min(1e-8) / 127
    return torch.round(x / sc).clamp(-127, 127) * sc
STEPS = int(sys.argv[1]); H, K, V, HK, N = 32, 128, 128, 16, 2
for j in (0, 11, 23):
    d = torch.load(f'/SSD/actquant_rloop/E-0160/states/pre_L{j}_c2.pt'); S0 = d['state'][:N].to(dev).transpose(-1, -2).contiguous()
    g = torch.Generator(device=dev).manual_seed(77 + j)
    A_log = torch.randn(H, device=dev, generator=g) * 0.5 - 1.0; dt_bias = torch.randn(H, device=dev, generator=g) * 0.5
    inp = []
    for t in range(STEPS):
        inp.append((torch.randn(N, HK, K, device=dev, generator=g).bfloat16(), torch.randn(N, HK, K, device=dev, generator=g).bfloat16(), (torch.randn(N, H, V, device=dev, generator=g) * 0.5).bfloat16(),
                    torch.randn(N, H, device=dev, generator=g).bfloat16(), torch.randn(N, H, device=dev, generator=g).bfloat16()))
    def traj(kind, perturb=0.0):
        S = S0 * (1 + perturb * torch.randn_like(S0)) if perturb else S0.clone()
        S = quant(kind, S, j); snaps = {}; ev_unequal = 0; ev_elems = 0
        for t in range(1, STEPS + 1):
            q, k, v, a, b = inp[t - 1]
            gg = -A_log.exp() * torch.nn.functional.softplus(a.float() + dt_bias); be = b.float().sigmoid(); aa = gg.exp()
            kf = int8r(k.float()); vf = int8r(v.float()); kf = kf * (1.0 / torch.sqrt((kf * kf).sum(-1, keepdim=True) + 1e-6)); kf = kf.repeat_interleave(H // HK, 1)
            St = S * aa[..., None, None]; kv = torch.einsum('nhkv,nhk->nhv', St, kf); dl = (vf - kv) * be[..., None]; S = St + kf[..., None] * dl[..., None, :]
            if t % 8 == 0:
                Sq = quant(kind, S, j)
                if kind != 'fp32':
                    r0 = quant('fp32', S, j); ev_unequal += int((Sq != r0).sum()); ev_elems += Sq.numel()
                S = Sq
            if t in (8, 64, 256, 1024, STEPS): snaps[t] = S.clone()
        return snaps, ev_unequal, ev_elems
    base, _, _ = traj('fp32'); ctl, _, _ = traj('fp32', perturb=1e-7)
    row = dict(layer=j, steps=STEPS, rows=N)
    for name, (sn, evu, eve) in dict(fp16=traj('fp16'), bf16=traj('bf16'), control_1e7_noise=(ctl, 0, 0)).items():
        o = {}
        for t in sn:
            dd = (sn[t] - base[t]).abs().flatten(2).amax(-1) / base[t].abs().flatten(2).amax(-1).clamp_min(1e-30)
            o[str(t)] = dict(max_rel_head=float(dd.max()), mean_rel_head=float(dd.mean()), heads_gt_1e3=int((dd > 1e-3).sum()), heads_gt_1e2=int((dd > 1e-2).sum()), heads=dd.numel())
        o['rounding_events_elems_unequal_vs_fp32scale_same_input'] = evu; o['rounding_events_elems_total'] = eve
        row[name] = o
    res['B'].append(row); print(json.dumps(row), flush=True)
json.dump(res, open('/SSD/actquant_rloop/E-0160/results/scalecmp.json', 'w'), indent=1); print(json.dumps(res['A']))
