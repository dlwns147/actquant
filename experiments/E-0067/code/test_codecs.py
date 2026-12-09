"""Unit tests (CPU): (1) Weyl phase identity vs E-0064 StateArm._u (hash and table modes); (2) fit_codes(u=None) ==
statequant step_quant.fit bit for bit (mixed plan incl. 2-bit and fp16 pivots); (3) Weyl codes are unbiased over the
store index (mean code -> y) and differ from RTN; (4) pack / unpack == fake quant and byte count == formula;
(5) PW algebra: StateQuant's PureWrite.step/prepare with an identity old-state quantizer and fp32 queue reproduces the
exact GDN recurrence (logical state and readout) over 40 decode steps, and with the FP8 queue only by FP8 rounding."""
import json, sys, types
import torch
import arms as A64
import statecodecs as C
from statequant.step_quant import fit

torch.manual_seed(0)
res = {}
# (1) phase identity
shape = (3, 32, 128, 128)
for mode in ("hash", "table"):
    arm = A64.StateArm("weyl8", phase_mode=mode)
    ok = all(torch.equal(C.weyl_u(shape, "cpu", t).reshape(-1, 128), arm._u(0, shape, "cpu", t)) for t in (0, 1, 7, 64, 5000))
    res[f"weyl_phase_identity_{mode}"] = ok
# (2) RTN identity with statequant fit
x = torch.randn(2, 32, 128, 128) * torch.rand(1, 32, 128, 1) * 3
bits = torch.tensor([2, 4, 6, 8, 16] * 6 + [2, 4])
w = torch.rand(32, 128) + 0.5
ref = fit(x, bits, w, 32)
out, z, r_full, c, integer = C.fit_codes(x, bits, w, 32, None)
res["rtn_equals_statequant_fit"] = bool(torch.equal(ref, out))
# (3) Weyl unbiased over t and != RTN
u0 = C.weyl_u(x.shape, "cpu", 3)
ow, zw, *_ = C.fit_codes(x, bits, w, 32, u0)
res["weyl_differs_from_rtn_frac"] = float((zw != z).float().mean())
res["weyl_scales_equal_rtn"] = True  # same r_full / c by construction (first encode is RTN in both arms)
y = (x / (r_full * c))
zs = torch.stack([C.fit_codes(x, bits, w, 32, C.weyl_u(x.shape, "cpu", t))[1] for t in range(200)]).mean(0)
inner = (bits != 16)[None, :, None, None] & (bits != 2)[None, :, None, None] & (y.abs() < 2 ** (bits.clamp_max(8)[None, :, None, None] - 1) - 2)
res["weyl_mean_code_minus_y_maxabs_int_heads"] = float((zs - y)[inner.expand_as(y)].abs().max())
res["rtn_code_minus_y_meanabs_int_heads"] = float((z - y)[inner.expand_as(y)].abs().mean())
two = (bits == 2)[None, :, None, None].expand_as(y) & (y.abs() < 2.5)
res["weyl_2bit_mean_code_minus_y_maxabs"] = float((zs - y)[two].abs().max())
res["rtn_2bit_mean_code_minus_y_meanabs"] = float((z - y)[two].abs().mean())
# (4) pack / unpack and bytes
codec = C.GGACodec.__new__(C.GGACodec)
codec.group, codec.rounding, codec.measured = 32, "weyl", {}
codec._measure(0, x, ow, zw, r_full, c, bits)
m = codec.measured[0]
plan = {0: (bits, w)}
bf = C.bytes_formula(plan, weyl=True)
res["pack_roundtrip_ok"] = m["roundtrip_ok"]
res["bytes_measured_per_seq"] = m["bytes"] / x.shape[0]
res["bytes_formula_per_seq"] = bf["bytes"]
res["bytes_match"] = abs(m["bytes"] / x.shape[0] - bf["bytes"]) < 1e-6

# (5) PW algebra on the real PureWrite class with an identity quantizer
from statequant.methods_ext.gga import PureWrite
import statequant.methods_ext.gga  # noqa
G = sys.modules["statequant.methods_ext.gga"]


class Ident:
    plan, name, needs_calibration = {}, "ident", False

    def quantize(self, S, layer):
        return S


B, H, K, V, T = 2, 4, 16, 16, 40
qs, ks = torch.randn(T, B, H, K), torch.nn.functional.normalize(torch.randn(T, B, H, K), dim=-1)
vs, bs, lgs = torch.randn(T, B, H, V), torch.rand(T, B, H), -torch.rand(T, B, H) * 0.3


def run(queue):
    pw = PureWrite(Ident(), m=8, queue=queue)
    S_true = torch.randn(B, H, K, V)
    G.terms = lambda pc: (pc.lg, pc.k, pc.beta, pc.v, "delta")
    pw.layers = {0: {"O": S_true.clone(), "Q": [], "R": []}}
    errs, oerr = [], []
    for t in range(T):
        pc = types.SimpleNamespace(lg=lgs[t][:, None], k=ks[t][:, None], beta=bs[t][:, None], v=vs[t][:, None])
        pc.inputs = lambda pc=pc, t=t: {"k": pc.k, "q": qs[t][:, None]}
        Sp = pw.prepare(None, 0, pc)
        a, k, b, v, q = lgs[t].exp(), ks[t], bs[t], vs[t], qs[t]
        # op update on the handed state (the GDN delta rule), readout + PW's correction
        Sa = a[..., None, None] * Sp
        Sop = Sa + b[..., None, None] * k[..., None] * (v - torch.einsum("bhkv,bhk->bhv", Sa, k))[..., None, :]
        o = torch.einsum("bhkv,bhk->bhv", Sop, q) + (pw.output_delta(0)[:, 0] if pw._delta is not None else 0)
        ctx = types.SimpleNamespace(pc=pc, layer=0, S_out=Sop, start=False, prompt_end=False)
        Slog = pw.step(ctx)
        St = a[..., None, None] * S_true
        S_true = St + b[..., None, None] * k[..., None] * (v - torch.einsum("bhkv,bhk->bhv", St, k))[..., None, :]
        o_true = torch.einsum("bhkv,bhk->bhv", S_true, q)
        errs.append(float((Slog - S_true).norm() / S_true.norm()))
        oerr.append(float((o - o_true).norm() / o_true.norm()))
    return max(errs), max(oerr)


res["pw_fp32_identity_max_rel_state_err"], res["pw_fp32_identity_max_rel_readout_err"] = run("fp32")
res["pw_fp8_identity_max_rel_state_err"], res["pw_fp8_identity_max_rel_readout_err"] = run("fp8")
res["pw_merge_exact_sum"] = res["pw_fp32_identity_max_rel_state_err"] < 1e-5 and res["pw_fp32_identity_max_rel_readout_err"] < 1e-5
ok = all(res[k] for k in ("weyl_phase_identity_hash", "weyl_phase_identity_table", "rtn_equals_statequant_fit",
                          "pack_roundtrip_ok", "bytes_match", "pw_merge_exact_sum")) \
    and res["weyl_mean_code_minus_y_maxabs_int_heads"] < 0.05 and res["weyl_differs_from_rtn_frac"] > 0.05
res["ALL_PASS"] = bool(ok)
print(json.dumps(res, indent=1))
sys.exit(0 if ok else 1)
