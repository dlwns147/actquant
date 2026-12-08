"""E-0048 GPU unit tests (one process, no model): kernels vs fp32 reference, cache semantics vs the fake cache, and the
old kernel on the same data. Writes <out>/unit_tests.json and prints PASS / FAIL per test; exit 1 on any FAIL.
  python3 -u test_kernels.py --out <dir>"""
import argparse, json, math, os, sys, types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import torch  # noqa: E402
from quant.kivi_utils import packed_attn as PA  # noqa: E402
from quant.kivi_utils.new_pack import unpack_and_dequant_kcache, unpack_and_dequant_vcache, fake_quant  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
dev = 'cuda'
torch.manual_seed(0)
RES = []


def rec(name, ok, **kw):
    RES.append(dict(test=name, ok=bool(ok), **kw))
    print(('PASS ' if ok else 'FAIL ') + name + ' ' + json.dumps(kw, default=float), flush=True)


def deq_k(kq, ks, km, g, b):
    """(B, nkv, D, T/pf) codes + (B, nkv, D, T/g) -> fp32 (B, nkv, D, T), with fake_quant's arithmetic (two roundings to
    the scale dtype: bf16(bf16(code * scale) + mn)) -- what the E-0048 kernels must reproduce."""
    pf = 32 // b
    codes = torch.stack([(kq >> (i * b)) & (2 ** b - 1) for i in range(pf)], -1).flatten(-2).to(ks.dtype)
    return (codes * ks.repeat_interleave(g, -1) + km.repeat_interleave(g, -1)).float()


def deq_v(vq, vs, vm, g, b):
    """(B, nkv, T, D/pf) + (B, nkv, T, D/g) -> fp32 (B, nkv, T, D), fake_quant arithmetic"""
    pf = 32 // b
    codes = torch.stack([(vq >> (i * b)) & (2 ** b - 1) for i in range(pf)], -1).flatten(-2).to(vs.dtype)
    return (codes * vs.repeat_interleave(g, -1) + vm.repeat_interleave(g, -1)).float()


# 1. kernels vs fp32 reference on the same packed data ----------------------------------------------------------------
for dt in (torch.bfloat16, torch.float16):
    for b in (2, 4, 8):
        for g in (32, 128):
            for (B, nkv, R, D, T) in ((1, 4, 7, 128, 2048), (1, 8, 4, 128, 16384 + 128), (2, 2, 4, 96, 512), (1, 8, 1, 128, 256)):
                Tq = (T // g) * g
                k = (torch.randn(B, nkv, D, Tq, device=dev) * 3 + torch.randn(B, nkv, D, 1, device=dev) * 20).to(dt)
                kq, ks, km = C.KP.quantize_and_pack_last_dim(k, g, b)
                q = torch.randn(B, nkv * R, D, device=dev).to(dt)
                scale = 1 / math.sqrt(128)
                ref = torch.einsum('bhrd,bhdt->bhrt', q.float().view(B, nkv, R, D), deq_k(kq, ks, km, g, b)).reshape(B, nkv * R, -1) * scale
                got = PA.qk_logits(q, kq, ks, km, b, g, scale)
                err = (got - ref).abs().max().item(); mag = ref.abs().max().item()
                rec(f'qk {dt} b{b} g{g} B{B} nkv{nkv} R{R} D{D} T{Tq}', err <= 1e-5 * max(1.0, mag) + 1e-4, max_err=err, max_abs=mag)
                # V
                Dv = 128
                v = torch.randn(B, nkv, Tq, Dv, device=dev).to(dt)
                vq, vs, vm = C.KP.quantize_and_pack_last_dim(v, g, b)
                pl = torch.softmax(torch.randn(B, nkv * R, Tq + 37, device=dev) * 4, -1)
                pp = pl[..., 5:5 + Tq]  # a strided slice, as in the decode
                refv = torch.einsum('bhrt,bhtd->bhrd', pp.reshape(B, nkv, R, Tq), deq_v(vq, vs, vm, g, b)).reshape(B, nkv * R, Dv)
                gotv = PA.pv_out(pp, vq, vs, vm, b, g)
                errv = (gotv - refv).abs().max().item(); magv = refv.abs().max().item()
                rec(f'pv {dt} b{b} g{g} B{B} nkv{nkv} R{R} T{Tq}', errv <= 1e-5 * max(1.0, magv) + 1e-5, max_err=errv, max_abs=magv)

# 2. packer: codes / scales identical to fake_quant's (same min / max, same division) -----------------------------------
def deq_k_bf16(kq, ks, km, g, b):
    """fake_quant's own dequantisation arithmetic: bf16 (code * scale) then bf16 (+ mn)."""
    pf = 32 // b
    codes = torch.stack([(kq >> (i * b)) & (2 ** b - 1) for i in range(pf)], -1).flatten(-2).to(ks.dtype)
    return codes * ks.repeat_interleave(g, -1) + km.repeat_interleave(g, -1)


def deq_v_bf16(vq, vs, vm, g, b):
    pf = 32 // b
    codes = torch.stack([(vq >> (i * b)) & (2 ** b - 1) for i in range(pf)], -1).flatten(-2).to(vs.dtype)
    return codes * vs.repeat_interleave(g, -1) + vm.repeat_interleave(g, -1)


from quant.kivi_utils.new_pack import triton_quantize_and_pack_along_last_dim as oldpack  # noqa: E402
for b in (2, 4):
    for g in (32, 128):
        k = (torch.randn(1, 4, 1024, 128, device=dev) * 2 + 5).bfloat16()
        k[:, :, :, 7] = 1.5  # a constant channel (scale 0)
        fk = fake_quant(k, g, b, 'channel')
        kq, ks, km = C.KP.quantize_and_pack_last_dim(k.transpose(2, 3).contiguous(), g, b)
        err = (deq_k_bf16(kq, ks, km, g, b).transpose(2, 3).float() - fk.float()).abs().max().item()
        rec(f'packer==fake_quant K b{b} g{g} (fake arithmetic)', err == 0.0, max_err=err)
        v = (torch.randn(1, 4, 1024, 128, device=dev) * 2).bfloat16(); v[:, :, 3, :] = 0.25
        fv = fake_quant(v, g, b, 'token')
        vq, vs, vm = C.KP.quantize_and_pack_last_dim(v, g, b)
        errv = (deq_v_bf16(vq, vs, vm, g, b).float() - fv.float()).abs().max().item()
        rec(f'packer==fake_quant V b{b} g{g} (fake arithmetic)', errv == 0.0, max_err=errv)
        okq, oks, okm = oldpack(k.transpose(2, 3).contiguous(), g, b)
        olderr = (deq_k_bf16(okq, oks, okm, g, b).transpose(2, 3).float() - fk.float()).abs().max().item()
        nan_codes = int((okq < 0).sum())  # NaN codes cast to int32 set the sign bit of a packed word
        RES.append(dict(test=f'info: old packer vs fake_quant K b{b} g{g}', ok=True, max_err=olderr, negative_words=nan_codes))
        print(f'INFO old packer vs fake_quant K b{b} g{g}: max_err {olderr} negative packed words {nan_codes}', flush=True)


# 3. cache semantics (exact) and decode numerics vs the fake cache ------------------------------------------------------
def packed_contents(pc, R, D, b, g):
    """Rebuild the full-length K / V the packed cache represents, with fake_quant's bf16 arithmetic."""
    ks_, kq, kf = pc.key_states_sink_cache[0], pc.key_states_quant_trans_cache[0], pc.key_states_full_cache[0]
    parts = [ks_] if ks_ is not None else []
    if kq is not None:
        dq = deq_k_bf16(kq, pc.key_scale_trans_cache[0], pc.key_mn_trans_cache[0], g, b).transpose(2, 3)
        keep = pc.key_keep_mask_cache[0]
        if keep is not None:
            full = torch.zeros(dq.shape[0], dq.shape[1], dq.shape[2], D, device=dq.device, dtype=dq.dtype)
            full[keep.unsqueeze(2).expand(-1, -1, dq.shape[2], -1)] = dq.reshape(-1)
            dq = full
        parts.append(dq)
    if kf is not None:
        parts.append(kf)
    K = torch.cat(parts, 2)
    vparts = [pc.value_states_sink_cache[0]] if pc.value_states_sink_cache[0] is not None else []
    if pc.value_states_quant_cache[0] is not None:
        vparts.append(deq_v_bf16(pc.value_states_quant_cache[0], pc.value_scale_cache[0], pc.value_mn_cache[0], g, b))
    vparts.append(pc.value_states_full_cache[0])
    return K, torch.cat(vparts, 2)


def cache_test(bits, g, sink, think, T0=1000, steps=200, nkv=4, R=7, D=128, dt=torch.bfloat16):
    from model.KIVICache import KIVICacheConfig, _think_key_pruner_query_driven
    from model.tf5.caches import TF5KIVIFakeCache
    kc = KIVICacheConfig(k_bits=[bits], v_bits=[bits], k_group_size=[g], v_group_size=[g], k_quant_scheme='channel',
                         v_quant_scheme='token', residual_length=128, packing=True, sink=sink)
    kc.enable_think = bool(think); kc.k_pruning_dim = [32 if think else 0]; kc.v_pruning_dim = [0]
    pc = C.KP.PackedKIVICache(kc); fc = TF5KIVIFakeCache(kc)
    mod = types.SimpleNamespace(layer_idx=0, num_key_value_groups=R)
    K = (torch.randn(1, nkv, T0 + steps, D, device=dev) * 2 + torch.randn(1, nkv, 1, D, device=dev) * 8).to(dt)
    V = torch.randn(1, nkv, T0 + steps, D, device=dev).to(dt)
    Q = (torch.randn(1, nkv * R, T0 + steps, D, device=dev) * 2).to(dt)
    kw = {'query_states': Q[:, :, :T0]} if think else {}
    kwf = dict(kw)
    if think:  # the fake path's attention forward computes the mask (uncentred keys, first T - R tokens)
        _, keep = _think_key_pruner_query_driven(K[:, :, :T0 - 128], Q[:, :, :T0], pruning_dim=32)
        kwf['key_keep_mask'] = keep
    pc.update(K[:, :, :T0].clone(), V[:, :, :T0].clone(), 0, kw)
    fc.update(K[:, :, :T0].clone(), V[:, :, :T0].clone(), 0, kwf)
    worst_c, worst_o = 0.0, 0.0
    for s in range(steps):
        t = T0 + s
        kf, vf = fc.update(K[:, :, t:t + 1].clone(), V[:, :, t:t + 1].clone(), 0, {})
        pc.update(K[:, :, t:t + 1].clone(), V[:, :, t:t + 1].clone(), 0, {})
        Kp, Vp = packed_contents(pc, R, D, bits, g)
        worst_c = max(worst_c, (Kp.float() - kf.float()).abs().max().item(), (Vp.float() - vf.float()).abs().max().item())
        # decode numerics: packed_decode_forward vs fp32 attention on the packed cache's own fp32 dequantisation
        Kf32, Vf32 = [], []
        if pc.key_states_sink_cache[0] is not None:
            Kf32.append(pc.key_states_sink_cache[0].float())
        if pc.key_states_quant_trans_cache[0] is not None:
            dq = deq_k(pc.key_states_quant_trans_cache[0], pc.key_scale_trans_cache[0], pc.key_mn_trans_cache[0], g, bits).transpose(2, 3)
            keep = pc.key_keep_mask_cache[0]
            if keep is not None:
                full = torch.zeros(*dq.shape[:3], D, device=dev)
                full[keep.unsqueeze(2).expand(-1, -1, dq.shape[2], -1)] = dq.reshape(-1); dq = full
            Kf32.append(dq)
        if pc.key_states_full_cache[0] is not None:
            Kf32.append(pc.key_states_full_cache[0].float())
        if pc.value_states_sink_cache[0] is not None:
            Vf32.append(pc.value_states_sink_cache[0].float())
        if pc.value_states_quant_cache[0] is not None:
            Vf32.append(deq_v(pc.value_states_quant_cache[0], pc.value_scale_cache[0], pc.value_mn_cache[0], g, bits))
        Vf32.append(pc.value_states_full_cache[0].float())
        kr = torch.cat(Kf32, 2).repeat_interleave(R, 1); vr = torch.cat(Vf32, 2).repeat_interleave(R, 1)
        q = Q[:, :, t:t + 1]
        pr = torch.softmax((q.float() @ kr.transpose(-1, -2))[:, :, 0] / math.sqrt(D), -1)
        ref = (pr[:, :, None] @ vr)[:, :, 0]
        out, _ = C.KP.packed_decode_forward(mod, q, None, None, None, scaling=1 / math.sqrt(D), past_key_value=pc)
        fc.lazy_update(0)
        e = (out[:, 0].float() - ref).abs().max().item() / max(1e-6, ref.abs().max().item())
        worst_o = max(worst_o, e)
    lay = dict(k_quant_len=int(pc.key_states_quant_trans_cache[0].shape[-1] * (32 // bits)),
               k_sink=0 if pc.key_states_sink_cache[0] is None else int(pc.key_states_sink_cache[0].shape[2]), v_sink=pc.value_sink_len[0])
    rec(f'cache contents == fake cache b{bits} g{g} sink{sink} think{think}', worst_c == 0.0, max_abs_diff=worst_c, **lay)
    rec(f'decode vs fp32 attention on the same cache b{bits} g{g} sink{sink} think{think}', worst_o < 5e-3, rel_out_err=worst_o)


for bits in (2, 4):
    for g in (32, 128):
        for sink in (0, 8):
            for think in (0, 1):
                try:
                    cache_test(bits, g, sink, think)
                except Exception as e:  # noqa: BLE001
                    import traceback
                    rec(f'cache test b{bits} g{g} sink{sink} think{think}', False, error=repr(e)[:300],
                        tb=traceback.format_exc()[-800:])

nf = sum(not r['ok'] for r in RES)
json.dump(dict(env=C.env_info(), n=len(RES), failed=nf, results=RES), open(os.path.join(a.out, 'unit_tests.json'), 'w'), indent=1)
print(f'[unit] {len(RES)} tests, {nf} failed', flush=True)
sys.exit(1 if nf else 0)
