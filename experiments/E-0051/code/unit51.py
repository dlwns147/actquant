"""E-0051 unit test of the 3-bit HQQ packing (D-038) and of code/packed_ext.py (2 / 3 / 4 bit, ThinK K + V, rotation).
  python3 -u unit51.py --device cpu|cuda --out <json>
cpu : kernels replaced by torch references (packed3.qk_ref / pv_ref, unpack + dequant + fp32 matmul).
cuda: the real kernels (E-0048 packed_attn for 2 / 4 bit, code/csrc/packed3.cu for 3 bit) + section D (kernel vs reference).
A  bitpack: packed3.pack3 == hqq BitPack.pack_3bit_32 (verbatim copy, code/hqq_bitpack_ref.py) bit for bit; unpack3 and
   hqq unpack_3bit_32 invert it.
B  fake parity per bits {2, 3, 4} x group {32, 128} x {K per-channel, V per-token}, bf16: codes == fake_quant's codes
   (fake_quant's own statements up to round()), dequantised values == new_pack.fake_quant output (torch.equal).
C  whole cache: 4 layers (L0 K3 V3 g32 ThinK K32 V32; L1 K3 V2 g128 K16; L2 K4 V4 g128; L3 K2 V3 g32 V32), B 1, 2 kv heads
   x 4 query heads, D 128, residual 128, sink 8, prefill 300, 100 decode steps (crosses a K flush), with and without the
   Hadamard rotation: K / V as the decode reads them == the fake cache's tensors; keep masks equal; decode output vs fake
   fp32 attention (max |diff| / max |ref|).
D  (cuda) qk3 / pv3 kernels vs the torch references, T in {1, 37, 4096, 16384}, groups 32 / 128, bf16 + fp16."""
import argparse, json, os, sys, time
ap = argparse.ArgumentParser(); ap.add_argument('--device', default='cpu'); ap.add_argument('--out', required=True)
a = ap.parse_args(); a.out = os.path.abspath(a.out)
SEARCH = os.environ.get('E51_SEARCH', '/NAS/SJ/actquant/search_tf5')
HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(SEARCH); sys.path.insert(0, SEARCH); sys.path.insert(0, HERE)
import torch  # noqa: E402
torch.manual_seed(0)
torch.set_grad_enabled(False)
torch.backends.cuda.matmul.allow_tf32 = False
import model.tf5  # noqa: E402,F401
from model.KIVICache import KIVICacheConfig, _think_key_pruner_query_driven, _think_value_pruner_attention_driven  # noqa: E402
from model.tf5.caches import TF5KIVIFakeCache  # noqa: E402
from quant.kivi_utils.new_pack import fake_quant  # noqa: E402
import quant.kivi_utils.packed_attn as PA  # noqa: E402
import packed3 as P3  # noqa: E402
import packed_ext as PX  # noqa: E402
from hqq_bitpack_ref import BitPack  # noqa: E402

dev = torch.device(a.device)
T0 = time.time()
R = {'device': a.device}
if a.device == 'cpu':
    P3.qk_logits, P3.pv_out = P3.qk_ref, P3.pv_ref

    def _qk(q, kq, ks, km, bits, g, scale):
        B, nh, D = q.shape
        nkv = kq.shape[1]
        k = PX.unpack_dequant(kq, ks, km, g, bits, 'k', D)
        return (torch.matmul(q.float().view(B, nkv, nh // nkv, D), k.float()) * scale).view(B, nh, -1)

    def _pv(p, vq, vs, vm, bits, g):
        B, nh, T = p.shape
        nkv = vq.shape[1]
        v = PX.unpack_dequant(vq, vs, vm, g, bits, 'v', vs.shape[-1] * g)
        return torch.matmul(p.reshape(B, nkv, nh // nkv, T), v.float()).view(B, nh, -1)
    PA.qk_logits, PA.pv_out = _qk, _pv  # (storage bits == code bits for 2 / 4)

# A ------------------------------------------------------------------------------------------------------------------
codes = torch.randint(0, 8, (2, 8, 300, 128), dtype=torch.int32, device=dev)
w = P3.pack3(codes)
hq = BitPack.pack_3bit_32(codes.reshape(-1, 128).T.contiguous())  # (130 -> 13 rows, N)
hu = BitPack.unpack_3bit_32(w.reshape(-1, 13).T.contiguous(), dtype=torch.int32)[:128].T.reshape(codes.shape)
R['A'] = dict(words_shape=list(w.shape), equal_hqq_pack=bool(torch.equal(w.reshape(-1, 13), hq.T)),
              unpack3_roundtrip=bool(torch.equal(P3.unpack3(w, 128), codes)), hqq_unpack_of_ours=bool(torch.equal(hu, codes)),
              spare_bits_zero=bool(((w >> 30) & 3).eq(0).all()), bits_per_code=32 * 13 / 128)
print('[unit51] A', json.dumps(R['A']), f'{time.time() - T0:.0f}s', flush=True)


# B ------------------------------------------------------------------------------------------------------------------
def fake_codes(inp, g, bits, along):
    """fake_quant's statements up to round() (new_pack.fake_quant), returning the integer codes."""
    B, nh, T, D = inp.shape
    max_int = 2 ** bits - 1
    if along == 'channel':
        data = inp.view(B, nh, T // g, g, D)
        mn = torch.min(data, dim=-2, keepdim=True)[0]; mx = torch.max(data, dim=-2, keepdim=True)[0]
    else:
        data = inp.view(B, nh, T, D // g, g)
        mn = torch.min(data, dim=-1, keepdim=True)[0]; mx = torch.max(data, dim=-1, keepdim=True)[0]
    scale = (mx - mn) / max_int
    data = data - mn
    data.div_(scale + 1e-7)
    return data.clamp_(min=0).clamp_(max=max_int).round_().view(B, nh, T, D).to(torch.int32)


Rb = []
x = (torch.randn(2, 8, 512, 128, device=dev) * torch.linspace(0.2, 6, 128, device=dev)).to(torch.bfloat16)
for bits in (2, 3, 4):
    for g in (32, 128):
        for kind in ('k', 'v'):
            if kind == 'k':
                q, s, m = PX.quantize_and_pack(x.transpose(2, 3).contiguous(), g, bits, 'k')
                c = PX.unpack_codes(q, bits, 'k', 128).transpose(2, 3)
                deq = PX.unpack_dequant(q, s, m, g, bits, 'k', 128).transpose(2, 3)
                fc, fd = fake_codes(x.clone(), g, bits, 'channel'), fake_quant(x.clone(), g, bits, 'channel')
            else:
                q, s, m = PX.quantize_and_pack(x.contiguous(), g, bits, 'v')
                c = PX.unpack_codes(q, bits, 'v', 128)
                deq = PX.unpack_dequant(q, s, m, g, bits, 'v', 128)
                fc, fd = fake_codes(x.clone(), g, bits, 'token'), fake_quant(x.clone(), g, bits, 'token')
            Rb.append(dict(bits=bits, group=g, kind=kind, packed_shape=list(q.shape), packed_bytes_per_code=q.numel() * 4 / x.numel(),
                           codes_equal=bool(torch.equal(c, fc)), codes_frac_equal=float((c == fc).float().mean()),
                           deq_equal=bool(torch.equal(deq, fd)), deq_frac_equal=float((deq == fd).float().mean()),
                           deq_maxabs=float((deq.float() - fd.float()).abs().max())))
R['B'] = Rb
print('[unit51] B', json.dumps(Rb), f'{time.time() - T0:.0f}s', flush=True)


# C ------------------------------------------------------------------------------------------------------------------
class Mod:
    def __init__(self, li):
        self.layer_idx = li


def whole_cache(rot):
    import model.kv_rotation as KR
    if rot:
        KR.enable_kv_rotation(parts='kv')
    else:
        assert not KR.is_enabled(), 'norot must run before rot (kv_rotation has no disable)'
    NL = 4
    cfg = KIVICacheConfig(k_bits=[3, 3, 4, 2], v_bits=[3, 2, 4, 3], k_group_size=[32, 128, 128, 32],
                          v_group_size=[32, 128, 128, 32], residual_length=128, packing=True, sink=8)
    cfg.enable_think = True
    cfg.k_pruning_dim = [32, 16, 0, 0]; cfg.v_pruning_dim = [32, 0, 0, 32]
    B, nkv, G, D, T, NS = 1, 2, 4, 128, 300, 100
    nh = nkv * G
    dt = torch.bfloat16
    g = torch.Generator(device='cpu').manual_seed(1)
    K = (torch.randn(NL, B, nkv, T + NS, D, generator=g) * torch.linspace(0.2, 4, D)).to(dt).to(dev)
    V = torch.randn(NL, B, nkv, T + NS, D, generator=g).to(dt).to(dev)
    Q = torch.randn(NL, B, nh, T + NS, D, generator=g).to(dt).to(dev)
    pk, fk = PX.PackedCacheX(cfg), TF5KIVIFakeCache(cfg)
    res = {}
    for li in range(NL):
        k, v, q = K[li, :, :, :T], V[li, :, :, :T], Q[li, :, :, :T]
        old = T - 128
        kw = {'query_states': q}
        if cfg.k_pruning_dim[li]:
            kw['key_keep_mask'] = _think_key_pruner_query_driven(k[:, :, :old], q, pruning_dim=cfg.k_pruning_dim[li])[1]
        if cfg.v_pruning_dim[li]:
            kw['value_keep_mask'] = _think_value_pruner_attention_driven(v[:, :, :old], q, k[:, :, :old], pruning_dim=cfg.v_pruning_dim[li])[1]
        fk.update(k, v, li, dict(kw))
        pk.update(k, v, li, {'query_states': q})
    for li in range(NL):
        Kp, Vp = pk.dequant_kv(li)
        Kf, Vf = fk.key_states_quant_trans_cache[li], fk.value_states_quant_cache[li]
        res[f'L{li}'] = dict(bits=[cfg.k_bits[li], cfg.v_bits[li]], k_packed_shape=list(pk.key_states_quant_trans_cache[li].shape),
                             v_packed_shape=list(pk.value_states_quant_cache[li].shape),
                             k_shape=[list(Kp.shape), list(Kf.shape)], v_shape=[list(Vp.shape), list(Vf.shape)],
                             k_frac_equal=float((Kp == Kf).float().mean()), k_maxabs=float((Kp.float() - Kf.float()).abs().max()),
                             v_frac_equal=float((Vp == Vf).float().mean()), v_maxabs=float((Vp.float() - Vf.float()).abs().max()),
                             kmask_equal=(None if fk.key_keep_mask_cache[li] is None else
                                          bool(torch.equal(pk.key_keep_mask_cache[li], fk.key_keep_mask_cache[li]))),
                             vmask_equal=(None if fk.value_keep_mask_cache[li] is None else
                                          bool(torch.equal(pk.value_keep_mask_cache[li], fk.value_keep_mask_cache[li]))),
                             rot=[pk.rot_k[li], pk.rot_v[li]])
    worst = [0.0] * NL
    for s in range(NS):
        t = T + s
        for li in range(NL):
            k1, v1, q1 = K[li, :, :, t:t + 1], V[li, :, :, t:t + 1], Q[li, :, :, t:t + 1]
            kf_, vf_ = fk.update(k1, v1, li)
            scores = torch.matmul(q1.float().view(B, nkv, G, D), kf_.float().transpose(-1, -2)) / D ** 0.5
            ref = torch.matmul(torch.softmax(scores, -1), vf_.float()).view(B, nh, D)
            fk.lazy_update(li)
            pk.update(k1, v1, li)
            out, _ = PX.decode_forward(Mod(li), q1, k1, v1, None, scaling=D ** -0.5, past_key_value=pk)
            worst[li] = max(worst[li], float((out[:, 0].float() - ref).abs().max() / ref.abs().max()))
    res['decode_rel_maxabs_per_layer'] = worst
    post = {}
    for li in range(NL):  # after the decode steps (a K residual flush happened): K / V as the decode reads them vs fake
        Kp, Vp = pk.dequant_kv(li)
        Kf, Vf = fk.key_states_quant_trans_cache[li], fk.value_states_quant_cache[li]
        post[f'L{li}'] = dict(k_frac_equal=float((Kp == Kf).float().mean()), v_frac_equal=float((Vp == Vf).float().mean()),
                              k_len=[int(Kp.shape[2]), int(Kf.shape[2])], k_pre_len=pk.k_pre_len[li])
    res['post_decode'] = post
    res['k_len_after'] = [int(pk.key_states_quant_trans_cache[li].shape[PX.kq_len_dim(cfg.k_bits[li])]) * (1 if cfg.k_bits[li] == 3 else 32 // PX.STORE[cfg.k_bits[li]]) for li in range(NL)]
    return res


R['C'] = {'norot': whole_cache(False)}
print('[unit51] C norot', json.dumps(R['C']['norot']), f'{time.time() - T0:.0f}s', flush=True)
R['C']['rot'] = whole_cache(True)
print('[unit51] C rot', json.dumps(R['C']['rot']), f'{time.time() - T0:.0f}s', flush=True)

# D ------------------------------------------------------------------------------------------------------------------
if a.device == 'cuda':
    P3r = P3  # real kernels (not patched on cuda)
    Rd = []
    for dt in (torch.bfloat16, torch.float16):
        for g in (32, 128):
            for T in (1, 37, 4096, 16384):
                B, nkv, Rq, D = 1, 8, 4, 128
                xk = (torch.randn(B, nkv, -(-T // g) * g, D, device=dev) * 2).to(dt)
                kq, ks, km = PX.quantize_and_pack(xk.transpose(2, 3).contiguous(), g, 3, 'k')
                q = torch.randn(B, nkv * Rq, D, device=dev)
                lk = P3r.qk_logits(q, kq, ks, km, g, D ** -0.5); lr = P3r.qk_ref(q, kq, ks, km, g, D ** -0.5)
                xv = torch.randn(B, nkv, T, D, device=dev).to(dt)
                vq, vs, vm = PX.quantize_and_pack(xv, g, 3, 'v')
                p = torch.softmax(torch.randn(B, nkv * Rq, T + 5, device=dev), -1)[..., 2:2 + T]
                ok_ = P3r.pv_out(p, vq, vs, vm, g); orf = P3r.pv_ref(p, vq, vs, vm, g)
                Rd.append(dict(dtype=str(dt), group=g, T=T, qk_rel=float((lk - lr).abs().max() / lr.abs().max()),
                               pv_rel=float((ok_ - orf).abs().max() / orf.abs().max()), nan=bool(not (torch.isfinite(lk).all() and torch.isfinite(ok_).all()))))
    R['D'] = Rd
    print('[unit51] D', json.dumps(Rd), f'{time.time() - T0:.0f}s', flush=True)

okA = all(v for k, v in R['A'].items() if isinstance(v, bool))
okB = all(r['codes_equal'] and r['deq_equal'] for r in R['B'])
okC = all(v['k_frac_equal'] == 1.0 and v['v_frac_equal'] == 1.0 and v['kmask_equal'] in (None, True) and v['vmask_equal'] in (None, True)
          for kk, v in R['C']['norot'].items() if kk.startswith('L')) and \
      all(v['k_frac_equal'] > 0.999 and v['v_frac_equal'] > 0.999 for kk, v in R['C']['rot'].items() if kk.startswith('L')) and \
      all(v['k_frac_equal'] > 0.999 and v['v_frac_equal'] > 0.999 and v['k_len'][0] == v['k_len'][1]
          for r in R['C'].values() for v in r['post_decode'].values()) and \
      all(max(r['decode_rel_maxabs_per_layer']) < 0.02 for r in R['C'].values())
okD = all(r['qk_rel'] < 1e-5 and r['pv_rel'] < 1e-5 and not r['nan'] for r in R.get('D', []))
R['pass'] = dict(A=okA, B=okB, C=okC, D=okD if a.device == 'cuda' else None)
R['seconds'] = time.time() - T0
json.dump(R, open(a.out, 'w'), indent=1)
print('[unit51] PASS' if (okA and okB and okC and okD) else '[unit51] FAIL', json.dumps(R['pass']), flush=True)
sys.exit(0 if (okA and okB and okC and okD) else 1)
