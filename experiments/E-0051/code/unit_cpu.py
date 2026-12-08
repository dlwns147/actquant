"""E-0051 CPU unit test of code/packed_ext.py (no GPU: the E-0048 kernels are replaced by torch references that unpack /
dequantise with the kernels' arithmetic). Two layers (L0: 3-bit g32, ThinK K 32 + V 32; L1: 2-bit g128, K 16, V 0),
B 2, 2 kv heads x 2 query heads, D 128, residual 128, sink 8, prefill 300 tokens, 140 decode steps (crosses a K flush),
with and without the Hadamard rotation. Fake = TF5KIVIFakeCache fed the same keep masks the fake attention forward
computes; its decode attention = fp32 softmax(q K^T / sqrt(D)) V over the K / V its update returns.
Checks: (a) packed K / V as the decode reads them == the fake cache's tensors (fraction equal, max |diff|) after prefill;
(b) decode outputs packed vs fake reference per step (max |diff| / max |ref|)."""
import json, os, sys
SEARCH = os.environ.get('E51_SEARCH', '/NAS/SJ/actquant/search_tf5')
os.chdir(SEARCH); sys.path.insert(0, SEARCH); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402
torch.manual_seed(0)
import model.tf5  # noqa: E402,F401
from model.KIVICache import KIVICacheConfig, _think_key_pruner_query_driven, _think_value_pruner_attention_driven  # noqa: E402
from model.tf5.caches import TF5KIVIFakeCache  # noqa: E402
import quant.kivi_utils.packed_attn as PA  # noqa: E402
import packed_ext as PX  # noqa: E402


def qk_ref(q, kq, ks, km, bits, group_size, scale):
    B, nh, Dq = q.shape
    nkv = kq.shape[1]
    sb2code = {2: 2, 4: 4, 8: 8}[bits]
    k = PX.unpack_dequant(kq, ks, km, group_size, sb2code)  # (B, nkv, D, T)
    return torch.matmul(q.float().view(B, nkv, nh // nkv, Dq), k.float()).view(B, nh, -1) * scale


def pv_ref(p, vq, vs, vm, bits, group_size):
    B, nh, T = p.shape
    nkv = vq.shape[1]
    v = PX.unpack_dequant(vq, vs, vm, group_size, bits)
    return torch.matmul(p.reshape(B, nkv, nh // nkv, T), v.float()).view(B, nh, -1)


PA.qk_logits = qk_ref
PA.pv_out = pv_ref


class Mod:
    def __init__(self, li):
        self.layer_idx = li


def run(rot):
    if rot:
        from model.kv_rotation import enable_kv_rotation
        enable_kv_rotation(parts='kv')
    cfg = KIVICacheConfig(k_bits=[3, 2], v_bits=[3, 2], k_group_size=[32, 128], v_group_size=[32, 128], residual_length=128,
                          packing=True, sink=8)
    cfg.enable_think = True
    cfg.k_pruning_dim = [32, 16]; cfg.v_pruning_dim = [32, 0]
    B, nkv, G, D, T, R = 2, 2, 2, 128, 300, 128
    nh = nkv * G
    dt = torch.bfloat16
    K = (torch.randn(B, nkv, T + 140, D) * torch.linspace(0.2, 4, D)).to(dt)
    V = torch.randn(B, nkv, T + 140, D).to(dt)
    Q = torch.randn(B, nh, T + 140, D).to(dt)
    pk, fk = PX.PackedCacheX(cfg), TF5KIVIFakeCache(cfg)
    res = {}
    for li in range(2):
        k, v, q = K[:, :, :T], V[:, :, :T], Q[:, :, :T]
        old = T - R
        kw = {'query_states': q}
        if cfg.k_pruning_dim[li]:
            kw['key_keep_mask'] = _think_key_pruner_query_driven(k[:, :, :old], q, pruning_dim=cfg.k_pruning_dim[li])[1]
        if cfg.v_pruning_dim[li]:
            kw['value_keep_mask'] = _think_value_pruner_attention_driven(v[:, :, :old], q, k[:, :, :old], pruning_dim=cfg.v_pruning_dim[li])[1]
        fk.update(k, v, li, dict(kw))
        pk.update(k, v, li, {'query_states': q})
    for li in range(2):
        Kp, Vp = pk.dequant_kv(li)
        Kf, Vf = fk.key_states_quant_trans_cache[li], fk.value_states_quant_cache[li]
        res[f'L{li}'] = dict(k_shape=[list(Kp.shape), list(Kf.shape)], v_shape=[list(Vp.shape), list(Vf.shape)],
                             k_frac_equal=float((Kp == Kf).float().mean()), k_maxabs=float((Kp.float() - Kf.float()).abs().max()),
                             v_frac_equal=float((Vp == Vf).float().mean()), v_maxabs=float((Vp.float() - Vf.float()).abs().max()),
                             kmask_equal=bool(torch.equal(pk.key_keep_mask_cache[li], fk.key_keep_mask_cache[li])),
                             vmask_equal=(None if fk.value_keep_mask_cache[li] is None else
                                          bool(torch.equal(pk.value_keep_mask_cache[li], fk.value_keep_mask_cache[li]))),
                             rot=[pk.rot_k[li], pk.rot_v[li]])
    worst = 0.0
    for s in range(140):
        t = T + s
        for li in range(2):
            k1, v1, q1 = K[:, :, t:t + 1], V[:, :, t:t + 1], Q[:, :, t:t + 1]
            kf_, vf_ = fk.update(k1, v1, li)
            scores = torch.matmul(q1.float().view(B, nkv, G, D), kf_.float().transpose(-1, -2)) / D ** 0.5
            ref = torch.matmul(torch.softmax(scores, -1), vf_.float()).view(B, nh, D)
            fk.lazy_update(li)
            pk.update(k1, v1, li)
            out, _ = PX.decode_forward(Mod(li), q1, k1, v1, None, scaling=D ** -0.5, past_key_value=pk)
            d = float((out[:, 0].float() - ref).abs().max() / ref.abs().max())
            worst = max(worst, d)
    res['decode_rel_maxabs'] = worst
    return res


out = {'norot': run(False), 'rot': run(True)}
print(json.dumps(out, indent=1))
ok = all(v['k_frac_equal'] > 0.999 and v['v_frac_equal'] > 0.999 and v['kmask_equal'] and v['vmask_equal'] in (None, True)
         for r in out.values() for kk, v in r.items() if kk.startswith('L')) and all(r['decode_rel_maxabs'] < 0.02 for r in out.values())
print('UNIT', 'PASS' if ok else 'FAIL')
sys.exit(0 if ok else 1)
