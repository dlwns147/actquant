"""E-0048 diagnosis: on identical inputs (the q and the packed cache of a real decode step), per layer and head, compare
the OLD packed decode (kivi_gemv, bf16 logits, km-centred cache) and the NEW kernels against an fp32 reference on the
same quantised values, and the fake-quant numerics (SDPA in bf16 on bf16-dequantised, uncentred K / V).

Run with arm 'old' (TF5KIVIDynamicCache + the original forward): at decode steps --steps, every layer's
forward_for_kivi_gemv call is intercepted, the variants are computed, then the original forward runs (the model goes on).
Per (layer, head): max |raw q.k| (unscaled; uncentred = what the old kernel would hold without km, centred = what it holds),
max |scaled logit|, and for old / new / fake: max |delta logit| vs fp32 ref, total variation of the softmax, relative
output error; plus fp16-overflow counts (|raw q.k| > 65504).
  python3 -u diag.py --model qwen25 --configs b2_g128_s0_t0,b4_g32_s0_t0 --units json_kv_L16384_0,wikitext2_L16384_0 --out <dir>
"""
import argparse, json, math, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import model.kivi_utils as KU  # noqa: E402
from quant.kivi_utils.matmul import cuda_bmm_fA_qB_outer  # noqa: E402
from quant.kivi_utils import packed_attn as PA  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True); ap.add_argument('--configs', default='b2_g128_s0_t0,b4_g32_s0_t0')
ap.add_argument('--units', default='json_kv_L16384_0,wikitext2_L16384_0'); ap.add_argument('--steps', default='0,1,8')
ap.add_argument('--out', required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
dev = torch.device('cuda:0')
M, tok, mpath = C.load(a.model)
C.convert(M, tok, a.model)
P = {p['unit']: p for p in C.prompts(tok, a.model, [2048, 16384], 8, os.path.join(C.EXP, 'results', 'inputs'))}
ORIG = KU.forward_for_kivi_gemv
STEPS = set(int(x) for x in a.steps.split(','))
STATE = dict(step=-1, rows=[])


def deq_k(kq, ks, km, g, b):
    pf = 32 // b
    codes = torch.stack([(kq >> (i * b)) & (2 ** b - 1) for i in range(pf)], -1).flatten(-2).float()
    return codes * ks.float().repeat_interleave(g, -1) + km.float().repeat_interleave(g, -1)  # (B, nkv, D, T)


def deq_v(vq, vs, vm, g, b):
    pf = 32 // b
    codes = torch.stack([(vq >> (i * b)) & (2 ** b - 1) for i in range(pf)], -1).flatten(-2).float()
    return codes * vs.float().repeat_interleave(g, -1) + vm.float().repeat_interleave(g, -1)  # (B, nkv, T, D)


def tv(p, q):
    return 0.5 * (p - q).abs().sum(-1)


def intercept(module, query_states, key_states, value_states, attention_mask=None, dropout=0.0, scaling=1.0,
              past_key_value=None, **kw):
    if STATE['step'] in STEPS:
        c = past_key_value; li = module.layer_idx; kc = module.config.kivi_config
        b, g = kc.k_bits[li], kc.k_group_size[li]
        B, nh, _, D = query_states.shape
        nkv = c.value_states_full_cache[li].shape[1]; R = nh // nkv
        q = query_states[:, :, 0].float()
        Kc = torch.cat([deq_k(c.key_states_quant_trans_cache[li], c.key_scale_trans_cache[li], c.key_mn_trans_cache[li], g, b).transpose(2, 3),
                        c.key_states_full_cache[li].float()], 2)  # centred keys, fp32 dequant (B, nkv, T, D)
        km = c.km[li].float()  # (B, nkv, 1, D)
        V = torch.cat([deq_v(c.value_states_quant_cache[li], c.value_scale_cache[li], c.value_mn_cache[li], kc.v_group_size[li], kc.v_bits[li]),
                       c.value_states_full_cache[li].float()], 2)
        qv = q.view(B, nkv, R, D)
        raw_c = torch.einsum('bkrd,bktd->bkrt', qv, Kc).reshape(B, nh, -1)  # unscaled, centred
        raw_u = raw_c + torch.einsum('bkrd,bkd->bkr', qv, km[:, :, 0]).reshape(B, nh, 1)  # unscaled, uncentred
        ref_l = raw_c * scaling
        ref_p = torch.softmax(ref_l, -1)
        ref_o = torch.einsum('bkrt,bktd->bkrd', ref_p.view(B, nkv, R, -1), V).reshape(B, nh, D)
        # OLD: the original forward's math, step by step
        oq = cuda_bmm_fA_qB_outer(g, query_states, c.key_states_quant_trans_cache[li], c.key_scale_trans_cache[li],
                                  c.key_mn_trans_cache[li], b)
        of = torch.matmul(query_states, KU.repeat_kv(c.key_states_full_cache[li], R).transpose(2, 3))
        old_l = (torch.cat([oq, of], -1) * scaling)[:, :, 0]
        old_p_lp = torch.softmax(old_l, -1, dtype=torch.float32).to(query_states.dtype)
        vfl = c.value_states_full_cache[li].shape[-2]
        old_o = cuda_bmm_fA_qB_outer(kc.v_group_size[li], old_p_lp[:, :, None, :-vfl], c.value_states_quant_cache[li],
                                     c.value_scale_cache[li], c.value_mn_cache[li], kc.v_bits[li])
        old_o = old_o + torch.matmul(old_p_lp[:, :, None, -vfl:], KU.repeat_kv(c.value_states_full_cache[li], R))
        old_o = old_o[:, :, 0].float()
        # OLD logits but with fp32 output of the same kernel math (isolates the bf16 store of unscaled logits)
        # NEW kernels on the same packed data
        nq = PA.qk_logits(q, c.key_states_quant_trans_cache[li], c.key_scale_trans_cache[li], c.key_mn_trans_cache[li], b, g, scaling)
        new_l = torch.cat([nq, (torch.einsum('bkrd,bktd->bkrt', qv, c.key_states_full_cache[li].float()).reshape(B, nh, -1) * scaling)], -1)
        new_p = torch.softmax(new_l, -1)
        Tq = c.value_states_quant_cache[li].shape[-2]
        new_o = PA.pv_out(new_p[..., :Tq], c.value_states_quant_cache[li], c.value_scale_cache[li], c.value_mn_cache[li],
                          kc.v_bits[li], kc.v_group_size[li]) + \
            torch.einsum('bkrt,bktd->bkrd', new_p[..., Tq:].reshape(B, nkv, R, -1), c.value_states_full_cache[li].float()).reshape(B, nh, D)
        # FAKE numerics: bf16 dequantised uncentred K (as KIVIFakeCache stores), SDPA in bf16
        dt = query_states.dtype
        Ku = (Kc + km).to(dt); Vb = V.to(dt)
        fk_o = F.scaled_dot_product_attention(query_states, KU.repeat_kv(Ku, R), KU.repeat_kv(Vb, R), scale=scaling)[:, :, 0].float()
        fk_l = (torch.einsum('bkrd,bktd->bkrt', query_states[:, :, 0].float().view(B, nkv, R, D), Ku.float()).reshape(B, nh, -1)
                - torch.einsum('bkrd,bkd->bkr', qv, km[:, :, 0]).reshape(B, nh, 1)) * scaling  # fp32 logits of bf16 K (centred for comparison)
        ref_on = ref_o.norm(dim=-1).clamp_min(1e-6)

        def stats(l, p, o):
            return dict(dlogit=(l.float() - ref_l).abs().amax(-1)[0], tv=tv(p.float(), ref_p)[0],
                        oerr=((o - ref_o).norm(dim=-1) / ref_on)[0])
        S_old = stats(old_l, old_p_lp, old_o)
        S_new = stats(new_l, new_p, new_o)
        S_fk = stats(fk_l, torch.softmax(fk_l, -1), fk_o)
        T = raw_c.shape[-1]
        for h in range(nh):
            STATE['rows'].append(dict(
                step=STATE['step'], layer=li, head=h, T=T,
                raw_abs_max_uncentred=raw_u[0, h].abs().max().item(), raw_abs_max_centred=raw_c[0, h].abs().max().item(),
                scaled_logit_max=ref_l[0, h].max().item(), scaled_logit_range=(ref_l[0, h].max() - ref_l[0, h].min()).item(),
                fp16_overflow_uncentred=int((raw_u[0, h].abs() > 65504).sum()), fp16_overflow_centred=int((raw_c[0, h].abs() > 65504).sum()),
                p_max=ref_p[0, h].max().item(),
                old_dlogit=S_old['dlogit'][h].item(), old_tv=S_old['tv'][h].item(), old_oerr=S_old['oerr'][h].item(),
                new_dlogit=S_new['dlogit'][h].item(), new_tv=S_new['tv'][h].item(), new_oerr=S_new['oerr'][h].item(),
                fake_dlogit=S_fk['dlogit'][h].item(), fake_tv=S_fk['tv'][h].item(), fake_oerr=S_fk['oerr'][h].item()))
    return ORIG(module, query_states, key_states, value_states, attention_mask, dropout=dropout, scaling=scaling,
                past_key_value=past_key_value, **kw)


out = open(os.path.join(a.out, f'diag_{a.model}.jsonl'), 'a')
for cfg in a.configs.split(','):
    for u in a.units.split(','):
        p = P[u]
        C.set_cfg(M, cfg, 'old')
        KU.forward_for_kivi_gemv = intercept
        cache = C.make_cache(M, 'old')
        x = torch.tensor([p['ids']], device=dev)
        STATE['rows'] = []; STATE['step'] = -1
        o = M(x, cache=cache, use_cache=True, logits_to_keep=1)
        t = int(o.logits[0, -1].argmax())
        for s in range(max(STEPS) + 1):
            STATE['step'] = s
            o = M(torch.tensor([[t]], device=dev), cache=cache, use_cache=True)
            t = int(o.logits[0, -1].argmax())
        KU.forward_for_kivi_gemv = ORIG
        for r in STATE['rows']:
            r.update(model=a.model, config=cfg, unit=u)
            out.write(json.dumps(r) + '\n')
        out.flush()
        rows = STATE['rows']
        def mx(k): return max(r[k] for r in rows)  # noqa: E704
        def mean(k): return sum(r[k] for r in rows) / len(rows)  # noqa: E704
        print(f'[diag] {a.model} {cfg} {u}: raw|qk| max uncentred {mx("raw_abs_max_uncentred"):.0f} centred {mx("raw_abs_max_centred"):.0f}; '
              f'dlogit max old {mx("old_dlogit"):.3f} new {mx("new_dlogit"):.2e} fake {mx("fake_dlogit"):.3f}; '
              f'TV mean old {mean("old_tv"):.2e} new {mean("new_tv"):.2e} fake {mean("fake_tv"):.2e}; '
              f'oerr mean old {mean("old_oerr"):.2e} new {mean("new_oerr"):.2e} fake {mean("fake_oerr"):.2e}', flush=True)
        del cache, o
        torch.cuda.empty_cache()
print('[diag] done', flush=True)
