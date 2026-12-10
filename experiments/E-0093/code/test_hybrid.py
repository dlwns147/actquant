"""E-0093 step B, hybrid: does a sequence's quantized KV / state in E-0090's hybrid runner depend on its left padding or
on the other sequences of the batch?  Unit test on a 4-layer random-weight Qwen3.5 text model with Qwen3.5-4B's own
layer shapes (layers 0-3 of its config: 3 Gated DeltaNet + 1 full attention; vocab cut to 2048).

Pipeline = hybrid90.py's kv2 arm minus the W4 weights: left-padded batch through model.generate (position ids from
the attention mask), DynamicCache from E-0068 arms.make_cache, KIVI session = e61.Sess61 with per-layer bits {i: 2}
(Sess90.quant_kv is the same code with separate K / V dicts) run after every forward call by arms68.SessProc
(= Proc90 without 'prog'), PACE-4/8 state (arms.pace48_int8buf: prefill 256, decode 8, int8 k/v buffer, calibrated
here on 2 x 1024 random tokens) inside statequant.apply. Decoding is teacher-forced (a logits processor keeps only the
given token) so every run sees the same tokens.

Prompts: lengths 60 / 150 / 300 / 530 -> left pads 470 / 380 / 230 / 0; N decode steps.
  H1 pad identity  : pad id 0 vs pad id 7 (same batch): each row's real-position K / V, states, logits bitwise?
  H2 other rows    : row 0 with rows 1-2 changed (same lengths): bitwise?
  H3 alone vs batch: each row as a batch of 1 vs in the batch of 4, for the quantized arm and the BF16 arm (no KIVI, no
                     PACE): max abs diffs; quantized-token count per row; PACE position counters
  H4 codec on identical values: the batch run's raw (pre-quantization) K / V captured; row r's real part quantized with
                     the alone rule (groups from its own position 0, residual window from its own length) vs what the
                     batch rule stored -> positions that differ; and the batch rule applied to row r by itself (with
                     its pads) vs the batch result (row independence).
"""
import argparse, json, os, sys
import torch

p = argparse.ArgumentParser(); p.add_argument('--device', default='cpu'); p.add_argument('--steps', type=int, default=40)
p.add_argument('--out', required=True); a = p.parse_args()
DEV = a.device
X = '/SSD/actquant_rloop/work/rloop/experiments'
sys.path[:0] = [f'{X}/E-0090/code', f'{X}/E-0068/code', '/SSD/actquant_rloop/E-0054/hybridquant/src', '/SSD/actquant_rloop/E-0054/StateQuant/src']
import arms as A, arms68 as R
from e61 import Sess61, KV_G, KV_R, fq_masked
from common59 import fq_asym
import statequant as sq
from transformers import LogitsProcessorList
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

c = json.load(open('/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B/config.json'))['text_config']
c.update(num_hidden_layers=4, layer_types=c['layer_types'][:4], vocab_size=2048, mtp_num_hidden_layers=0)
c.pop('model_type', None)
torch.manual_seed(0)
cfg = Qwen3_5TextConfig(**c); cfg._attn_implementation = 'sdpa'
m = Qwen3_5ForCausalLM(cfg).to(DEV, torch.bfloat16).eval()
for q in m.parameters(): q.requires_grad_(False)
ATT = [i for i, t in enumerate(cfg.layer_types) if t == 'full_attention']; REC = [i for i, t in enumerate(cfg.layer_types) if t != 'full_attention']
g = torch.Generator().manual_seed(1)
pace, rep = A.pace48_int8buf(m, torch.randint(10, 2048, (2, 1024), generator=g).to(DEV))
LENS = [60, 150, 300, 530]; N = a.steps; B = len(LENS); T0 = max(LENS)
PROMPTS = [torch.randint(10, 2048, (n,), generator=g) for n in LENS]
GEN = torch.randint(10, 2048, (B, N), generator=g)
ALT = [torch.randint(10, 2048, (n,), generator=g) for n in LENS]


class Force:
    def __init__(s, toks): s.t, s.n = toks.to(DEV), 0
    def __call__(s, ids, sc):
        o = torch.full_like(sc, -1e9); o[torch.arange(sc.shape[0]), s.t[:, s.n]] = 0; s.n += 1; return o


POS = []


def hook(mod, args, kw):
    if kw.get('position_ids') is not None: POS.append(kw['position_ids'].detach().cpu().clone())


m.model.register_forward_pre_hook(hook, with_kwargs=True)


def run(prompts, gens, quant=True, pad=0, capture=False):
    L = max(len(x) for x in prompts); Bn = len(prompts)
    ids = torch.full((Bn, L), pad, dtype=torch.long); am = torch.zeros(Bn, L, dtype=torch.long)
    for r, x in enumerate(prompts): ids[r, L - len(x):] = x; am[r, L - len(x):] = 1
    ids, am = ids.to(DEV), am.to(DEV)
    rt = R.ArmRuntime(m, 'a4' if quant else 'a0', pace if quant else None); cache = rt.make_cache(); pr = []; raw = None
    if quant:
        sess = Sess61(m, dict(w=4, wq=None, kv={i: 2 for i in ATT}, state='fp')); assert sess.att == ATT
        if capture:
            raw = {i: [None, None] for i in ATT}; orig = sess.quant_kv
            def qk(cache_, valid=None):
                for i in ATT:
                    K, V = cache_.layers[i].keys, cache_.layers[i].values
                    if raw[i][0] is None or raw[i][0].shape[2] < K.shape[2]:
                        n0 = 0 if raw[i][0] is None else raw[i][0].shape[2]; d0 = sess.kv_done.get(i, 0)
                        # positions not yet quantized are raw now; positions < d0 were captured raw earlier
                        newK, newV = K[:, :, n0:].clone(), V[:, :, n0:].clone()
                        raw[i] = [newK, newV] if raw[i][0] is None else [torch.cat([raw[i][0], newK], 2), torch.cat([raw[i][1], newV], 2)]
                        assert d0 <= n0
                return orig(cache_, valid)
            sess.quant_kv = qk
        pr = [R.SessProc(sess, cache, am.bool())]
    del POS[:]
    with torch.no_grad(), rt.context():
        out = m.generate(input_ids=ids, attention_mask=am, past_key_values=cache, max_new_tokens=N, do_sample=False, pad_token_id=pad,
                         eos_token_id=None, logits_processor=LogitsProcessorList(pr + [Force(gens)]), output_logits=True, return_dict_in_generate=True)
    lg = torch.stack(out.logits, 1).float()          # raw logits before processors (B, N, V)
    rows = []
    for r, x in enumerate(prompts):
        pd = L - len(x); d = dict(lg=lg[r], pad=pd)
        for i in ATT:
            d[f'K{i}'] = cache.layers[i].keys[r, :, pd:].clone(); d[f'V{i}'] = cache.layers[i].values[r, :, pd:].clone()
        for i in REC:
            d[f'S{i}'] = cache.layers[i].recurrent_states[0][r].clone() if hasattr(cache.layers[i], 'recurrent_states') else None
            cs = getattr(cache.layers[i], 'conv_states', None); d[f'C{i}'] = None if cs is None else (cs[0] if isinstance(cs, (list, tuple, dict)) else cs)[r].clone()
        if quant: d['n_quant'] = sess.kv_done[ATT[0]] - pd
        rows.append(d)
    pos0 = POS[0] if POS else None
    return rows, raw, am, pos0


def cmp(x, y):
    if x is None or y is None: return None
    d = (x.float() - y.float()).abs()
    return dict(equal=bool(torch.equal(x, y)), max_abs=float(d.max()), rel=float(d.norm() / y.float().norm().clamp_min(1e-12)), n_diff=int((d > 0).sum()))


def cmp_rows(X1, Y1, label, keys=None):
    out = []
    for r, (x, y) in enumerate(zip(X1, Y1)):
        row = dict(test=label, row=r, prompt_len=len(PROMPTS[r]) if r < len(PROMPTS) else None)
        for k in x:
            if k in ('pad', 'n_quant'): row[k] = (x[k], y.get(k)); continue
            row[k] = cmp(x[k], y[k])
        out.append(row)
    return out


res = dict(device=DEV, lens=LENS, steps=N, att_layers=ATT, rec_layers=REC, pace_hi_heads={int(k): torch.nonzero(v).view(-1).tolist() for k, v in pace.masks.items()})
bq, raw, am, posb = run(PROMPTS, GEN, quant=True, pad=0, capture=True)
res['position_ids_prefill_batch'] = {r: dict(pads=int((am[r] == 0).sum()), first_real=int(posb[..., r, int((am[r] == 0).sum())].flatten()[0]) if posb is not None else None,
                                            last=int(posb[..., r, -1].flatten()[0]) if posb is not None else None, ndim=list(posb.shape) if posb is not None else None) for r in range(B)}
bq7, _, _, _ = run(PROMPTS, GEN, quant=True, pad=7)
res['H1_pad_id_0_vs_7'] = cmp_rows(bq, bq7, 'H1')
oq, _, _, _ = run([PROMPTS[0]] + ALT[1:3] + [PROMPTS[3]], GEN, quant=True, pad=0)
res['H2_other_rows_changed'] = cmp_rows([bq[0], bq[3]], [oq[0], oq[3]], 'H2')
aq = [run([PROMPTS[r]], GEN[r:r + 1], quant=True)[0][0] for r in range(B)]
res['H3_quant_alone_vs_batch'] = cmp_rows(bq, aq, 'H3q')
bf, _, _, _ = run(PROMPTS, GEN, quant=False)
af = [run([PROMPTS[r]], GEN[r:r + 1], quant=False)[0][0] for r in range(B)]
res['H3_bf16_alone_vs_batch'] = cmp_rows(bf, af, 'H3bf')
# H4: codec on identical raw values
h4 = []
for i in ATT:
    Kr, Vr = raw[i]; Tn = Kr.shape[2]; tb = ((Tn - KV_R) // KV_G) * KV_G
    valid = torch.cat([am.bool(), torch.ones(B, Tn - am.shape[1], dtype=torch.bool, device=am.device)], 1)
    for r in range(B):
        pd = int((am[r] == 0).sum()); n = Tn - pd; ta = ((n - KV_R) // KV_G) * KV_G
        Kb = bq[r][f'K{i}']; Vb = bq[r][f'V{i}']                               # stored by the batch rule (real part)
        Ko = Kr[r:r + 1, :, pd:].clone(); Vo = Vr[r:r + 1, :, pd:].clone()         # alone rule on the same raw values
        Ko[:, :, :ta] = fq_masked(Ko[:, :, :ta], 2, KV_G, -2, None); Vo[:, :, :ta] = fq_asym(Vo[:, :, :ta], 2, KV_G, -1)
        dK = (Ko[0].float() - Kb.float()).abs().amax((0, 2)); dV = (Vo[0].float() - Vb.float()).abs().amax((0, 2))
        Ks = Kr[r:r + 1].clone(); Ks[:, :, :tb] = fq_masked(Ks[:, :, :tb], 2, KV_G, -2, valid[r:r + 1, None, :tb, None])  # batch rule, row by itself
        Vs = Vr[r:r + 1].clone(); Vs[:, :, :tb] = fq_asym(Vs[:, :, :tb], 2, KV_G, -1)
        h4.append(dict(layer=i, row=r, pads=pd, own_len=n, quantized_alone_rule=ta, quantized_batch_rule=tb - pd,
                       K_positions_differ=int((dK > 0).sum()), V_positions_differ=int((dV > 0).sum()),
                       K_first_group_real_tokens_batch=(KV_G - pd % KV_G) % KV_G or KV_G, K_max_abs=float(dK.max()), V_max_abs=float(dV.max()),
                       K_rel=float((Ko[0].float() - Kb.float()).norm() / Kb.float().norm()),
                       batch_rule_row_alone_bitwise=dict(K=bool(torch.equal(Ks[0, :, pd:], Kb)), V=bool(torch.equal(Vs[0, :, pd:], Vb)))))
res['H4_codec_alignment'] = h4
# PACE rounding positions in each row's own coordinates (prefill period 256 in padded coordinates, then every 8 decode tokens)
L = T0
res['H5_pace_round_positions_own'] = {r: dict(pads=L - LENS[r], prefill_rounds_own=[t - (L - LENS[r]) for t in range(256, L + 1, 256) if t - (L - LENS[r]) > 0],
                                             alone_prefill_rounds_own=list(range(256, LENS[r] + 1, 256)),
                                             first_decode_round_own=next(t - (L - LENS[r]) for t in range(L + 1, L + N + 9) if t % 8 == 0),
                                             alone_first_decode_round_own=next(t for t in range(LENS[r] + 1, LENS[r] + 9) if t % 8 == 0)) for r in range(B)}
os.makedirs(a.out, exist_ok=True)
json.dump(res, open(f'{a.out}/hybrid_{DEV}.json', 'w'), indent=1)


def summ(rows):
    o = []
    for r in rows:
        ks = [k for k, v in r.items() if isinstance(v, dict) and 'equal' in v]
        o.append((r['row'], all(r[k]['equal'] for k in ks), {k: (r[k]['equal'], round(r[k]['max_abs'], 4)) for k in ks if k != 'lg' and not r[k]['equal']}, ('lg', r['lg']['equal'], round(r['lg']['max_abs'], 4)), r.get('n_quant')))
    return o


print('position_ids', res['position_ids_prefill_batch'])
for k in ('H1_pad_id_0_vs_7', 'H2_other_rows_changed', 'H3_quant_alone_vs_batch', 'H3_bf16_alone_vs_batch'):
    print(k, summ(res[k]))
for x in h4: print('H4', x)
print('H5', res['H5_pace_round_positions_own'])
