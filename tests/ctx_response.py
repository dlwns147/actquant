"""CONTEXT-RESPONSE FIDELITY: A SEARCH METRIC THAT READS WHAT THE MODEL TAKES FROM FAR CONTEXT (rule fixed 11-08 00:32, before any value; user 11-08: new kinds of search metric, analysis, not only accuracy). Goal: one benchmark-agnostic search that orders equal-memory trades. Why: far_struct.py shows J explains about a tenth of the within-budget internal differences; a next-token error on prose is mostly the local prior, shared by any context.
Measure: each search document is run as is and with one half of its far region replaced by the same positions of another search document (older half, then newer half; far = the user turn before the residual window; no needle, no benchmark text). On the 512 scored tokens, which are unchanged: d_F = log p(edit) - log p(orig) for FP16, d_Q the same for the config, both centred under w = mean FP16 probability. d_Q - d_F = e(edit) - e(orig), e = the config's log-prob error: error shared by both contexts cancels, what is left is error that depends on the context.
CR = sum_t sum_v w (d_Q - d_F)^2 / sum_t sum_v w d_F^2. Gain = sum w d_Q d_F / sum w d_F^2 (below 1: the config responds less to its context than FP16). Per document, per edit, per band of FP16's response (lowest half, next 40 %, top 10 % of tokens). J of the same forward passes comes with it.
GATES, internal, no benchmark: G0 floor: the all-16 path gives CR below 10 % of the mildest single axis. G1 stable: split-half over documents, Spearman within budget >= 0.9. G2 price: MLP W / attention W ratio of CR below that ratio of J at 3 bits and 2 bits, document bootstrap CI below 1 for ratio of ratios. G3 new: within budget, share of CR variance not explained by ln J and part totals >= 50 %, held-out budgets.
Consequence: all pass -> causal read on the 8 swap configs (does CR follow the part that is swapped), then CR enters stage 2 as an objective next to J, Llama arm on the corrected search, 50 x 200, finals judged on all benchmarks. G2 fails -> the context path is not priced differently from J. G3 fails -> CR is J in another form. Both -> closed; next the vector search on far_struct directions.
Prediction: all pass; gain below 1 for attention W and K pruning, near 1 for MLP W.
CONTEXT GAIN (rule fixed 11-08 02:30 11-08 after reading the 27 single-axis rows, before any box or benchmark value of gain; user 11-08: 'good search metrics would be the kick'). Read so far: G0 FAILS as written (all-16 path 0.0089, V 4 bits 0.0096, itself at the floor, as its J is; box configs sit near 0.3); G2 FAILS (ratio of ratios 0.85 at 3 bits, 1.65 at 2 bits): CR is another volume of disagreement. The one prediction that held is gain: attention W 3 bits 0.851, MLP W 3 bits 0.958, attention 2 bits 0.356, MLP 0.717.
Theory: split the config's context response into signal and noise, y = g x + e. CR is the volume (1 - g)^2 + s, only the shrinkage g is directional (arXiv 2606.19558: KL measures displacement, not direction). In section 4b's model the context supplies the margin, so m_i -> g m_i + noise: shrinkage takes a share of every margin, which flips items in proportion to z phi(z), and so its effect on the score depends on the operating point; this is a mechanism for the prices that moved with the budget (saturation test, 01:39, MOVING). J, a sum of squares, is blind to the sign of the error along x.
Metrics: D = 1 - g; d = ln(g ^ 2 / s), s = CR - D ^ 2 (signal to noise of the context read).
C1 PRICE: attention / MLP per byte of D at 3 bits (same-bit ratio x 4.2), document bootstrap: CI lower above J's 3.07. C2 STABLE: split-half over documents, Spearman within budget >= 0.9. C3 NEW: >= 50 % of within-budget variance not explained by ln J and part totals, held-out budgets. Both for D and d.
C4 ORDER, decides: Llama 16K, 32K, 15 lowest-J configs per budget, clear RULER pairs: share won by lower D, and by higher d, vs lower fixed J; budget-bootstrap CI of the difference above 0 at both cells, for either metric (two tries: reported as such). Readouts, no decision: Spearman within budget with LongBench, HELMET and LongProc on the 30 finals.
Consequence: C1-C3 and C4 pass -> the metric enters stage 2 as an objective next to J on the corrected Llama search, 50 x 200, then stage 1 by the uniform rule, then Qwen3 and Qwen2.5, finals judged per budget on all benchmarks; cost is 3 forwards per config against 1, so one edit (2 forwards) is checked first. C4 fails while C1-C3 pass -> context shrinkage is real but does not order configs: read gain per band and per edit at the budgets where it loses. C2 or C3 fail -> gain is J in another form, closed. Then the next new kind: error growth, how much a small perturbation grows through a searched config (Lyapunov reading of arXiv 2603.20991).
Prediction: C1, C2, C3 pass; C4 passes at 32K, open at 16K.
    python tests/ctx_response.py --plan <plan.json> --shard i --n_shard N --awq_table ... --model_path ... --model_name ... --config ..."""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BANDS = (0.5, 0.9)


class Edited:
    """The corpus three times: index d, n + d (older half of the far region from the next document), 2n + d (newer half)."""

    def __init__(self, base, ids, a, e):
        self.base, self.n, self.a, self.m, self.e = base, len(base), a, (a + e) // 2, e
        self.donor = {d: ids[(i + 1) % len(ids)] for i, d in enumerate(ids)}

    def __len__(self):
        return 3 * self.n

    def __getitem__(self, i):
        k, d = divmod(i, self.n)
        x = list(self.base[d])
        if k:
            lo, hi = (self.a, self.m) if k == 1 else (self.m, self.e)
            t = x[0].clone()
            t[lo:hi] = self.base[self.donor[d]][0][lo:hi]
            x[0] = t
        return tuple(x)


def response(lq0, lp0, lq1, lp1, chunk=64):
    """Sums per FP16-response band: num, den, cross; rows are tokens of one document (full vocabulary, float32)."""
    import torch
    num, den, crs = [], [], []
    for s in range(0, lq0.shape[0], chunk):
        a, b, c, d = lq0[s:s + chunk], lp0[s:s + chunk], lq1[s:s + chunk], lp1[s:s + chunk]
        w = 0.5 * (b.exp() + d.exp())
        w = w / w.sum(-1, keepdim=True)
        f = d - b
        q = c - a
        f = f - (w * f).sum(-1, keepdim=True)
        q = q - (w * q).sum(-1, keepdim=True)
        num.append((w * (q - f) ** 2).sum(-1)); den.append((w * f * f).sum(-1)); crs.append((w * q * f).sum(-1))
    num, den, crs = torch.cat(num), torch.cat(den), torch.cat(crs)
    o = den.argsort(); n = len(o); cut = [0, int(BANDS[0] * n), int(BANDS[1] * n), n]
    return [[float(v[o[cut[i]:cut[i + 1]]].sum()) for v in (num, den, crs)] for i in range(3)]


def main(a):
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    import torch
    from accelerate import Accelerator
    import evaluator as EV
    from model.kv_rotation import enable_kv_rotation, self_test
    from utils.func import process_dtype
    from utils.data import chat_affixes
    from utils.eval import get_tokenizer
    import utils.eval as _ue
    plan = json.load(open(a.plan)); P = plan['protocol']
    os.environ['KV_STRIDE_KEEP'] = '1'
    os.makedirs(plan['out'], exist_ok=True)
    out = os.path.join(plan['out'], f'shard{a.shard}.jsonl')
    done = {json.loads(l)['id'] for l in open(out)} if os.path.exists(out) else set()
    todo = [c for c in plan['configs'][a.shard::a.n_shard] if c['id'] not in done]
    print(f'[ctx] {len(todo)} configs (shard {a.shard}/{a.n_shard})', flush=True)
    if not todo:
        return
    self_test(); enable_kv_rotation(parts='kv')
    config = json.load(open(a.config))[a.model_name]; acc = Accelerator(); mid = f'{a.model_path}/{a.model_name}'
    ids = P['doc_ids']; pre, post = chat_affixes(get_tokenizer(mid), '')
    lo = len(pre); hi = P['seqlen'] - P['last_tokens'] - len(post) - P['residual_length']
    print(f'[ctx] far region [{lo}, {hi}) of {P["seqlen"]}', flush=True)
    orig_gl = EV.get_loader

    def gl(name, *x, **k):
        ld = orig_gl(name, *x, **k)
        if ld is None:
            return None
        return type('L', (), dict(dataset=Edited(ld.dataset, ids, lo, hi), batch_size=ld.batch_size))()
    EV.get_loader = gl
    n = P['n_sample']; order = [d + k * n for d in ids for k in range(3)]
    ev = EV.LlamaEvaluator(
        config, accelerator=acc, device_map={'': 0}, model_id=mid,
        method={'w': ['awq_table'], 'kv': ['kivi', 'think']}, seqlen=P['seqlen'], min_seqlen=P['min_seqlen'], n_sample=n,
        datasets=[P['dataset']], dtype=process_dtype('bfloat16'), bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
        group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]},
        residual_length=P['residual_length'], attn_sink=P['attn_sink'], k_quant_scheme='channel', v_quant_scheme='token',
        loss_func=P['loss_func'], last_tokens=P['last_tokens'], awq_table=a.awq_table, doc_ids=order, dense_logits_device='cpu')
    S = dict(c=0, base=None, rows=[])
    JSD0 = _ue.JSD

    class Cap(JSD0):
        def forward(self, p, q):
            k = S['c'] % 3; S['c'] += 1
            lq, lp = p.float().log_softmax(-1), q.float().log_softmax(-1)
            if k == 0:
                S['base'] = (lq, lp); S['rows'].append([])
            else:
                S['rows'][-1].append(response(S['base'][0], S['base'][1], lq, lp))
            return super().forward(p, q)
    _ue.JSD = Cap
    for ci, c in enumerate(todo):
        _ue.PER_SEQ = []; S.update(c=0, base=None, rows=[])
        with torch.no_grad():
            ev.eval(acc, c['arch'], 'loss', loss_func=P['loss_func'], stride=P['stride'], prefill_prompt=P['prefill_prompt'], score=P.get('score', 'last'))
        v = list(_ue.PER_SEQ); _ue.PER_SEQ = None
        assert len(v) == 3 * len(ids) and len(S['rows']) == len(ids), (len(v), len(S['rows']))
        open(out, 'a').write(json.dumps(dict(id=c['id'], J=v, R=S['rows'])) + '\n')
        R = np.array(S['rows']); torch.cuda.empty_cache()
        print(f"[ctx] {ci + 1}/{len(todo)} {c['id']} J {np.mean(v[0::3]):.5f} CR {R[..., 0].sum() / R[..., 1].sum():.4f} gain {R[..., 2].sum() / R[..., 1].sum():.4f} top band CR {R[:, :, 2, 0].sum() / R[:, :, 2, 1].sum():.4f}", flush=True)
    print('[ctx] done', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for x in ('plan', 'awq_table', 'model_path', 'model_name', 'config'):
        p.add_argument(f'--{x}', required=True)
    p.add_argument('--shard', type=int, default=0); p.add_argument('--n_shard', type=int, default=1)
    main(p.parse_args())
