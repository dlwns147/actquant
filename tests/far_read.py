"""FAR-READ FIDELITY: A BENCHMARK-FREE SEARCH METRIC FOR WHAT LONG-CONTEXT TASKS USE (PROJECT.md section 4b; user 11-05: 'we need to use better
search metrics'). GPU side; plan + rule: SJ/actquant/twin/far_read.py.
Each attention layer reads r = sum_s w_s V_s. The search loss sees the read only through next-token prose prediction, where the newest
tokens carry most of it. Here the read is split at the position of each query's chunk: far = cached tokens older than the residual window
(s < S - T - R; T = chunk length, R = residual_length), near = the rest; r_far and r_near per head at every scored chunk of the stage-2
protocol, compared with the same read of the FP16 reference config (the all-16 config, idx 0 of the axis study) on the same tokens.
Row per config: far / near squared error and the reference norms, per (document, layer) and per (layer, head), + the per-document JSD of the
same forward passes (the search loss, so both come from one run). No repo file is modified: attention_forward is wrapped in the kivi modules.
Self-check at start: r_far + r_near must reproduce the attention output the model computed; the reference re-run as a config (first in the plan) gives the rounding floor.
    python tests/far_read.py --plan <plan.json> --shard i --n_shard N --awq_table ... --model_path ... --model_name ... --config ...
    (sbatch/actquant/awq_table.sh script mode)"""
import argparse
import math
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ST = dict(mode=None, doc=-1, chunk=-1, ref={}, check=[], set='prose', corr=False)


def install(R, nl, nh, nd):
    import torch
    import model.kivi_utils as KU
    orig = KU.attention_forward

    def capture(mod, q, k, v, mask, scaling):
        g = mod.num_key_value_groups if hasattr(mod, 'num_key_value_groups') else 1
        k, v = KU.repeat_kv(k, g).float(), KU.repeat_kv(v, g).float(); q = q.float()
        A = q @ k.transpose(2, 3) * scaling
        if mask is not None:                        # a single-token chunk may come without a causal mask
            m = mask[:, :, :, :k.shape[-2]]
            A = A.masked_fill(~m, float('-inf')) if m.dtype == torch.bool else A + m.float()
        nf = k.shape[-2] - q.shape[2] - R
        assert nf > 0, 'no far tokens'
        if ST['corr']:
            A = jensen(mod, q, k, A, nf, scaling)
        w = torch.softmax(A, dim=-1)
        return w[..., :nf] @ v[..., :nf, :], w[..., nf:] @ v[..., nf:, :], w[..., :nf].sum(-1)

    def jensen(mod, q, k, A, nf, scaling):
        """Second-order removal of the softmax bias of quantized keys (Jensen bias, arXiv 2605.26266): E[exp(a + e)] = exp(a + Var(e) / 2), e = scaling q . dk, dk uniform over the step.
        Steps come from the cached keys alone, in the rotated basis the cache quantizes in: min-max per channel per group of k_group_size tokens; the first group holds the sink and stays FP16."""
        from model.kv_rotation import basis
        cfg = mod.config.kivi_config; li = mod.layer_idx; bits, gs = cfg.k_bits[li], cfg.k_group_size[li]; ng = nf // gs
        if bits >= 16 or ng < 2:
            return A
        B, h, _, D = k.shape; H = basis(D, k.device, k.dtype)
        K = (k[..., :ng * gs, :] @ H).view(B, h, ng, gs, D)
        step = (K.amax(3) - K.amin(3)) / (2 ** bits - 1); step[:, :, 0] = 0
        keep = k[..., gs:2 * gs, :].abs().sum(2, keepdim=True) > 0            # pruned K channels are exact zeros
        var = scaling ** 2 * ((q * keep) @ H) ** 2 @ (step ** 2 / 12).transpose(2, 3)
        A = A.clone(); A[..., :ng * gs] -= .5 * var.repeat_interleave(gs, -1)
        return A

    def wrapped(mod, pkv):
        is_prefill, iface = orig(mod, pkv)
        li = mod.layer_idx
        if pkv is None:
            return is_prefill, iface
        if is_prefill:
            if li == 0:
                ST['doc'] += 1; ST['chunk'] = -1
            return is_prefill, iface

        def g(self_, q, k, v, mask, **kw):
            if li == 0:
                ST['chunk'] += 1
            out = iface(self_, q, k, v, mask, **kw)
            if ST['mode'] == 'gen':
                return out
            rf, rn, fm = capture(self_, q, k, v, mask, kw.get('scaling', self_.scaling))
            key_ = (ST['set'], ST['doc'], ST['chunk'], li)
            if len(ST['check']) < 8:
                o = out[0].float(); o = o if o.shape == rf.shape else o.transpose(1, 2)
                ST['check'].append(float(((rf + rn - o) ** 2).sum() / (o ** 2).sum()))
            if 'fm' in ST:
                ST['fm'][ST['doc'], li] += float(fm.sum()); ST['nt'][ST['doc'], li] += fm.numel()
            if ST['mode'] == 'ref':
                ST['ref'][key_] = (rf.half().cpu(), rn.half().cpu(), fm.half().cpu())
                t = rf + rn; d = ST['doc']
                ST['nrm_far_dl'][d, li] += float((rf ** 2).sum()); ST['nrm_tot_dl'][d, li] += float((t ** 2).sum())
                ST['nrm_near_dl'][d, li] += float((rn ** 2).sum()); ST['nrm_tot_lh'][li] += (t ** 2).sum((0, 2, 3)).cpu().numpy()
                return out
            rf0, rn0, fm0 = ST['ref'][key_]; d = ST['doc']
            ef, en = (rf - rf0.to(rf.device).float()) ** 2, (rn - rn0.to(rn.device).float()) ** 2
            ST['far_dl'][d, li] += float(ef.sum()); ST['near_dl'][d, li] += float(en.sum()); ST['far_lh'][li] += ef.sum((0, 2, 3)).cpu().numpy()
            if 'ns' in ST:                                  # the near read is one direction per query, so a changed softmax denominator is a gain error on it
                r0 = rn0.to(rn.device).float(); f0 = fm0.to(fm.device).float(); den = (r0 ** 2).sum(-1).clamp_min(1e-9); gn = (rn * r0).sum(-1) / den; dm = fm - f0
                ST['ns'][d, li] += float(((gn - 1) ** 2 * den).sum()); ST['np'][d, li] += float((((1 - fm) / (1 - f0).clamp_min(1e-6) - 1) ** 2 * den).sum()); ST['dm2'][d, li] += float((dm ** 2).sum()); ST['dm1'][d, li] += float(dm.sum())
                if ST.get('fixg'):                          # oracle: the near read back at FP16's gain
                    rn = rn / gn.clamp_min(1e-3)[..., None]
                    o = out[0]; n_ = (rf + rn).to(o.dtype)
                    return (n_ if n_.shape == o.shape else n_.transpose(1, 2),) + tuple(out[1:])
            if ST['corr']:
                o = out[0]; n_ = (rf + rn).to(o.dtype)
                return (n_ if n_.shape == o.shape else n_.transpose(1, 2),) + tuple(out[1:])
            return out
        return is_prefill, g
    KU.attention_forward = wrapped
    import importlib
    for name in ('model.llama_kivi', 'model.qwen2_kivi', 'model.qwen3_kivi'):
        try:
            importlib.import_module(name).attention_forward = wrapped
        except Exception as e:       # the other model's module may not import under this transformers version
            print(f'[far_read] {name}: {type(e).__name__}', flush=True)


def zero(nd, nl, nh):
    ST.update(doc=-1, chunk=-1, far_dl=np.zeros((nd, nl)), near_dl=np.zeros((nd, nl)), far_lh=np.zeros((nl, nh)))


def main(a):
    import torch
    from accelerate import Accelerator
    from evaluator import LlamaEvaluator
    from model.kv_rotation import enable_kv_rotation, self_test
    from utils.func import process_dtype
    import utils.eval as _ue
    plan = json.load(open(a.plan)); P = plan['protocol']; cf = plan['configs']
    os.makedirs(plan['out'], exist_ok=True)
    out = os.path.join(plan['out'], f'shard{a.shard}.jsonl')
    done = {json.loads(l)['id'] for l in open(out)} if os.path.exists(out) else set()
    todo = [c for c in cf[a.shard::a.n_shard] if c['id'] not in done]
    print(f'[far_read] {len(todo)} configs (shard {a.shard}/{a.n_shard})', flush=True)
    if not todo:
        return
    self_test(); enable_kv_rotation(parts='kv')
    config = json.load(open(a.config))[a.model_name]; acc = Accelerator()
    ev = LlamaEvaluator(
        config, accelerator=acc, device_map={'': 0}, model_id=f'{a.model_path}/{a.model_name}',
        method={'w': ['awq_table'], 'kv': ['kivi', 'think']}, seqlen=P['seqlen'], min_seqlen=P['min_seqlen'], n_sample=P['n_sample'],
        datasets=[P['dataset']], dtype=process_dtype('bfloat16'), bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
        group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]},
        residual_length=P['residual_length'], attn_sink=P['attn_sink'], k_quant_scheme='channel', v_quant_scheme='token',
        loss_func=P['loss_func'], last_tokens=P['last_tokens'], awq_table=a.awq_table, doc_ids=P['doc_ids'])
    nd = len(P['doc_ids']); nl = len(ev.model.model.layers); nh = ev.model.config.num_attention_heads
    install(P['residual_length'], nl, nh, nd)

    def run(x):
        _ue.PER_SEQ = []
        ev.eval(acc, x, 'loss', loss_func=P['loss_func'], stride=P['stride'], prefill_prompt=P['prefill_prompt'], score=P.get('score', 'last'))
        v = list(_ue.PER_SEQ); _ue.PER_SEQ = None; return v

    ST.update(nrm_far_dl=np.zeros((nd, nl)), nrm_near_dl=np.zeros((nd, nl)), nrm_tot_dl=np.zeros((nd, nl)), nrm_tot_lh=np.zeros((nl, nh)))
    zero(nd, nl, nh); ST['mode'] = 'ref'
    with torch.no_grad():
        jr = run(plan['reference'])
    print(f"[far_read] reference: J {np.mean(jr):.6f}, chunks {len(ST['ref'])}, r_far + r_near vs model output (relative squared, first calls) max {max(ST['check']):.2e}", flush=True)
    print(f"[far_read] far share of the read power per layer: {np.round(ST['nrm_far_dl'].sum(0) / ST['nrm_tot_dl'].sum(0), 3).tolist()}", flush=True)
    assert max(ST['check']) < 1e-3, 'r_far + r_near does not reproduce the attention output'
    NR = dict(nrm_far_dl=ST['nrm_far_dl'].tolist(), nrm_near_dl=ST['nrm_near_dl'].tolist(), nrm_tot_dl=ST['nrm_tot_dl'].tolist(), nrm_tot_lh=ST['nrm_tot_lh'].tolist(), J=jr)
    json.dump(NR, open(os.path.join(plan['out'], f'reference_shard{a.shard}.json'), 'w'))
    ST['mode'] = 'cmp'
    for n, c in enumerate(todo):
        zero(nd, nl, nh)
        with torch.no_grad():
            j = run(c['arch'])
        row = dict(id=c['id'], J=j, far_dl=ST['far_dl'].tolist(), near_dl=ST['near_dl'].tolist(), far_lh=ST['far_lh'].round(4).tolist())
        open(out, 'a').write(json.dumps(row) + '\n')
        F = np.mean(ST['far_dl'].sum(0) / ST['nrm_tot_dl'].sum(0))
        print(f"[far_read] {n + 1}/{len(todo)} {c['id']} J {np.mean(j):.5f} F {F:.3e} N {np.mean(ST['near_dl'].sum(0) / ST['nrm_tot_dl'].sum(0)):.3e}", flush=True)
    print('[far_read] done', flush=True)


def ruler_prompts(ev, tok, model_id, f, n=4, L=16384, seed=0):
    """n RULER prompts per task, ids only; the layout does not matter here because FP16 answers them in this run. eval_ruler builds them; generate is stubbed."""
    import torch
    from utils.ruler import eval_ruler
    if os.path.exists(f):
        return json.load(open(f))
    m = ev.model; rows = []; task = [None]; eos = m.generation_config.eos_token_id; eos = eos[0] if isinstance(eos, (list, tuple)) else eos

    def stub(input_ids=None, **kw):
        rows.append(dict(task=task[0], ids=input_ids[0].tolist()))
        return torch.cat([input_ids, torch.full((input_ids.shape[0], 1), eos, device=input_ids.device)], 1)
    m.generate = stub
    for t in 'niah_single_1 niah_single_2 niah_single_3 niah_multikey_1 niah_multikey_2 niah_multikey_3 niah_multivalue niah_multiquery ruler_vt ruler_cwe ruler_fwe ruler_qa_squad ruler_qa_hotpot'.split():
        task[0] = t
        eval_ruler(m, tok, model_id, yaml_path='utils/ruler_utils', tasks=[t], length=[L], batch_size=1, nsample=n, seed=seed, topk_logits=0)
    del m.generate
    json.dump(rows, open(f + f'.{os.getpid()}', 'w')); os.replace(f + f'.{os.getpid()}', f)
    return rows


def ans_prompts(tok, C=4096, n=16):
    """The contexts of the answer-token set (utils/longgen.py _ans)."""
    from datasets import load_dataset
    from utils.longgen import ANS_INSTR
    rows = []
    for d in load_dataset('launch/gov_report', 'plain_text', split='test').shuffle(seed=101):
        ids = tok(d['document'], return_tensors='pt').input_ids[0]
        if len(ids) >= C:
            msg = [{'role': 'user', 'content': tok.decode(ids[:C], skip_special_tokens=True) + '\n\n' + ANS_INSTR[len(rows) % len(ANS_INSTR)]}]
            rows.append(dict(task=f'instr{len(rows) % len(ANS_INSTR)}', ids=tok(tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False).input_ids))
        if len(rows) == n:
            return rows


def mech(a):
    """WHY THE K CACHE IS DEAR ON PROSE AND CHEAP ON ANSWERS (rule: SJ/actquant/twin/far_read.py mech). Per config and per token set (prose = the search protocol; ans = answers to generic instructions on the same
    corpus; ruler = RULER answers): JSD per token, far / near read error, far attention mass. A config with corr = true runs with the Jensen correction of the softmax."""
    import torch
    from accelerate import Accelerator
    from evaluator import LlamaEvaluator
    from model.kv_rotation import enable_kv_rotation, self_test
    from utils.func import process_dtype
    from transformers import AutoTokenizer
    import utils.eval as _ue
    plan = json.load(open(a.plan)); P = plan['protocol']; cf = plan['configs']
    os.environ['KV_STRIDE_KEEP'] = '1' if plan.get('keep') else '0'   # old path explicit: the fix is the cache default since 11-07
    os.makedirs(plan['out'], exist_ok=True)
    out = os.path.join(plan['out'], f'shard{a.shard}.jsonl')
    done = {json.loads(l)['id'] for l in open(out)} if os.path.exists(out) else set()
    todo = [c for c in cf[a.shard::a.n_shard] if c['id'] not in done]
    print(f'[mech] {len(todo)} configs (shard {a.shard}/{a.n_shard})', flush=True)
    if not todo:
        return
    self_test(); enable_kv_rotation(parts='kv')
    config = json.load(open(a.config))[a.model_name]; acc = Accelerator(); mid = f'{a.model_path}/{a.model_name}'
    ev = LlamaEvaluator(
        config, accelerator=acc, device_map={'': 0}, model_id=mid,
        method={'w': ['awq_table'], 'kv': ['kivi', 'think']}, seqlen=P['seqlen'], min_seqlen=P['min_seqlen'], n_sample=P['n_sample'],
        datasets=[P['dataset']], dtype=process_dtype('bfloat16'), bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
        group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]},
        residual_length=P['residual_length'], attn_sink=P['attn_sink'], k_quant_scheme='channel', v_quant_scheme='token',
        loss_func=P['loss_func'], last_tokens=P['last_tokens'], awq_table=a.awq_table, doc_ids=P['doc_ids'])
    tok = AutoTokenizer.from_pretrained(mid)
    nl = len(ev.model.model.layers); nh = ev.model.config.num_attention_heads; nd = len(P['doc_ids'])
    install(P['residual_length'], nl, nh, nd)
    S = dict(ans=dict(items=ans_prompts(tok), G=256))
    if 'ruler' in plan.get('sets', ['ruler']):                # 16K FP16 does not fit a 24 GB GPU; the 4K sets do
        S['ruler'] = dict(items=ruler_prompts(ev, tok, mid, os.path.join(plan['out'], 'ruler_prompts.json')), G=128)
    print('[mech] items', {k: len(v['items']) for k, v in S.items()}, flush=True)

    def setup(x):
        m = ev.sample(x); m.config.kivi_config.residual_length = P['residual_length']; m.config.quant_kv_output = False; m.config.use_cache = True
        return m

    def fwd(m, x, y):
        with torch.no_grad():
            o = m(torch.tensor([x], device=m.device), use_cache=True); pkv = o.past_key_values; L = [o.logits[0, -1:].float().log_softmax(-1).cpu()]; del o
            seq = torch.tensor(y, device=m.device)
            for s0 in range(0, len(y) - 1, 128):
                o = m(seq[None, s0:s0 + 128], past_key_values=pkv, use_cache=True); pkv = o.past_key_values; L.append(o.logits[0].float().log_softmax(-1).cpu()); del o
            del pkv
        torch.cuda.empty_cache()
        return torch.cat(L, 0)[:len(y)]

    def run_prose(x):
        _ue.PER_SEQ = []
        ev.eval(acc, x, 'loss', loss_func=P['loss_func'], stride=P['stride'], prefill_prompt=P['prefill_prompt'], score=P.get('score', 'last'))
        v = list(_ue.PER_SEQ); _ue.PER_SEQ = None; return v

    def zero_(n):
        ST.update(doc=-1, chunk=-1, far_dl=np.zeros((n, nl)), near_dl=np.zeros((n, nl)), far_lh=np.zeros((nl, nh)), fm=np.zeros((n, nl)), nt=np.zeros((n, nl)))
        if plan.get('gain'):
            ST.update(ns=np.zeros((n, nl)), np=np.zeros((n, nl)), dm2=np.zeros((n, nl)), dm1=np.zeros((n, nl)))

    def rec():
        o = dict(far=ST['far_dl'].tolist(), near=ST['near_dl'].tolist(), fm=(ST['fm'] / np.maximum(ST['nt'], 1)).tolist())
        if plan.get('heads'):
            o['far_lh'] = ST['far_lh'].round(4).tolist()
        if plan.get('gain'):
            o.update(ns=ST['ns'].tolist(), np=ST['np'].tolist(), dm2=(ST['dm2'] / np.maximum(ST['nt'], 1)).tolist(), dm1=(ST['dm1'] / np.maximum(ST['nt'], 1)).tolist())
        return o

    # FP16 reference: greedy answers, then the reads on all three sets
    ST['corr'] = False; ST['set'] = 'gen'; ST['mode'] = 'gen'; m = setup(plan['reference']); e = m.generation_config.eos_token_id; e = list(e) if isinstance(e, (list, tuple)) else [e]
    for s, D in S.items():
        for it in D['items']:
            ST.update(doc=-1, chunk=-1)
            with torch.no_grad():
                g = m.generate(torch.tensor([it['ids']], device=m.device), max_new_tokens=D['G'], do_sample=False, num_beams=1, eos_token_id=e, pad_token_id=e[0])
            it['ref'] = g[0, len(it['ids']):].tolist(); del g; torch.cuda.empty_cache()
        print(f"[mech] {s}: FP16 answers, mean tokens {np.mean([len(i['ref']) for i in D['items']]):.1f}", flush=True)
    ST['mode'] = 'ref'; ST.update(nrm_far_dl=np.zeros((nd, nl)), nrm_near_dl=np.zeros((nd, nl)), nrm_tot_dl=np.zeros((nd, nl)), nrm_tot_lh=np.zeros((nl, nh))); ST['set'] = 'prose'; zero_(nd)
    with torch.no_grad():
        jr = run_prose(plan['reference'])
    NR = dict(prose=dict(J=jr, nrm_far=ST['nrm_far_dl'].tolist(), nrm_near=ST['nrm_near_dl'].tolist(), nrm_tot=ST['nrm_tot_dl'].tolist(), fm=(ST['fm'] / np.maximum(ST['nt'], 1)).tolist()))
    print(f"[mech] reference prose: J {np.mean(jr):.6f}, check max {max(ST['check']):.2e}", flush=True); assert max(ST['check']) < 1e-3
    m = setup(plan['reference'])
    for s, D in S.items():
        n = len(D['items']); ST['set'] = s; zero_(n); ST.update(nrm_far_dl=np.zeros((n, nl)), nrm_near_dl=np.zeros((n, nl)), nrm_tot_dl=np.zeros((n, nl)))
        for it in D['items']:
            t = fwd(m, it['ids'], it['ref']).topk(32, -1); it['ti'], it['tp'] = t.indices, t.values.exp()
        NR[s] = dict(nrm_far=ST['nrm_far_dl'].tolist(), nrm_near=ST['nrm_near_dl'].tolist(), nrm_tot=ST['nrm_tot_dl'].tolist(), fm=(ST['fm'] / np.maximum(ST['nt'], 1)).tolist(), task=[i['task'] for i in D['items']], n=[len(i['ref']) for i in D['items']], L=[len(i['ids']) for i in D['items']])
    json.dump(NR, open(os.path.join(plan['out'], f'reference_shard{a.shard}.json'), 'w')); print('[mech] reference done', flush=True)
    ST['mode'] = 'cmp'
    for ci, c in enumerate(todo):
        ST['corr'] = bool(c.get('corr')); ST['fixg'] = bool(c.get('fixg')); ST['set'] = 'prose'; zero_(nd)
        if plan.get('noprose'): row = dict(id=c['id'], corr=ST['corr'])   # 11-08 answer-token box test: prose J is already measured for these configs
        else:
            with torch.no_grad():
                j = run_prose(c['arch'])
            row = dict(id=c['id'], corr=ST['corr'], prose=dict(J=j, **rec()))
        m = setup(c['arch'])
        for s, D in S.items():
            ST['set'] = s; zero_(len(D['items'])); J = []
            for it in D['items']:
                l = fwd(m, it['ids'], it['ref']); q = l.gather(1, it['ti']).exp(); p = it['tp']
                p_ = torch.cat([p, (1 - p.sum(1, keepdim=True)).clamp_min(1e-6)], 1); q_ = torch.cat([q, (1 - q.sum(1, keepdim=True)).clamp_min(1e-6)], 1); m_ = (p_ + q_) / 2
                J.append([round(float(v), 5) for v in .5 * (p_ * (p_ / m_).log()).sum(1) + .5 * (q_ * (q_ / m_).log()).sum(1)])
            row[s] = dict(jsd_t=J, **rec())
        if plan.get('keep') and not plan.get('nodec'):      # the same answers one token at a time: the path decode really takes
            ST['mode'] = 'gen'; m = setup(c['arch']); J = []
            for it in S['ans']['items']:
                ST.update(doc=-1, chunk=-1); y = it['ref']
                with torch.no_grad():
                    o = m(torch.tensor([it['ids']], device=m.device), use_cache=True); pkv = o.past_key_values; L = [o.logits[0, -1:].float().log_softmax(-1).cpu()]; del o
                    for t_ in y[:-1]:
                        o = m(torch.tensor([[t_]], device=m.device), past_key_values=pkv, use_cache=True); pkv = o.past_key_values; L.append(o.logits[0].float().log_softmax(-1).cpu()); del o
                    del pkv
                torch.cuda.empty_cache()
                l = torch.cat(L, 0); q = l.gather(1, it['ti']).exp(); p = it['tp']
                p_ = torch.cat([p, (1 - p.sum(1, keepdim=True)).clamp_min(1e-6)], 1); q_ = torch.cat([q, (1 - q.sum(1, keepdim=True)).clamp_min(1e-6)], 1); m_ = (p_ + q_) / 2
                J.append([round(float(v), 5) for v in .5 * (p_ * (p_ / m_).log()).sum(1) + .5 * (q_ * (q_ / m_).log()).sum(1)])
            row['ans_dec'] = dict(jsd_t=J); ST['mode'] = 'cmp'
        open(out, 'a').write(json.dumps(row) + '\n')
        print(f"[mech] {ci + 1}/{len(todo)} {c['id']} prose J {np.mean(row['prose']['J']) if 'prose' in row else float('nan'):.5f} ans {np.mean([np.mean(v) for v in row['ans']['jsd_t']]):.5f}", flush=True)
    print('[mech] done', flush=True)


def jfix(a):
    """The search loss per document on a list of configs, nothing else (rule: SJ/actquant/twin/far_read.py keep; plan keep = true is the decode-order fix)."""
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')  # 11-07: Llama on A5000 ran out of memory after 9 configs with 3 GiB reserved but unallocated
    import torch
    from accelerate import Accelerator
    from evaluator import LlamaEvaluator
    from model.kv_rotation import enable_kv_rotation, self_test
    from utils.func import process_dtype
    import utils.eval as _ue
    plan = json.load(open(a.plan)); P = plan['protocol']
    os.environ['KV_STRIDE_KEEP'] = '1' if plan.get('keep') else '0'   # old path explicit: the fix is the cache default since 11-07
    os.makedirs(plan['out'], exist_ok=True)
    out = os.path.join(plan['out'], f'shard{a.shard}.jsonl')
    done = {json.loads(l)['id'] for l in open(out)} if os.path.exists(out) else set()
    todo = [c for c in plan['configs'][a.shard::a.n_shard] if c['id'] not in done]
    print(f'[jfix] {len(todo)} configs (shard {a.shard}/{a.n_shard})', flush=True)
    if not todo:
        return
    self_test(); enable_kv_rotation(parts='kv')
    config = json.load(open(a.config))[a.model_name]; acc = Accelerator(); mid = f'{a.model_path}/{a.model_name}'
    ev = LlamaEvaluator(
        config, accelerator=acc, device_map={'': 0}, model_id=mid,
        method={'w': ['awq_table'], 'kv': plan.get('kv_method', ['kivi', 'think'])}, seqlen=P['seqlen'], min_seqlen=P['min_seqlen'], n_sample=P['n_sample'],
        datasets=[P['dataset']], dtype=process_dtype('bfloat16'), bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
        group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]},
        residual_length=P['residual_length'], attn_sink=P['attn_sink'], k_quant_scheme='channel', v_quant_scheme='token',
        loss_func=P['loss_func'], last_tokens=P['last_tokens'], awq_table=a.awq_table, doc_ids=P['doc_ids'])
    PRI = plan.get('prior')   # 11-13 metric D (context-information loss; rule twin/priorD_read.py): FP16 read from the FP-kept tokens only
    if PRI:
        DOCS = [x.clone() for x, _, _ in ev.train_loaders[P['dataset']]]; mref = ev.sample(plan['reference']); LT = P['last_tokens']
        mref.config.kivi_config.residual_length = P['residual_length']; mref.config.quant_kv_output = False; mref.config.use_cache = True
        _ue.PRIOR = []
        with torch.inference_mode():
            for x in DOCS:   # sink tokens + the local tokens before the scored window + the window; logits of the scored positions
                T = x.shape[1]; xi = torch.cat([x[:, :PRI['sink']], x[:, T - LT - PRI['local'] - 1: T - 1]], 1).to(mref.device)
                _ue.PRIOR.append(mref(input_ids=xi, use_cache=True).logits[0, -LT:].float().log_softmax(-1).to(torch.bfloat16).cpu())
        del mref; torch.cuda.empty_cache(); print(f"[jfix] prior: {len(_ue.PRIOR)} documents, sink {PRI['sink']} + local {PRI['local']}", flush=True)
    for ci, c in enumerate(todo):
        _ue.PER_SEQ = []
        _ue.PER_TOK = [] if plan.get('margin') or plan.get('tok') or plan.get('nll') or PRI else None
        ev.eval(acc, c['arch'], 'loss', loss_func=P['loss_func'], stride=P['stride'], prefill_prompt=P['prefill_prompt'], score=P.get('score', 'last'))
        v = list(_ue.PER_SEQ); _ue.PER_SEQ = None
        rec = dict(id=c['id'], J=v)
        if plan.get('margin'):   # per document, per bin of FP16's log margin: tokens, sum of the squared and of the signed change of that margin (rule: twin/far_read.py mkmarg)
            ed = np.array([0, 1, 2.5, 5, 10, np.inf]); rec['M'] = []
            for t in _ue.PER_TOK:
                mt = np.array(t['mt']); d = np.array(t['ms']) - mt; bi = np.clip(np.digitize(mt, ed) - 1, 0, 4)
                js_ = np.array(t['jsd']); er_ = np.clip(-d, 0, None); fl_ = np.array(t['flip']); rec['M'].append([[int((bi == k).sum()), float((d[bi == k] ** 2).sum()), float(d[bi == k].sum()), float(js_[bi == k].sum()), float(er_[bi == k].sum()), int(fl_[bi == k].sum())] for k in range(5)])   # 11-15: + per-bin JSD sum, + one-sided erosion sum   # 11-15: + per-bin JSD sum
            _ue.PER_TOK = None
        if plan.get('nll'):      # per document: label NLL of config / FP16, all scored tokens and those where FP16 gives the label < 1/2, and their count (rule: twin/above_fp16.py NLL)
            rec['N'] = []
            for t in _ue.PER_TOK:
                ns, nt = np.array(t['nll_s']), np.array(t['nll_t']); w = nt > np.log(2)   # FP16 gives the label < 1/2
                rec['N'].append([float(ns.sum()), float(nt.sum()), float(ns[w].sum()), float(nt[w].sum()), int(w.sum()), len(ns)])
        if plan.get('tok'):      # per document, per copy class of the label (0 never seen, 1-128, 129-2048, > 2048 tokens back): tokens, sum of per-token JSD (rule: twin/kswap_read.py tok)
            ed = np.array([1, 129, 2049]); rec['T'] = []
            for t in _ue.PER_TOK:
                d = np.array(t['dist']); js = np.array(t['jsd']); cl = np.digitize(d, ed)
                rec['T'].append([[int((cl == k).sum()), float(js[cl == k].sum())] for k in range(4)])
            _ue.PER_TOK = None
        if PRI:          # per document: sum du, sum uu, sum dd, sum du / sqrt(uu), tokens (Fisher products, see utils/eval.py PRIOR)
            rec['D'] = []
            for t in _ue.PER_TOK:
                du, uu, dd = np.array(t['du']), np.array(t['uu']), np.array(t['dd'])
                rec['D'].append([float(du.sum()), float(uu.sum()), float(dd.sum()), float((du / np.sqrt(np.maximum(uu, 1e-12))).sum()), len(du)])
            _ue.PER_TOK = None
        open(out, 'a').write(json.dumps(rec) + '\n')
        torch.cuda.empty_cache()
        print(f"[jfix] {ci + 1}/{len(todo)} {c['id']} J {np.mean(v):.5f}" + (f" D_rel {sum(d[0] for d in rec['D']) / sum(d[1] for d in rec['D']):+.4f}" if PRI else ''), flush=True)
    print('[jfix] done', flush=True)



def wr(a):
    """WHERE THE DAMAGE IS WRITTEN (rule: SJ/actquant/twin/far_read.py WRITE / READ SPLIT). Per config and search document, the
    search loss three ways on the search protocol (prefill the document, score the last 512 tokens in chunks of 128, fixed K
    path): J = the config throughout; Jw = the config writes the prefix (its weights and its KV cache), FP16 reads it (FP16
    weights score the tail, the tail's own cache entries FP16); Jr = FP16 writes the prefix, the config reads (its weights on
    the tail, its KV config for the tail's entries). The prefill's last position comes from the writer in Jw and Jr."""
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    import torch
    from accelerate import Accelerator
    from evaluator import LlamaEvaluator
    from model.kv_rotation import enable_kv_rotation, self_test
    from utils.func import process_dtype
    import utils.eval as _ue
    plan = json.load(open(a.plan)); P = plan['protocol']
    os.environ['KV_STRIDE_KEEP'] = '1'
    os.makedirs(plan['out'], exist_ok=True)
    out = os.path.join(plan['out'], f'shard{a.shard}.jsonl')
    done = {json.loads(l)['id'] for l in open(out)} if os.path.exists(out) else set()
    todo = [c for c in plan['configs'][a.shard::a.n_shard] if c['id'] not in done]
    print(f'[wr] {len(todo)} configs (shard {a.shard}/{a.n_shard})', flush=True)
    if not todo:
        return
    self_test(); enable_kv_rotation(parts='kv')
    config = json.load(open(a.config))[a.model_name]; acc = Accelerator(); mid = f'{a.model_path}/{a.model_name}'
    ev = LlamaEvaluator(
        config, accelerator=acc, device_map={'': 0}, model_id=mid,
        method={'w': ['awq_table'], 'kv': ['kivi', 'think']}, seqlen=P['seqlen'], min_seqlen=P['min_seqlen'], n_sample=P['n_sample'],
        datasets=[P['dataset']], dtype=process_dtype('bfloat16'), bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
        group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]},
        residual_length=P['residual_length'], attn_sink=P['attn_sink'], k_quant_scheme='channel', v_quant_scheme='token',
        loss_func=P['loss_func'], last_tokens=P['last_tokens'], awq_table=a.awq_table, doc_ids=P['doc_ids'])
    _ue.KEEP_LAST_PREFILL = True      # the scored window reads only the prompt's last position; storing full prompt logits per document is 0.9 GB

    def run(arch, reuse=False, replay=None, capture=None):
        _ue.PER_SEQ = []; _ue.PREFILL_REPLAY = replay; _ue.PREFILL_CAPTURE = capture
        with torch.no_grad():
            ev.eval(acc, arch, 'loss', model=(ev.model if reuse else None), loss_func=P['loss_func'], stride=P['stride'], prefill_prompt=P['prefill_prompt'], score=P.get('score', 'last'))
        v = [round(float(x), 7) for x in _ue.PER_SEQ]; _ue.PER_SEQ = None; _ue.PREFILL_REPLAY = None; _ue.PREFILL_CAPTURE = None
        torch.cuda.empty_cache(); return v

    FP = {}; jref = run(plan['reference'], capture=FP)
    jself = run(plan['reference'], reuse=True, replay=FP)          # FP16 reading its own stored prefix: must equal jref
    print(f'[wr] reference J {np.mean(jref):.3e}, replayed {np.mean(jself):.3e}', flush=True)
    assert max(abs(x - y) for x, y in zip(jref, jself)) <= 1e-5, 'replay of a stored prefill does not reproduce the reference'
    json.dump(dict(J=jref, Jself=jself), open(os.path.join(plan['out'], f'reference_shard{a.shard}.json'), 'w'))
    for ci, c in enumerate(todo):
        X = {}; J = run(c['arch'], capture=X)
        Jx = run(c['arch'], reuse=True, replay=X)                  # replay check on the config itself: must equal J
        Jr = run(c['arch'], reuse=True, replay=FP)
        Jw = run(plan['reference'], replay=X); del X
        assert max(abs(x - y) / max(abs(x), 1e-6) for x, y in zip(J, Jx)) <= 1e-3, f"{c['id']}: replay does not reproduce J"
        open(out, 'a').write(json.dumps(dict(id=c['id'], J=J, Jw=Jw, Jr=Jr)) + '\n')
        print(f"[wr] {ci + 1}/{len(todo)} {c['id']} J {np.mean(J):.5f} write {np.mean(Jw):.5f} read {np.mean(Jr):.5f}", flush=True)
    print('[wr] done', flush=True)

def wrl(a):
    """WRITE SPLIT BY LAYER (rule: SJ/actquant/twin/far_read.py WRITE / READ SPLIT, amendment 11-08 14:56). Per config and search
    document: FP16 reads the tail from a prefix cache that is FP16's own except at ONE layer l, where it holds what the config
    wrote there (its weights upstream and its KV setting at l); one tail pass per layer. Also J (config throughout) and Jw (all
    layers the config's). The prefill's last position comes from FP16 in the per-layer passes."""
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    import copy, torch
    from accelerate import Accelerator
    from evaluator import LlamaEvaluator
    from model.kv_rotation import enable_kv_rotation, self_test
    from utils.func import process_dtype
    import utils.eval as _ue
    plan = json.load(open(a.plan)); P = plan['protocol']
    os.environ['KV_STRIDE_KEEP'] = '1'
    os.makedirs(plan['out'], exist_ok=True)
    out = os.path.join(plan['out'], f'shard{a.shard}.jsonl')
    done = {json.loads(l)['id'] for l in open(out)} if os.path.exists(out) else set()
    todo = [c for c in plan['configs'][a.shard::a.n_shard] if c['id'] not in done]
    print(f'[wrl] {len(todo)} configs (shard {a.shard}/{a.n_shard})', flush=True)
    if not todo:
        return
    self_test(); enable_kv_rotation(parts='kv')
    config = json.load(open(a.config))[a.model_name]; acc = Accelerator(); mid = f'{a.model_path}/{a.model_name}'; nl = config['n_block']
    ev = LlamaEvaluator(
        config, accelerator=acc, device_map={'': 0}, model_id=mid,
        method={'w': ['awq_table'], 'kv': ['kivi', 'think']}, seqlen=P['seqlen'], min_seqlen=P['min_seqlen'], n_sample=P['n_sample'],
        datasets=[P['dataset']], dtype=process_dtype('bfloat16'), bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
        group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]},
        residual_length=P['residual_length'], attn_sink=P['attn_sink'], k_quant_scheme='channel', v_quant_scheme='token',
        loss_func=P['loss_func'], last_tokens=P['last_tokens'], awq_table=a.awq_table, doc_ids=P['doc_ids'])
    _ue.KEEP_LAST_PREFILL = True

    def run(arch, reuse=False, replay=None, capture=None):
        _ue.PER_SEQ = []; _ue.PREFILL_REPLAY = replay; _ue.PREFILL_CAPTURE = capture
        with torch.no_grad():
            ev.eval(acc, arch, 'loss', model=(ev.model if reuse else None), loss_func=P['loss_func'], stride=P['stride'], prefill_prompt=P['prefill_prompt'], score=P.get('score', 'last'))
        v = [round(float(x), 7) for x in _ue.PER_SEQ]; _ue.PER_SEQ = None; _ue.PREFILL_REPLAY = None; _ue.PREFILL_CAPTURE = None
        torch.cuda.empty_cache(); return v

    def mix(F, X, l):   # FP16's records, layer l's cache entries taken from X
        o = {}
        for b, (lg, c) in F.items():
            h = copy.copy(c); cx = X[b][1]
            for k, v in vars(c).items():
                if isinstance(v, list) and len(v) == nl:
                    w = list(v); w[l] = getattr(cx, k)[l]; setattr(h, k, w)
            o[b] = (lg, h)
        return o

    FP = {}; jref = run(plan['reference'], capture=FP)
    jself = run(plan['reference'], reuse=True, replay=FP)
    assert max(abs(x - y) for x, y in zip(jref, jself)) <= 1e-5, 'replay of a stored prefill does not reproduce the reference'
    json.dump(dict(J=jref, Jself=jself), open(os.path.join(plan['out'], f'reference_shard{a.shard}.json'), 'w'))
    for ci, c in enumerate(todo):
        X = {}; J = run(c['arch'], capture=X)
        Jw = run(plan['reference'], replay=X)
        Jl = [run(plan['reference'], reuse=True, replay=mix(FP, X, l)) for l in range(nl)]; del X
        open(out, 'a').write(json.dumps(dict(id=c['id'], J=J, Jw=Jw, Jl=Jl)) + '\n')
        print(f"[wrl] {ci + 1}/{len(todo)} {c['id']} J {np.mean(J):.5f} write {np.mean(Jw):.5f} per layer {' '.join(f'{np.mean(x):.4f}' for x in Jl)}", flush=True)
    print('[wrl] done', flush=True)

def onp(a):
    """ON-POLICY JSD (rule: PROJECT.md 11-08 20:40, METRIC: ON-POLICY JSD). Per config and search document: the config greedily
    writes G tokens after the document's window through the deployed generate path (its weights, its KV cache: prefill, then
    decode); FP16 (the plan's reference config) reads the same window + those tokens in one pass; R = mean over the G written tokens
    of JSD(FP16, config) per token. Also J (the search loss, same build), the per-token JSD, the written tokens and whether FP16's
    top token is the one the config wrote. The reference run as a config first gives the floor (decode vs one pass, same weights)."""
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    import torch
    from accelerate import Accelerator
    from evaluator import LlamaEvaluator
    from model.kv_rotation import enable_kv_rotation, self_test
    from utils.func import process_dtype
    import utils.eval as _ue
    plan = json.load(open(a.plan)); P = plan['protocol']; G = plan.get('gen', 128)
    os.environ['KV_STRIDE_KEEP'] = '1'
    os.makedirs(plan['out'], exist_ok=True)
    out = os.path.join(plan['out'], f'shard{a.shard}.jsonl')
    done = {json.loads(l)['id'] for l in open(out)} if os.path.exists(out) else set()
    todo = [c for c in plan['configs'][a.shard::a.n_shard] if c['id'] not in done]
    print(f'[onp] {len(todo)} configs (shard {a.shard}/{a.n_shard}), {G} written tokens per document', flush=True)
    if not todo:
        return
    self_test(); enable_kv_rotation(parts='kv')
    config = json.load(open(a.config))[a.model_name]; acc = Accelerator(); mid = f'{a.model_path}/{a.model_name}'
    ev = LlamaEvaluator(
        config, accelerator=acc, device_map={'': 0}, model_id=mid,
        method={'w': ['awq_table'], 'kv': ['kivi', 'think']}, seqlen=P['seqlen'], min_seqlen=P['min_seqlen'], n_sample=P['n_sample'],
        datasets=[P['dataset']], dtype=process_dtype('bfloat16'), bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
        group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]},
        residual_length=P['residual_length'], attn_sink=P['attn_sink'], k_quant_scheme='channel', v_quant_scheme='token',
        loss_func=P['loss_func'], last_tokens=P['last_tokens'], awq_table=a.awq_table, doc_ids=P['doc_ids'])
    _ue.KEEP_LAST_PREFILL = True
    docs = [x.clone() for x, _, _ in ev.train_loaders[P['dataset']]]
    assert len(docs) == len(P['doc_ids']) and all(x.shape[0] == 1 for x in docs), [x.shape for x in docs]
    pad = ev.tokenizer.pad_token_id if ev.tokenizer.pad_token_id is not None else ev.tokenizer.eos_token_id

    def cache_mode(model):   # the benchmark path (configure_model_cache use_cache=True)
        model.config.kivi_config.residual_length = P['residual_length']; model.config.quant_kv_output = False; model.config.use_cache = True

    def J_of(arch):
        _ue.PER_SEQ = []
        with torch.no_grad():
            ev.eval(acc, arch, 'loss', loss_func=P['loss_func'], stride=P['stride'], prefill_prompt=P['prefill_prompt'], score=P.get('score', 'last'))
        v = [round(float(x), 7) for x in _ue.PER_SEQ]; _ue.PER_SEQ = None; return v

    def write(model):        # greedy G tokens per document, raw step logits kept on the CPU
        cache_mode(model); W = []
        with torch.inference_mode():
            for x in docs:
                o = model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=G, min_new_tokens=G, do_sample=False,
                                   temperature=None, top_p=None, top_k=None, use_cache=True, return_dict_in_generate=True, output_logits=True, pad_token_id=pad)
                ids = o.sequences[0, x.shape[1]:]; assert ids.numel() == G, ids.numel()
                W.append((ids.cpu(), torch.stack(o.logits, 1)[0].cpu())); del o
        torch.cuda.empty_cache(); return W

    def read(model, W):      # FP16 reads window + written tokens in one pass; JSD per written token
        cache_mode(model); R, T, A = [], [], []
        with torch.inference_mode():
            for x, (ids, lg) in zip(docs, W):
                full = torch.cat([x, ids[None].to(x.device)], 1); n = x.shape[1]
                lp = model(input_ids=full, use_cache=True).logits[0, n - 1:n - 1 + G].float().log_softmax(-1)
                lq = lg.to(lp.device).float().log_softmax(-1)
                lm = torch.logsumexp(torch.stack([lp, lq]), 0) - np.log(2.0)
                j = 0.5 * ((lp.exp() * (lp - lm)).sum(-1) + (lq.exp() * (lq - lm)).sum(-1))
                R.append(float(j.mean())); T.append([round(float(v), 6) for v in j.cpu()]); A.append(float((lp.argmax(-1).cpu() == ids).float().mean()))
                del lp, lq, lm
        torch.cuda.empty_cache(); return R, T, A

    ref = plan['reference']; fl = os.path.join(plan['out'], f'reference_shard{a.shard}.json')
    if not os.path.exists(fl):
        jr = J_of(ref); W = write(ev.model); R, T, A = read(ev.model, W)
        print(f'[onp] floor: reference as config R {np.mean(R):.2e} (max {np.max(R):.2e}), FP16 agrees with its own greedy token {np.mean(A):.4f}, J {np.mean(jr):.2e}', flush=True)
        assert np.mean(A) >= 0.97 and np.mean(R) <= 2e-3, 'decode and one-pass reads of the same weights disagree beyond rounding'
        json.dump(dict(J=jr, R=R, A=A, ids=[w[0].tolist() for w in W]), open(fl, 'w'))
    for ci, c in enumerate(todo):
        J = J_of(c['arch']); W = write(ev.model)
        R, T, A = read(ev.sample(ref), W)
        open(out, 'a').write(json.dumps(dict(id=c['id'], J=J, R=R, A=A, Rtok=np.mean(T, 0).round(7).tolist(), ids=[w[0].tolist() for w in W])) + '\n')
        print(f"[onp] {ci + 1}/{len(todo)} {c['id']} J {np.mean(J):.5f} R {np.mean(R):.5f} agree {np.mean(A):.3f}", flush=True)
    print('[onp] done', flush=True)

def lens(a):
    """DEPTH-RESOLVED FIDELITY (rule: PROJECT.md 11-08 23:5x, METRIC: LENS JSD). Per config and search document, on the 512
    answer-span positions of the search protocol (prefill, then 128-token chunks through the deployed cache path): the output of
    every decoder layer is read out through the final norm and the unembedding (as the model does after its last layer) (logit lens, nostalgebraist 2020) for the config
    and for FP16 (the plan's reference, same path); JSD per token at each layer, mean over positions -> Lz[document][layer].
    The last layer's read-out is the model's own output (a check against J). The reference run twice gives the floor."""
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    import torch
    from accelerate import Accelerator
    from evaluator import LlamaEvaluator
    from model.kv_rotation import enable_kv_rotation, self_test
    from utils.func import process_dtype
    import utils.eval as _ue
    plan = json.load(open(a.plan)); P = plan['protocol']
    os.environ['KV_STRIDE_KEEP'] = '1'
    os.makedirs(plan['out'], exist_ok=True)
    out = os.path.join(plan['out'], f'shard{a.shard}.jsonl')
    done = {json.loads(l)['id'] for l in open(out)} if os.path.exists(out) else set()
    todo = [c for c in plan['configs'][a.shard::a.n_shard] if c['id'] not in done]
    print(f'[lens] {len(todo)} configs (shard {a.shard}/{a.n_shard})', flush=True)
    if not todo:
        return
    self_test(); enable_kv_rotation(parts='kv')
    config = json.load(open(a.config))[a.model_name]; acc = Accelerator(); mid = f'{a.model_path}/{a.model_name}'
    ev = LlamaEvaluator(
        config, accelerator=acc, device_map={'': 0}, model_id=mid,
        method={'w': ['awq_table'], 'kv': ['kivi', 'think']}, seqlen=P['seqlen'], min_seqlen=P['min_seqlen'], n_sample=P['n_sample'],
        datasets=[P['dataset']], dtype=process_dtype('bfloat16'), bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
        group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]},
        residual_length=P['residual_length'], attn_sink=P['attn_sink'], k_quant_scheme='channel', v_quant_scheme='token',
        loss_func=P['loss_func'], last_tokens=P['last_tokens'], awq_table=a.awq_table, doc_ids=P['doc_ids'])
    nd, nl, S, W = len(P['doc_ids']), config['n_block'], P['stride'], P['last_tokens']; nch = W // S
    CAP = []

    def hook(mod, inp, outp):   # decoder layers only, answer-span chunks only (the prefill call is longer than one stride)
        if type(mod).__name__.endswith('DecoderLayer'):
            h = outp[0] if isinstance(outp, tuple) else outp
            if h.shape[1] == S:
                CAP.append((mod.self_attn.layer_idx, h[0].detach().to('cpu', torch.bfloat16)))

    def states(arch):           # J (the search loss) and the per-layer answer-span states, [doc][layer] -> (W, hidden)
        CAP.clear(); _ue.PER_SEQ = []; hd = torch.nn.modules.module.register_module_forward_hook(hook)
        try:
            with torch.no_grad():
                ev.eval(acc, arch, 'loss', loss_func=P['loss_func'], stride=P['stride'], prefill_prompt=P['prefill_prompt'], score=P.get('score', 'last'))
        finally:
            hd.remove()
        J = [round(float(x), 7) for x in _ue.PER_SEQ]; _ue.PER_SEQ = None
        assert len(CAP) == nd * nch * nl, (len(CAP), nd, nch, nl)
        H = [[None] * nl for _ in range(nd)]
        for d in range(nd):
            blk = CAP[d * nch * nl:(d + 1) * nch * nl]
            for l in range(nl):
                H[d][l] = torch.cat([h for (li, h) in blk if li == l], 0); assert H[d][l].shape[0] == W
        CAP.clear(); return J, H

    def lensjsd(Hs, Ht):        # per doc, per layer: mean over positions of JSD(lens FP16, lens config); last-layer read-out = model output
        m = ev.model; norm, head = m.model.norm, m.lm_head; Z = []
        with torch.inference_mode():
            for d in range(nd):
                z = []
                for l in range(nl):
                    hs, ht = norm(Hs[d][l].to(head.weight.device)), norm(Ht[d][l].to(head.weight.device))
                    lq = head(hs).float().log_softmax(-1); lp = head(ht).float().log_softmax(-1)
                    lm = torch.logsumexp(torch.stack([lp, lq]), 0) - np.log(2.0)
                    z.append(round(float((0.5 * ((lp.exp() * (lp - lm)).sum(-1) + (lq.exp() * (lq - lm)).sum(-1))).mean()), 8)); del lq, lp, lm
                Z.append(z)
        torch.cuda.empty_cache(); return Z

    ref = plan['reference']; fl = os.path.join(plan['out'], f'reference_shard{a.shard}.json')
    Jr, Hr = states(ref)
    if not os.path.exists(fl):
        Jr2, Hr2 = states(ref); Z0 = lensjsd(Hr2, Hr)
        print(f'[lens] floor: reference twice, lens JSD max over layers / docs {np.max(Z0):.2e}, J {np.mean(Jr):.2e}', flush=True)
        assert np.max(Z0) <= 1e-4, 'the same weights through the same path disagree'
        json.dump(dict(J=Jr, Lz=Z0), open(fl, 'w')); del Hr2
    for ci, c in enumerate(todo):
        J, H = states(c['arch']); Z = lensjsd(H, Hr); del H
        open(out, 'a').write(json.dumps(dict(id=c['id'], J=J, Lz=Z)) + '\n')
        zl = np.mean(Z, 0); print(f"[lens] {ci + 1}/{len(todo)} {c['id']} J {np.mean(J):.5f} lens last {zl[-1]:.5f} mid {zl[nl // 2]:.5f} G {np.mean(np.log(zl)):+.3f}", flush=True)
    print('[lens] done', flush=True)


def route(a):
    """ROUTING FIDELITY (rule: PROJECT.md 11-09, METRIC: ATTENTION ROUTING JSD). Per config and search document, on the 512
    answer-span queries of the search protocol (prefill, then 128-token chunks through the deployed cache path): every head's
    attention distribution over all cached keys, exactly as the model forms it (its own queries, its cache's keys, its mask),
    against FP16's distribution for the same query position (FP16 queries and keys kept from the reference run, the
    distribution recomputed on the GPU, no pooling); JSD per (head, query), mean -> Az[document][layer], and Ah[layer][head]
    (mean over documents). Self-check on every run: the recomputed distribution times the values reproduces the attention
    output. The reference run twice gives the floor."""
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    import torch
    from accelerate import Accelerator
    from evaluator import LlamaEvaluator
    from model.kv_rotation import enable_kv_rotation, self_test
    from utils.func import process_dtype
    import utils.eval as _ue
    import model.llama_kivi as _lk, model.qwen2_kivi as _qk
    try:   # 11-10: Qwen3 (transformers >= 4.51) has its own kivi module; without it the route hooks never fire (ST['n'] 0)
        import model.qwen3_kivi as _q3
    except ImportError:
        _q3 = None
    plan = json.load(open(a.plan)); P = plan['protocol']
    os.environ['KV_STRIDE_KEEP'] = '1'
    os.makedirs(plan['out'], exist_ok=True)
    out = os.path.join(plan['out'], f'shard{a.shard}.jsonl')
    done = {json.loads(l)['id'] for l in open(out)} if os.path.exists(out) else set()
    todo = [c for c in plan['configs'][a.shard::a.n_shard] if c['id'] not in done]
    print(f'[route] {len(todo)} configs (shard {a.shard}/{a.n_shard})', flush=True)
    if not todo:
        return
    self_test(); enable_kv_rotation(parts='kv')
    config = json.load(open(a.config))[a.model_name]; acc = Accelerator(); mid = f'{a.model_path}/{a.model_name}'
    ev = LlamaEvaluator(
        config, accelerator=acc, device_map={'': 0}, model_id=mid,
        method={'w': ['awq_table'], 'kv': ['kivi', 'think']}, seqlen=P['seqlen'], min_seqlen=P['min_seqlen'], n_sample=P['n_sample'],
        datasets=[P['dataset']], dtype=process_dtype('bfloat16'), bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
        group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]},
        residual_length=P['residual_length'], attn_sink=P['attn_sink'], k_quant_scheme='channel', v_quant_scheme='token',
        loss_func=P['loss_func'], last_tokens=P['last_tokens'], awq_table=a.awq_table, doc_ids=P['doc_ids'])
    nd, nl, S, W = len(P['doc_ids']), config['n_block'], P['stride'], P['last_tokens']; nch = W // S
    ST = dict(mode=None, n=0, chk=0.0)
    LOGIT = plan.get('logit') or False   # 11-13 metric P (attention-logit precision): q.k noise on the quantized (far) keys vs FP16's logit spread and top-key margin
    LGH = {}                             # 11-22: l -> (Hq, 96) histogram of FP16 far-key margins m0 (bins of 0.125 logits, last bin = overflow); plan m0hist
    LGA = {}                             # (d, l) -> (6, Hq) sums: noise var, FP16 logit var, far-argmax flips, margin erosion, FP16 margin, queries
    CSEL = plan.get('copysel') or False   # 11-11 15:4x metric R (copy selectivity): see the PROJECT.md entry and twin/copysel_an.py
    if CSEL:   # induction copy events in the answer span: query t whose next token x[t+1] follows an earlier occurrence of the trigram x[t-2..t]
        DOCS = [inp[0].cpu().numpy() for inp, _, _ in ev.train_loaders[P['dataset']]]; assert len(DOCS) == nd
        EVS = {}                         # (d, c) -> (query rows in the chunk, padded source index matrix, source mask)
        for d, x in enumerate(DOCS):
            Ld = len(x); p0 = Ld - W; seen = {}
            for j in range(3, Ld):
                seen.setdefault((int(x[j - 3]), int(x[j - 2]), int(x[j - 1])), []).append(j)   # trigram ending at j-1 -> copied position j
            for c in range(nch):
                rows, srcs = [], []
                for s_ in range(S):
                    t = p0 + c * S + s_
                    if t < 3 or t + 1 >= Ld: continue
                    js = [j for j in seen.get((int(x[t - 2]), int(x[t - 1]), int(x[t])), []) if j <= t and int(x[j]) == int(x[t + 1])]
                    if js: rows.append(s_); srcs.append(js)
                if rows:
                    mx = max(map(len, srcs)); I = torch.zeros(len(rows), mx, dtype=torch.long); Mk = torch.zeros(len(rows), mx, dtype=torch.bool)
                    for r_, js in enumerate(srcs): I[r_, :len(js)] = torch.tensor(js); Mk[r_, :len(js)] = True
                    EVS[d, c] = (torch.tensor(rows), I, Mk)
        print(f"[route] copy events in the answer spans: {sum(len(v[0]) for v in EVS.values())} of {nd * W} queries", flush=True)
        CSA = {}                         # (d, l) -> per head sums: FP16 source mass, flip count, log-odds drop, events
    REF = {}                     # (d, c, l) -> q (cpu); (d, l) -> keys of the last chunk (cpu); (d, c) -> allowed-key mask (cpu)
    ACC = {}; VAC = {}; FQ = {}; RUN = {}; RQ = {}; EK = {}; CAC = {}
    CONT = plan.get('content') or False   # 11-09 19:2x metric B: the content part of each head's read, routing held at FP16 (tests/vattr.py pathb);
    # 'tilt' (21:3x, metric T): that content error priced as the exact smallest routing change that moves the read as far (tests/vattr.py patht)
    if CONT == 'tilt': from utils.route_metric import tilt_jsd
    FMT = torch.load(plan['fmat_path'])['F'].to('cuda:0') if plan.get('fmat_path') else None   # (layers, heads, d, d)

    def probs(q, k, allow, sc):  # (1, Hq, S, d), (1, Hk, T, d), (S, T) bool -> (Hq, S, T) fp32, the model's softmax
        k = k.repeat_interleave(q.shape[1] // k.shape[1], 1)
        s = (q[0].float() @ k[0].float().transpose(-1, -2)) * sc
        return s.masked_fill(~allow[None], float('-inf')).softmax(-1)

    def jsd(p, t):               # log-space mixture: 0.5 * (p + t) underflows to 0 for denormal t (Qwen2.5 floor gave inf)
        lp, lt = p.log(), t.log(); lm = torch.logaddexp(lp, lt) - np.log(2.0)
        return 0.5 * (torch.where(p > 0, p * (lp - lm), 0.0).sum(-1) + torch.where(t > 0, t * (lt - lm), 0.0).sum(-1))

    def record(mod, q, k, v, mask, outp, sc):
        i = ST['n']; ST['n'] += 1; d, c, l = i // (nch * nl), (i // nl) % nch, mod.layer_idx
        assert l == i % nl, (l, i)
        T = k.shape[2]; assert mask is not None and mask.dim() == 4, 'stride call without a 4-D mask'
        allow = mask[0, 0, :, :T] > torch.finfo(mask.dtype).min / 2
        p = probs(q, k, allow, sc)
        if ST['chk'] == 0.0 or i % 997 == 0:   # the recomputed distribution reproduces the attention output
            vv = v.repeat_interleave(q.shape[1] // v.shape[1], 1)[0].float()
            o = (p @ vv).transpose(0, 1); r = outp[0].float()
            ST['chk'] = max(ST['chk'], float((o - r).norm() / r.norm()))
        if ST['mode'] == 'ref':
            REF[d, c, l] = q.detach().to('cpu'); REF['k', d, c, l] = k.detach().to('cpu'); REF['o', d, c, l] = outp[0].detach().to('cpu')   # keys per chunk: a later chunk's cache is not an exact prefix copy (Qwen2.5 floor 1.5e-4 when sliced)
            if l == 0: REF['m', d, c] = allow.cpu()
            if c == nch - 1 and FMT is not None: REF['v', d, l] = v.detach().to('cpu'); REF['kk', d, l] = k.detach().to('cpu')
            if CONT: REF['vc', d, c, l] = v.detach().to('cpu')
        else:
            qt = REF[d, c, l].to(q.device); kt = REF['k', d, c, l].to(q.device); at = REF['m', d, c].to(q.device)
            assert at.shape == allow.shape and bool((at == allow).all()), 'config and FP16 masks differ'
            pt = probs(qt, kt, at, sc)
            z = jsd(p, pt).mean(-1)   # (Hq,)
            if LOGIT:   # keys older than the FP residual + the current chunk and past the sink are the quantized / pruned ones
                kx = kt.repeat_interleave(q.shape[1] // kt.shape[1], 1); kc = k.repeat_interleave(q.shape[1] // k.shape[1], 1)
                lf = (qt[0].float() @ kx[0].float().transpose(-1, -2)) * sc; lc = (q[0].float() @ kc[0].float().transpose(-1, -2)) * sc   # (Hq, S, T)
                pos = torch.arange(T, device=q.device); far = at & ((pos >= P['attn_sink']) & (pos < T - q.shape[2] - P['residual_length']))[None]   # (S, T)
                rowok = far.any(-1)
                if bool(rowok.any()):
                    fm = far[None].expand_as(lf); n_ = fm.sum(-1).clamp_min(1)
                    e = (lc - lf).masked_fill(~fm, 0.0); ev_ = (e.pow(2).sum(-1) / n_) - (e.sum(-1) / n_).pow(2)   # (Hq, S) noise variance
                    f0 = lf.masked_fill(~fm, 0.0); vz = (f0.pow(2).sum(-1) / n_) - (f0.sum(-1) / n_).pow(2)
                    ninf = float('-inf'); lfm = lf.masked_fill(~fm, ninf); lcm = lc.masked_fill(~fm, ninf)
                    top2 = lfm.topk(2, -1); js = top2.indices[..., :1]; m0 = top2.values[..., 0] - top2.values[..., 1]
                    lcj = lcm.gather(-1, js)[..., 0]; lco = lcm.scatter(-1, js, ninf).max(-1).values; m1 = lcj - lco
                    flip = (lcm.argmax(-1) != js[..., 0]).float(); ok = rowok[None].expand_as(m0) & torch.isfinite(m0) & torch.isfinite(m1)
                    Z_ = lambda t_: torch.where(ok, t_, torch.zeros_like(t_)).sum(-1)
                    DEC = float(plan.get('dec_margin', 2.0)); dec = ok & (m0 > DEC)   # 11-20 13h: DECISIVE retrieval rows (FP16 top far key > DEC logits above the next; gap-count regime)
                    Zd_ = lambda t_: torch.where(dec, t_, torch.zeros_like(t_)).sum(-1)
                    if plan.get('m0hist'):
                        hb = (m0.clamp(0, 11.99) / 0.125).long().clamp(0, 95); hh = LGH.setdefault(l, torch.zeros(q.shape[1], 96))
                        hh.scatter_add_(1, torch.where(ok, hb, torch.zeros_like(hb)).cpu(), ok.float().cpu())
                    acc2 = LGA.setdefault((d, l), torch.zeros(10, q.shape[1]))   # row 9 (11-20 17h): F = expected decisive flips, sum of sigmoid(m0) * 1[m1 < 0] (threshold-free)
                    acc2 += torch.stack([Z_(ev_), Z_(vz), Z_(flip), Z_((m0 - m1).clamp_min(0)), Z_(m0), ok.float().sum(-1), Zd_(flip), Zd_((m0 - m1).clamp_min(0)), dec.float().sum(-1), Z_(torch.sigmoid(m0) * (m1 < 0).float())]).cpu()
            if CSEL and (d, c) in EVS:
                rws, I, Mk = (u.to(q.device) for u in EVS[d, c])
                def srcm(pp):            # (Hq, E): mass on the copy sources; argmax on a source
                    g = pp[:, rws]                                       # (Hq, E, T)
                    ms = (g.gather(2, I[None].expand(g.shape[0], -1, -1)) * Mk[None]).sum(-1)
                    am = g.argmax(-1); hit = ((I[None] == am[..., None]) & Mk[None]).any(-1)
                    return ms, hit
                mc, hc = srcm(p); mf, hf = srcm(pt)
                lo = lambda m_: torch.log(m_.clamp(1e-6, 1 - 1e-6)) - torch.log1p(-m_.clamp(1e-6, 1 - 1e-6))
                acc_ = CSA.setdefault((d, l), torch.zeros(4, mc.shape[0]))
                acc_ += torch.stack([mf.sum(1), (hf & ~hc).float().sum(1), (lo(mf) - lo(mc)).clamp_min(0).sum(1), torch.full((mc.shape[0],), float(mc.shape[1]), device=mc.device)]).cpu()
            ACC.setdefault((d, l), []).append(z.cpu())
            if CONT:   # C_h = sum_q ||sum_j a_fp,j (v'_j - v_j)||^2 / (8 sum_q Var_a(v)_q): the smallest routing JSD that causes the same read error
                g_ = q.shape[1] // v.shape[1]; vf = REF['vc', d, c, l].to(v.device)[0].float().repeat_interleave(g_, 0)
                dv = v[0].float().repeat_interleave(g_, 0) - vf
                if CONT == 'tilt':
                    kx = kt.repeat_interleave(q.shape[1] // kt.shape[1], 1)
                    lpt = ((qt[0].float() @ kx[0].float().transpose(-1, -2)) * sc).masked_fill(~at[None], float('-inf')).log_softmax(-1)
                    CAC.setdefault((d, l), []).append(tilt_jsd(lpt, vf, pt @ dv).mean(-1).cpu())
                else:
                    CAC.setdefault((d, l), []).append(torch.stack([(pt @ dv).pow(2).sum(-1).sum(-1), ((pt @ vf.pow(2)).sum(-1) - (pt @ vf).pow(2).sum(-1)).sum(-1)]).cpu())
            ot = REF['o', d, c, l].to(q.device).float(); dl_ = (outp[0].float() - ot)   # value side: the head's output error, (S, H, d)
            VAC.setdefault((d, l), []).append(torch.stack([dl_.pow(2).sum((0, 2)), ot.pow(2).sum((0, 2))]).cpu())
            if FMT is not None and c == nch - 1:   # RETRIEVAL-READ damage: a head that reads one cached token j returns its value v_j, so the
                # expected second-order output KL of one read of a uniformly chosen cached token is mean_j dv_j^T F_h dv_j (no query, no prose attention)
                dv = (v[0].float() - REF['v', d, l][0].to(v.device).float()).repeat_interleave(q.shape[1] // v.shape[1], 0)   # (Hq, T, d)
                RQ.setdefault((d, l), []).append((torch.einsum('htd,hde,hte->h', dv, FMT[l].to(dv.device), dv) / dv.shape[1]).cpu())
                kr = REF['kk', d, l].to(k.device).float(); EK.setdefault((d, l), []).append(torch.stack([(k[0].float() - kr[0]).pow(2).sum(), kr.pow(2).sum(), dv.pow(2).sum() / (q.shape[1] // v.shape[1]), REF['v', d, l].to(k.device).float().pow(2).sum()]).cpu())
            if FMT is not None:   # sum over queries of dO^T F_h dO per head: the second-order output KL carried by head h's output
                FQ.setdefault((d, l), []).append(torch.einsum('shd,hde,she->h', dl_, FMT[l].to(dl_.device), dl_).cpu())

    def patched(orig):
        def af(module, pkv):
            ip, f = orig(module, pkv)
            if ST['mode'] is None or ip or not getattr(pkv, 'is_stride', False):
                return ip, f
            def g(mod, q, k, v, mask, **kw):
                o, w = f(mod, q, k, v, mask, **kw)
                with torch.no_grad():
                    record(mod, q, k, v, mask, o, kw.get('scaling', mod.scaling))
                return o, w
            return ip, g
        return af
    for M_ in (_lk, _qk) + ((_q3,) if _q3 else ()):
        M_.attention_forward = patched(M_.attention_forward)

    def run(arch, mode):
        ST.update(mode=mode, n=0); ACC.clear(); VAC.clear(); FQ.clear(); RQ.clear(); EK.clear(); CAC.clear(); LGA.clear(); LGH.clear(); _ue.PER_SEQ = []
        if CSEL: CSA.clear()
        try:
            with torch.no_grad():
                ev.eval(acc, arch, 'loss', loss_func=P['loss_func'], stride=P['stride'], prefill_prompt=P['prefill_prompt'], score=P.get('score', 'last'))
        finally:
            ST['mode'] = None
        J = [round(float(x), 7) for x in _ue.PER_SEQ]; _ue.PER_SEQ = None
        assert ST['n'] == nd * nch * nl, (ST['n'], nd, nch, nl)
        if mode == 'ref':
            return J, None, None, None, None
        Az = [[round(float(torch.stack(ACC[d, l]).mean()), 8) for l in range(nl)] for d in range(nd)]
        Ah = [[round(float(torch.stack([torch.stack(ACC[d, l]).mean(0) for d in range(nd)]).mean(0)[h]), 8) for h in range(len(ACC[0, l][0]))] for l in range(nl)]
        V = {k_: torch.stack(v_).sum(0) for k_, v_ in VAC.items()}   # (2, H): summed squared error, summed squared FP16 output
        Oz = [[round(float(V[d, l][0].sum() / V[d, l][1].sum()), 8) for l in range(nl)] for d in range(nd)]
        Oh = [[round(float(v_), 8) for v_ in (sum(V[d, l][0] for d in range(nd)) / sum(V[d, l][1] for d in range(nd)))] for l in range(nl)]
        RUN['Rq'] = [[round(float(v_), 10) for v_ in sum(RQ[d, l][0] for d in range(nd)) / nd] for l in range(nl)] if RQ else None
        RUN['Ek'] = [[round(float(sum(EK[d, l][0][0] for d in range(nd)) / sum(EK[d, l][0][1] for d in range(nd))), 8), round(float(sum(EK[d, l][0][2] for d in range(nd)) / sum(EK[d, l][0][3] for d in range(nd))), 8)] for l in range(nl)] if EK else None
        RUN['Ch'] = None
        if CAC and CONT == 'tilt':   # mean over queries, chunks and documents (as Ah)
            RUN['Ch'] = [[round(float(v_), 9) for v_ in torch.stack([torch.stack(CAC[d, l]).mean(0) for d in range(nd)]).mean(0)] for l in range(nl)]
        elif CAC:      # per document: summed over chunks, then the ratio; mean over documents (as Ah)
            Cd = {k_: torch.stack(v_).sum(0) for k_, v_ in CAC.items()}
            RUN['Ch'] = [[round(float(v_), 9) for v_ in sum(Cd[d, l][0] / (8.0 * Cd[d, l][1]) for d in range(nd)) / nd] for l in range(nl)]
        RUN['Fq'] = [[round(float(v_), 10) for v_ in sum(torch.stack(FQ[d, l]).sum(0) for d in range(nd)) / nd] for l in range(nl)] if FQ else None
        RUN['M0H'] = [[[int(v_) for v_ in LGH[l][h_].tolist()] for h_ in range(LGH[l].shape[0])] if l in LGH else None for l in range(nl)] if LGH else None
        RUN['LG'] = [[[[round(float(v_), 6) for v_ in LGA[d, l][r_].tolist()] for r_ in range(LGA[d, l].shape[0])] if (d, l) in LGA else None for l in range(nl)] for d in range(nd)] if LOGIT else None   # [doc][layer][stat][head]
        RUN['CS'] = {k_: [[[round(float(v_), 5) for v_ in CSA[d, l][r_].tolist()] if (d, l) in CSA else None for l in range(nl)] for d in range(nd)] for r_, k_ in enumerate(('wsrc', 'flip', 'lodrop', 'n'))} if CSEL else None
        torch.cuda.empty_cache(); return J, Az, Ah, Oz, Oh

    ref = plan['reference']; fl = os.path.join(plan['out'], f'reference_shard{a.shard}.json')
    Jr, _, _, _, _ = run(ref, 'ref')
    print(f"[route] reference kept; self-check relative attention-output error {ST['chk']:.2e}; stored q / k dtype {REF[0, 0, 0].dtype} / {REF['k', 0, 0, 0].dtype}", flush=True)
    assert ST['chk'] <= 2e-2, 'recomputed attention distribution does not reproduce the attention output'
    if not os.path.exists(fl):
        Jr2, Z0, H0, O0, _ = run(ref, 'cfg')
        print(f'[route] floor: reference twice, routing JSD max over layers / docs {np.max(Z0):.2e}, J {np.mean(Jr):.2e}; by layer ' + ' '.join(f'{v:.1e}' for v in np.max(Z0, 0)), flush=True)
        assert np.max(Z0) <= 1e-4, 'the same weights through the same path disagree'
        print(f'[route] value-side floor: relative output error max {np.max(O0):.2e}', flush=True); assert np.max(O0) <= 1e-4
        if CONT:
            print(f"[route] content floor: max C_h {np.max(RUN['Ch']):.2e}", flush=True); assert np.max(RUN['Ch']) <= 1e-4
        json.dump(dict(J=Jr2, Az=Z0, Ah=H0, Oz=O0, Ch=RUN['Ch']), open(fl, 'w'))
    for ci, c in enumerate(todo):
        J, Z, H, OZ, OH = run(c['arch'], 'cfg')
        open(out, 'a').write(json.dumps(dict(id=c['id'], J=J, Az=Z, Ah=H, Oz=OZ, Oh=OH, Fq=RUN['Fq'], Rq=RUN['Rq'], Ek=RUN['Ek'], Ch=RUN['Ch'], CS=RUN.get('CS'), LG=RUN.get('LG'), M0H=RUN.get('M0H'))) + '\n')
        zl = np.mean(Z, 0); print(f"[route] {ci + 1}/{len(todo)} {c['id']} J {np.mean(J):.5f} routing first {zl[0]:.5f} mid {zl[nl // 2]:.5f} last {zl[-1]:.5f} A {np.mean(np.log(zl)):+.3f} check {ST['chk']:.1e}", flush=True)
    print('[route] done', flush=True)


def local(a):
    """LOCAL (TEACHER-FORCED) DAMAGE (rule: PROJECT.md 11-09 05:0x). Per config and search document, through the deployed cache
    path: every decoder layer's input is replaced by FP16's input to that layer at the same call (prefill and every chunk), so
    the layer's cache and output carry only the damage this layer's own weights and cache add. On the 512 answer-span positions:
    the attention output (o_proj) error and the layer-delta (output minus input) error, each as summed squared error over FP16's
    summed squared value -> La[document][layer], Ld[document][layer]; per head of the o_proj input too (Lh[layer][head])."""
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    import torch
    from accelerate import Accelerator
    from evaluator import LlamaEvaluator
    from model.kv_rotation import enable_kv_rotation, self_test
    from utils.func import process_dtype
    import utils.eval as _ue
    plan = json.load(open(a.plan)); P = plan['protocol']
    os.environ['KV_STRIDE_KEEP'] = '1'
    os.makedirs(plan['out'], exist_ok=True)
    out = os.path.join(plan['out'], f'shard{a.shard}.jsonl')
    done = {json.loads(l)['id'] for l in open(out)} if os.path.exists(out) else set()
    todo = [c for c in plan['configs'][a.shard::a.n_shard] if c['id'] not in done]
    print(f'[local] {len(todo)} configs (shard {a.shard}/{a.n_shard})', flush=True)
    if not todo:
        return
    self_test(); enable_kv_rotation(parts='kv')
    config = json.load(open(a.config))[a.model_name]; acc = Accelerator(); mid = f'{a.model_path}/{a.model_name}'
    ev = LlamaEvaluator(
        config, accelerator=acc, device_map={'': 0}, model_id=mid,
        method={'w': ['awq_table'], 'kv': ['kivi', 'think']}, seqlen=P['seqlen'], min_seqlen=P['min_seqlen'], n_sample=P['n_sample'],
        datasets=[P['dataset']], dtype=process_dtype('bfloat16'), bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
        group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]},
        residual_length=P['residual_length'], attn_sink=P['attn_sink'], k_quant_scheme='channel', v_quant_scheme='token',
        loss_func=P['loss_func'], last_tokens=P['last_tokens'], awq_table=a.awq_table, doc_ids=P['doc_ids'])
    nd, nl, S = len(P['doc_ids']), config['n_block'], P['stride']
    ST = dict(mode=None, n=0, m=0); REF = {}; ACC = {}

    def is_layer(mod):
        return type(mod).__name__.endswith('DecoderLayer')

    def pre(mod, args):          # teacher forcing: FP16's input to this layer at this call
        if ST['mode'] is None or not is_layer(mod):
            return None
        i = ST['n']; ST['n'] += 1; l = mod.self_attn.layer_idx; ST['cur'] = (i, l)
        if ST['mode'] == 'ref':
            REF['in', i] = args[0].detach().to('cpu'); return None
        if plan.get('propagate'):   # 11-17 H8: no teacher forcing - each layer sees the quantized model's own input (propagated error)
            return None
        h = REF['in', i].to(args[0].device); assert h.shape == args[0].shape, (h.shape, args[0].shape)
        return (h,) + tuple(args[1:])

    def post(mod, inp, outp):
        if ST['mode'] is None or ST.get('cur') is None or not (is_layer(mod) or getattr(mod, '_local_oproj', False)):
            return
        i, l = ST['cur']; h = outp[0] if isinstance(outp, tuple) else outp
        if is_layer(mod):
            if h.shape[1] != S:
                return
            dl = (h - inp[0]).detach()
            if ST['mode'] == 'ref':
                REF['d', i] = dl.to('cpu')
            else:
                t = REF['d', i].to(dl.device).float(); ACC.setdefault(('d', l), []).append(torch.stack([(dl.float() - t).pow(2).sum(), t.pow(2).sum()]).cpu())
        elif type(mod).__name__ == 'Linear' and getattr(mod, '_local_oproj', False):
            if h.shape[1] != S:
                return
            x = inp[0].detach(); H_ = mod._local_heads; xv = x.view(*x.shape[:-1], H_, -1)
            if ST['mode'] == 'ref':
                REF['a', i] = h.detach().to('cpu'); REF['x', i] = xv.to('cpu')
            else:
                t = REF['a', i].to(h.device).float(); tx = REF['x', i].to(h.device).float()
                ACC.setdefault(('a', l), []).append(torch.stack([(h.float() - t).pow(2).sum(), t.pow(2).sum()]).cpu())
                ACC.setdefault(('ad', l, len(_ue.PER_SEQ or [])), []).append(ACC['a', l][-1])   # 11-17 H11: per-document split (PER_SEQ grows once per document)
                ACC.setdefault(('h', l), []).append(torch.stack([(xv.float() - tx).pow(2).sum((0, 1, 3)), tx.pow(2).sum((0, 1, 3))]).cpu())

    def run(arch, mode):
        ST.update(mode=mode, n=0, cur=None); ACC.clear(); _ue.PER_SEQ = []
        if getattr(ev, 'model', None) is not None:
            mark()
        hp = torch.nn.modules.module.register_module_forward_pre_hook(pre); hq = torch.nn.modules.module.register_module_forward_hook(post)
        try:
            with torch.no_grad():
                ev.eval(acc, arch, 'loss', loss_func=P['loss_func'], stride=P['stride'], prefill_prompt=P['prefill_prompt'], score=P.get('score', 'last'))
        finally:
            hp.remove(); hq.remove(); ST['mode'] = None
        J = [round(float(x), 7) for x in _ue.PER_SEQ]; _ue.PER_SEQ = None
        if mode == 'ref':
            return J, None
        r = lambda k_, l: float(sum(v[0] for v in ACC[k_, l]) / sum(v[1] for v in ACC[k_, l]))
        res = dict(La=[round(r('a', l), 8) for l in range(nl)], Ld=[round(r('d', l), 8) for l in range(nl)],
                   Lad=[[round(float(sum(v[0] for v in ACC['ad', l, d_]) / sum(v[1] for v in ACC['ad', l, d_])), 8) for l in range(nl)] for d_ in sorted({k_[2] for k_ in ACC if k_[0] == 'ad'})],
                   Lh=[[round(float(v_), 8) for v_ in (sum(v[0] for v in ACC['h', l]) / sum(v[1] for v in ACC['h', l]))] for l in range(nl)])
        torch.cuda.empty_cache(); return J, res

    def mark():                  # o_proj modules of the CURRENT model (the evaluator may rebuild it per arch)
        for L_ in ev.model.model.layers:
            L_.self_attn.o_proj._local_oproj = True; L_.self_attn.o_proj._local_heads = L_.self_attn.config.num_attention_heads
    ref = plan['reference']; fl = os.path.join(plan['out'], f'reference_shard{a.shard}.json')
    Jr, _ = run(ref, 'ref')
    if not any(k[0] == 'a' for k in REF):   # the first eval built the model after mark(): mark now and keep the reference again
        REF.clear(); Jr, _ = run(ref, 'ref')
    print(f"[local] reference kept: {sum(1 for k in REF if k[0] == 'in')} layer calls, {sum(1 for k in REF if k[0] == 'a')} attention outputs", flush=True)
    assert any(k[0] == 'a' for k in REF), 'o_proj marks lost: the evaluator rebuilt the layers after mark()'
    if not os.path.exists(fl):
        Jr2, R0 = run(ref, 'cfg'); mx = max(max(R0['La']), max(R0['Ld']))
        print(f'[local] floor: reference twice, teacher-forced local error max {mx:.2e}, J {np.mean(Jr2):.2e}', flush=True)
        assert mx <= 1e-4, 'the same weights through the same path disagree'
        json.dump(dict(J=Jr2, **R0), open(fl, 'w'))
    for ci, c in enumerate(todo):
        J, R = run(c['arch'], 'cfg')
        open(out, 'a').write(json.dumps(dict(id=c['id'], J=J, **R)) + '\n')
        print(f"[local] {ci + 1}/{len(todo)} {c['id']} J {np.mean(J):.5f} attention local first {R['La'][0]:.4f} mid {R['La'][nl // 2]:.4f} last {R['La'][-1]:.4f}; layer local mean {np.mean(R['Ld']):.4f}", flush=True)
    print('[local] done', flush=True)


def fisher(a):
    """HEAD FISHER (rule: PROJECT.md 11-09 03:42, FISHER-WEIGHTED ROUTING). FP16 only (the plan's reference), the 16 search
    documents, one full forward each: a gate g_h = 1 on every head's attention output (before o_proj); on the 512 answer-span
    positions, tokens y_t sampled from FP16's own output distribution, L = sum_t s_t log p(y_t) with Rademacher s_t, so that
    E[(dL/dg_h)^2] = sum_t E[(d log p(y_t)/dg_h)^2] (the Fisher information of the gate, summed over positions); `draws` draws
    per document, mean over documents and draws -> F[layer][head]. Benchmark-free, computed once per model."""
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    import torch
    from accelerate import Accelerator
    from evaluator import LlamaEvaluator
    from model.kv_rotation import enable_kv_rotation, self_test
    from utils.func import process_dtype
    plan = json.load(open(a.plan)); P = plan['protocol']; os.makedirs(plan['out'], exist_ok=True)
    fo = os.path.join(plan['out'], 'fisher_mat.pt' if plan.get('fmat') else 'fisher.json')
    if os.path.exists(fo):
        print('[fisher] exists', fo); return
    self_test(); enable_kv_rotation(parts='kv')
    config = json.load(open(a.config))[a.model_name]; acc = Accelerator(); mid = f'{a.model_path}/{a.model_name}'
    ev = LlamaEvaluator(
        config, accelerator=acc, device_map={'': 0}, model_id=mid,
        method={'w': ['awq_table'], 'kv': ['kivi', 'think']}, seqlen=P['seqlen'], min_seqlen=P['min_seqlen'], n_sample=P['n_sample'],
        datasets=[P['dataset']], dtype=process_dtype('bfloat16'), bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
        group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]},
        residual_length=P['residual_length'], attn_sink=P['attn_sink'], k_quant_scheme='channel', v_quant_scheme='token',
        loss_func=P['loss_func'], last_tokens=P['last_tokens'], awq_table=a.awq_table, doc_ids=P['doc_ids'])
    with torch.no_grad():   # builds the FP16 reference model in the evaluator (the same weights every run's reference used)
        ev.eval(acc, plan['reference'], 'loss', loss_func=P['loss_func'], stride=P['stride'], prefill_prompt=P['prefill_prompt'], score=P.get('score', 'last'))
    m = ev.model; m.eval(); nl = config['n_block']; W = P['last_tokens']; draws = int(plan.get('draws', 8))
    layers = m.model.layers; H = layers[0].self_attn.config.num_attention_heads; hd = layers[0].self_attn.head_dim
    FM = bool(plan.get('fmat'))   # 11-09 04:27: the 128 x 128 Fisher of each head's output (additive perturbation on the answer span) instead of the gate
    G = [torch.zeros(1, W, H, hd, device=m.lm_head.weight.device, dtype=torch.float32, requires_grad=True) if FM else torch.ones(H, device=m.lm_head.weight.device, dtype=torch.float32, requires_grad=True) for _ in range(nl)]
    def pre(l):
        def f(mod, args):
            x = args[0]
            if FM:
                xv = x.view(*x.shape[:-1], H, hd); xv = torch.cat([xv[:, :-W], xv[:, -W:] + G[l].to(x.dtype)], 1); return (xv.view(x.shape),) + tuple(args[1:])
            return (x.view(*x.shape[:-1], H, hd).mul(G[l].to(x.dtype)[:, None]).view(x.shape),) + tuple(args[1:])
        return f
    hs = [layers[l].self_attn.o_proj.register_forward_pre_hook(pre(l)) for l in range(nl)]
    for p_ in m.parameters():
        p_.requires_grad_(False)
    F = torch.zeros(nl, H, hd, hd, dtype=torch.float64) if FM else torch.zeros(nl, H, dtype=torch.float64); n = 0; gen = torch.Generator(device=m.lm_head.weight.device).manual_seed(0)
    try:
        for bi, (inputs, attention_mask, labels) in enumerate(ev.train_loaders[P['dataset']]):
            inputs = inputs.to(m.lm_head.weight.device); am = attention_mask.to(inputs.device) if attention_mask is not None else None
            out = m.model(input_ids=inputs, attention_mask=am, use_cache=False)
            lg = m.lm_head(out[0][:, -W - 1:-1]).float().log_softmax(-1)[0]          # predicts the 512 answer-span tokens
            for r in range(draws):
                y = torch.multinomial(lg.detach().exp(), 1, generator=gen)[:, 0]
                s = torch.randint(0, 2, (W,), generator=gen, device=y.device).float() * 2 - 1
                L = (s * lg.gather(1, y[:, None])[:, 0]).sum()
                gr = torch.autograd.grad(L, G, retain_graph=r < draws - 1)
                if FM:   # per-position blocks, pooled over the W positions: sum_t g_t g_t^T / W
                    F += torch.stack([torch.einsum('thd,the->hde', g[0].double(), g[0].double()).cpu() / W for g in gr])
                else:
                    F += torch.stack([g.detach().double().cpu() ** 2 for g in gr])
                n += 1
            del out, lg; torch.cuda.empty_cache()
            Ft = F.diagonal(dim1=-2, dim2=-1).sum(-1) if FM else F
            print(f'[fisher] doc {bi + 1}: running F total {float(Ft.sum() / n):.3e}, top layer {int((Ft.sum(1)).argmax())}', flush=True)
    finally:
        for h_ in hs:
            h_.remove()
    if FM:
        F = (F / n).float(); torch.save(dict(F=F, draws=draws, n=n), fo); Ft = F.diagonal(dim1=-2, dim2=-1).sum(-1).tolist()
    else:
        F = (F / n).tolist(); json.dump(dict(F=F, draws=draws, n=n), open(fo, 'w')); Ft = F
    print('[fisher] by layer (sum over heads, trace): ' + ' '.join(f'{sum(r):.2e}' for r in Ft), flush=True); print('[fisher] done', flush=True)

def onset(a):
    """ONSET DECISION (PROJECT.md 11-10 14:xx, user: real reasons over diverse aspects). Our high-budget finals lose LongBench code mostly
    by opening the answer in the wrong mode (markdown fence / chat preamble instead of continuing the code). Per config and prompt (the
    benchmark's own prompt build: LongBench format, truncate-in-middle to plan max_length, the same chat rule), the deployed generate
    path (its weights, its KV cache) writes plan['gen'] greedy tokens; kept: the first step's distribution as JSD to the reference
    config (FP16) on the same prompt, the probability mass on tokens that open a fence / backtick, the top token, the written text.
    The reference runs first (its own first-step distributions are the anchor, kept on the CPU)."""
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    import torch
    from accelerate import Accelerator
    from evaluator import LlamaEvaluator
    from model.kv_rotation import enable_kv_rotation, self_test
    from utils.func import process_dtype
    from utils.longbench import _prepare_prompt
    from utils.data import load_longbench_split
    plan = json.load(open(a.plan)); P = plan['protocol']; G = plan.get('gen', 8)
    os.makedirs(plan['out'], exist_ok=True)
    out = os.path.join(plan['out'], f'shard{a.shard}.jsonl')
    done = {json.loads(l)['id'] for l in open(out)} if os.path.exists(out) else set()
    todo = [c for c in plan['configs'][a.shard::a.n_shard] if c['id'] not in done]
    print(f'[onset] {len(todo)} configs (shard {a.shard}/{a.n_shard})', flush=True)
    if not todo:
        return
    self_test(); enable_kv_rotation(parts='kv')
    config = json.load(open(a.config))[a.model_name]; acc = Accelerator(); mid = f'{a.model_path}/{a.model_name}'
    ev = LlamaEvaluator(
        config, accelerator=acc, device_map={'': 0}, model_id=mid,
        method={'w': ['awq_table'], 'kv': ['kivi', 'think']}, seqlen=P['seqlen'], min_seqlen=P['min_seqlen'], n_sample=P['n_sample'],
        datasets=[P['dataset']], dtype=process_dtype('bfloat16'), bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
        group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]},
        residual_length=P['residual_length'], attn_sink=P['attn_sink'], k_quant_scheme='channel', v_quant_scheme='token',
        loss_func=P['loss_func'], last_tokens=P['last_tokens'], awq_table=a.awq_table, doc_ids=P['doc_ids'])
    tok = ev.tokenizer; fmt = json.load(open('utils/longbench_config/dataset2prompt.json')); prompts = []
    if plan.get('generic'):
        # 11-12 GENERIC ONSET (benchmark-agnostic; registered in PROJECT.md 11-12 07:xx): first answer token at NON-benchmark boundaries.
        # gov_report TEST documents (the search corpus) and Python standard-library modules, each cut at a random token budget at a line
        # end, read (i) raw (first token of the next line) and (ii) inside one chat turn with a fixed generic instruction.
        from utils.longbench import build_chat
        from datasets import load_dataset
        rs = np.random.RandomState(0); n_ = plan['generic']; L_ = plan['max_length']
        gov = [d['document'] for d in load_dataset('launch/gov_report', 'plain_text', split='test').shuffle(seed=1)][:n_]
        py = [x['context'] for x in map(json.loads, open('utils/longbench_data/pystdlib.jsonl'))]; py = [py[i % len(py)] for i in range(n_)]
        def cut(text):
            ids = tok(text, add_special_tokens=False).input_ids; s_ = tok.decode(ids[:int(rs.randint(2048, L_ - 256))]); k = s_.rfind('\n')
            return s_[:k + 1] if k > 0 else s_
        INS = {'gov': '\n\nSummarize the report above in one paragraph.', 'py': '\n\nContinue the code above.'}
        for src, D in (('gov', gov), ('py', py)):
            for i, d in enumerate(D):
                c_ = cut(d)
                for kind, s_ in (('raw', c_), ('chat', build_chat(tok, c_ + INS[src], a.model_name))):
                    bos = getattr(tok, 'bos_token', None)
                    prompts.append((f'{src}_{kind}:{i}', tok(s_, return_tensors='pt', add_special_tokens=not (bos and s_.startswith(bos))).input_ids))
    for ds, n in ({} if plan.get('generic') else plan['datasets']).items():
        for x in load_longbench_split(ds).select(range(n)):
            s_ = _prepare_prompt(tok, x, plan['max_length'], fmt[ds], ds, a.model_name); bos = getattr(tok, 'bos_token', None)
            prompts.append((f"{ds}:{x['_id']}", tok(s_, return_tensors='pt', add_special_tokens=not (bos and s_.startswith(bos))).input_ids))
    V = len(tok); FENCE = torch.tensor([tok.decode([i]).lstrip().startswith('`') for i in range(V)])
    print(f'[onset] {len(prompts)} prompts, {int(FENCE.sum())} fence-opening tokens', flush=True)

    def write(model):
        model.config.kivi_config.residual_length = P['residual_length']; model.config.quant_kv_output = False; model.config.use_cache = True
        R = []
        with torch.inference_mode():
            for pid, x in prompts:
                x = x.to(model.device)
                o = model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=G, do_sample=False, temperature=1.0, num_beams=1,
                                   return_dict_in_generate=True, output_logits=True)
                lp = o.logits[0][0].float().log_softmax(-1).cpu(); ids = o.sequences[0, x.shape[1]:].cpu()
                R.append((pid, lp, tok.decode(ids, skip_special_tokens=True))); del o
        torch.cuda.empty_cache(); return R

    # 11-12 JPRE: the search documents read in ONE prefill pass through the deployed path (K / V full precision inside the prefill, the
    # state every answer's first token is computed in); per document mean JSD to FP16 over the last last_tokens positions.
    JP = bool(plan.get('jpre')); DOCS = [x.clone() for x, _, _ in ev.train_loaders[P['dataset']]] if JP else []; LT = P['last_tokens']
    def pre(model):
        model.config.kivi_config.residual_length = P['residual_length']; model.config.quant_kv_output = False; model.config.use_cache = True
        o = []
        with torch.inference_mode():
            for x in DOCS:
                o.append(model(input_ids=x.to(model.device), use_cache=True).logits[0, -LT:].float().log_softmax(-1).to(torch.bfloat16).cpu())
        torch.cuda.empty_cache(); return o
    def jpre(Q, Pr):
        v = []
        for lq, lp in zip(Q, Pr):
            lq, lp = lq.float(), lp.float(); lm = torch.logsumexp(torch.stack([lp, lq]), 0) - np.log(2.0)
            v.append(round(float((0.5 * ((lp.exp() * (lp - lm)).sum(-1) + (lq.exp() * (lq - lm)).sum(-1))).mean()), 7))
        return v

    ref = plan['reference']; mref = ev.sample(ref); R0 = write(mref); PR = pre(mref) if JP else None
    if JP: print(f'[onset] jpre floor (reference vs itself) {np.mean(jpre(pre(mref), PR)):.2e} over {len(DOCS)} documents', flush=True)
    fl = os.path.join(plan['out'], f'reference_shard{a.shard}.json')
    def rows(R):
        o = []
        for (pid, lq, txt), (_, lp, _) in zip(R, R0):
            lm = torch.logsumexp(torch.stack([lp, lq]), 0) - np.log(2.0)
            j = 0.5 * float((lp.exp() * (lp - lm)).sum() + (lq.exp() * (lq - lm)).sum())
            o.append(dict(p=pid, jsd=round(j, 7), fence=round(float(lq.exp()[:len(FENCE)][FENCE].sum()), 6), top=int(lq.argmax()), ref_top=int(lp.argmax()), txt=txt[:80]))
        return o
    if not os.path.exists(fl):
        json.dump(rows(R0), open(fl, 'w'))
        print(f"[onset] reference: fence mass {np.mean([r['fence'] for r in rows(R0)]):.4f}, greedy fenced {np.mean([r['txt'].lstrip().startswith('`') for r in rows(R0)]):.3f}", flush=True)
    for ci, c in enumerate(todo):
        mc = ev.sample(c['arch']); O = rows(write(mc)); JPv = jpre(pre(mc), PR) if JP else None
        open(out, 'a').write(json.dumps(dict(id=c['id'], rows=O, **(dict(jpre=JPv) if JP else {}))) + '\n')
        if JP: print(f"[onset] {c['id']} jpre {np.mean(JPv):.5f}", flush=True)
        print(f"[onset] {ci + 1}/{len(todo)} {c['id']} JSD {np.mean([r['jsd'] for r in O]):.5f} fence mass {np.mean([r['fence'] for r in O]):.4f} greedy fenced {np.mean([r['txt'].lstrip().startswith('`') for r in O]):.3f} top = ref top {np.mean([r['top'] == r['ref_top'] for r in O]):.3f}", flush=True)
    print('[onset] done', flush=True)

def ansfid(a):
    """WHY DO THE WINNERS WIN? ANSWER-TOKEN FIDELITY ON EACH BENCHMARK'S OWN PROMPTS (PROJECT.md 11-10 23:xx; user: 'we need to find why
    winner configs of all search results win over benchmarks to design our project'). Diagnostic, never a search objective.
    Prompts = the benchmarks' own builds at 16K, items spread over each task: LongBench (16 English sets, truncate-in-middle to
    plan max_length, the same chat rule), HELMET (10 tasks, HELMET's data + truncation, 50 questions as measured), LongProc (countdown,
    tom_tracking 2K, chat template without thinking). The reference config (FP16) writes its greedy answer (<= plan gen_cap tokens,
    the benchmark's own stop rule) and keeps its top-32 log-probs per answer token; every config is teacher-forced along that answer
    through its deployed cache (prefill, then the answer in 128-token chunks, as utils/longgen._ans). Row per prompt: JSD per answer
    token (top-32 + rest), CE of FP16's token, flip (config's top token differs), FP16's top-1 probability."""
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    import torch
    from accelerate import Accelerator
    from evaluator import LlamaEvaluator
    from model.kv_rotation import enable_kv_rotation, self_test
    from utils.func import process_dtype
    from utils.longbench import _prepare_prompt
    from utils.data import load_longbench_split
    plan = json.load(open(a.plan)); P = plan['protocol']; CAP = plan.get('gen_cap', 64)
    os.makedirs(plan['out'], exist_ok=True)
    out = os.path.join(plan['out'], f'shard{a.shard}.jsonl')
    done = {json.loads(l)['id'] for l in open(out)} if os.path.exists(out) else set()
    todo = [c for c in plan['configs'][a.shard::a.n_shard] if c['id'] not in done]
    print(f'[ansfid] {len(todo)} configs (shard {a.shard}/{a.n_shard})', flush=True)
    if not todo:
        return
    self_test(); enable_kv_rotation(parts='kv')
    config = json.load(open(a.config))[a.model_name]; acc = Accelerator(); mid = f'{a.model_path}/{a.model_name}'
    ev = LlamaEvaluator(
        config, accelerator=acc, device_map={'': 0}, model_id=mid,
        method={'w': ['awq_table'], 'kv': ['kivi', 'think']}, seqlen=P['seqlen'], min_seqlen=P['min_seqlen'], n_sample=P['n_sample'],
        datasets=[P['dataset']], dtype=process_dtype('bfloat16'), bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
        group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]},
        residual_length=P['residual_length'], attn_sink=P['attn_sink'], k_quant_scheme='channel', v_quant_scheme='token',
        loss_func=P['loss_func'], last_tokens=P['last_tokens'], awq_table=a.awq_table, doc_ids=P['doc_ids'])
    tok = ev.tokenizer; eos = ev.model.generation_config.eos_token_id; eos = list(eos) if isinstance(eos, (list, tuple)) else [eos]
    pad = tok.pad_token_id if tok.pad_token_id is not None else eos[0]
    spread = lambda n_all, n: sorted({int(round(k * (n_all - 1) / max(1, n - 1))) for k in range(n)}) if n_all > n else list(range(n_all))
    prompts = []                                    # (family, task, item key as the benchmark rows store it, input ids, gen, stop ids)
    fmt = json.load(open('utils/longbench_config/dataset2prompt.json')); mx = json.load(open('utils/longbench_config/dataset2maxlen.json'))
    for ds, n in plan['longbench'].items():
        D_ = load_longbench_split(ds)
        for j in spread(len(D_), n):
            x = D_[j]; s_ = _prepare_prompt(tok, x, plan['max_length'], fmt[ds], ds, a.model_name); bos = getattr(tok, 'bos_token', None)
            prompts.append(('LB', ds, x['_id'], tok(s_, return_tensors='pt', add_special_tokens=not (bos and s_.startswith(bos))).input_ids[0], min(CAP, mx[ds]), eos))
    if plan.get('helmet'):
        import random as _r
        import datasets as _dsets
        from types import SimpleNamespace
        from utils.helmet import load_helmet, TASKS, LENGTH_KEY, HELMET_DIR, _tokenize
        hdata, mm = load_helmet(); lk = LENGTH_KEY[int(plan['max_length'])]
        tk_h = tok
        if not getattr(tok, 'is_fast', False):
            from transformers import AutoTokenizer
            tk_h = AutoTokenizer.from_pretrained(tok.name_or_path, use_fast=True)
        nl = list({tk_h.convert_tokens_to_ids(t) for t in ('\n', 'Ċ', 'ĊĊ', '<0x0A>')} - {None, tk_h.unk_token_id})
        for task, n in plan['helmet'].items():
            cat, shots, stop_nl, _, _ = TASKS[task]; c = mm[task][lk]
            args_h = SimpleNamespace(max_test_samples=plan.get('helmet_samples', 50), shots=shots, seed=42)
            tf = os.path.join(HELMET_DIR, c['test_files']) if c.get('test_files') else None
            df = os.path.join(HELMET_DIR, c['demo_files']) if c.get('demo_files') else None
            _r.seed(42); _map = _dsets.Dataset.map
            _dsets.Dataset.map = lambda self, *x, **kw: _map(self, *x, **{k: v for k, v in kw.items() if k != 'num_proc'})
            try:
                data = hdata.load_data(args_h, task + c.get('name_postfix', ''), tf, df)
            finally:
                _dsets.Dataset.map = _map
            items = data['data']; gen = int(c['generation_max_length']); rp = plan.get('helmet_rows', 0)
            if rp and len(items) > rp:                  # the benchmark's own row selection (utils/helmet.py rows_per_task); key = row index i there
                bb = len(items) // rp; items = [items[k * bb + k % bb] for k in range(rp)]
            for j in spread(len(items), n):
                it = items[j]; enc = _tokenize(it, data, tk_h, int(plan['max_length']), gen)
                prompts.append(('HELMET', task, j, enc.input_ids[0], min(CAP, gen), eos + (nl if stop_nl else [])))
    if plan.get('longproc'):
        from utils.longgen import _load_longproc, LONGPROC_DIR
        for name, n in plan['longproc'].items():
            items, _ = _load_longproc(name, 0, LONGPROC_DIR)
            for j in range(min(n, len(items))):
                msg = [{'role': 'user', 'content': items[j]['input_prompt']}]
                s_ = tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                prompts.append(('LongProc', 'lp:' + name, j, tok(s_, return_tensors='pt').input_ids[0], plan.get('longproc_gen', 128), eos))
    if plan.get('ruler'):                           # 2026-11-22 I2 tie states: RULER-style synthetic prompts at a NEW seed (no verdict data, no labels)
        for r_ in ruler_prompts(ev, tok, mid, os.path.join(plan['out'], f"ruler_prompts_s{plan['ruler']['seed']}.json"), n=plan['ruler']['n'], L=plan['ruler']['length'], seed=plan['ruler']['seed']):
            prompts.append(('RULER', r_['task'], len(prompts), torch.tensor(r_['ids']), plan['ruler'].get('gen', 32), eos))
    print(f'[ansfid] {len(prompts)} prompts: ' + ', '.join(f'{f} {sum(p[0] == f for p in prompts)}' for f in ('LB', 'HELMET', 'LongProc', 'RULER')), flush=True)

    def lg(model, x, y):                            # log-probs of y's tokens after x; prefill, then the cache grown in 128-token chunks
        with torch.no_grad():
            try:
                o = model(x[None].to(model.device), use_cache=True, logits_to_keep=1)
            except TypeError:
                o = model(x[None].to(model.device), use_cache=True, num_logits_to_keep=1)
            pkv, L, seq = o.past_key_values, [o.logits[0, -1:].float()], y.to(model.device)
            for s0 in range(0, len(y) - 1, 128):
                o = model(seq[None, s0:min(s0 + 128, len(y) - 1)], past_key_values=pkv, use_cache=True)
                pkv = o.past_key_values; L.append(o.logits[0].float())
            del pkv
            return torch.cat(L, 0)[:len(y)].log_softmax(-1)

    def cache_mode(model):
        model.config.kivi_config.residual_length = P['residual_length']; model.config.quant_kv_output = False; model.config.use_cache = True

    fl = os.path.join(plan['out'], 'reference.json')
    if not os.path.exists(fl):                      # every shard writes the same reference; the first to finish keeps it
        model = ev.sample(plan['reference']); cache_mode(model); R0 = []
        with torch.inference_mode():
            for fam, task, key, x, gen, stop in prompts:
                o = model.generate(x[None].to(model.device), attention_mask=torch.ones_like(x[None]).to(model.device), max_new_tokens=gen,
                                   do_sample=False, num_beams=1, temperature=1.0, eos_token_id=stop, pad_token_id=pad)
                ref = o[0, len(x):].cpu()
                if len(ref) == 0:
                    ref = torch.tensor([eos[0]])
                t = lg(model, x, ref).topk(32, -1)
                R0.append(dict(fam=fam, task=task, key=key, ref=ref.tolist(), top_ids=t.indices.cpu().tolist(), top_lp=[[round(v, 4) for v in u] for u in t.values.cpu().tolist()]))
        torch.cuda.empty_cache()
        json.dump(R0, open(fl + f'.{a.shard}', 'w'))
        try:
            os.link(fl + f'.{a.shard}', fl)         # exclusive: the first shard's reference is the one every shard reads
        except FileExistsError:
            pass
    R0 = json.load(open(fl)); assert len(R0) == len(prompts) and all(r['task'] == p[1] and str(r['key']) == str(p[2]) for r, p in zip(R0, prompts))

    def rows(model):
        cache_mode(model); O = []
        with torch.inference_mode():
            for (fam, task, key, x, _, _), r in zip(prompts, R0):
                ref = torch.tensor(r['ref']); l = lg(model, x, ref); ti = torch.tensor(r['top_ids'], device=l.device); p = torch.tensor(r['top_lp'], device=l.device).exp()
                q = l.gather(1, ti).exp(); p = torch.cat([p, (1 - p.sum(1, keepdim=True)).clamp_min(1e-6)], 1); q = torch.cat([q, (1 - q.sum(1, keepdim=True)).clamp_min(1e-6)], 1); m_ = (p + q) / 2
                j = (.5 * (p * (p / m_).log()).sum(1) + .5 * (q * (q / m_).log()).sum(1))
                O.append(dict(fam=fam, task=task, key=key, n=len(ref), jsd=round(float(j.mean()), 7), jsd_t=[round(v, 6) for v in j.tolist()],
                              ce=round(float(-l[torch.arange(len(ref)), ref.to(l.device)].mean()), 6), flip=round(float((l.argmax(-1).cpu() != ref).float().mean()), 4),
                              p1=[round(v, 4) for v in p[:, 0].tolist()]))
                del l
        torch.cuda.empty_cache(); return O
    if a.shard == 0 and not os.path.exists(os.path.join(plan['out'], 'floor.json')):
        F0 = rows(ev.sample(plan['reference'])); json.dump(F0, open(os.path.join(plan['out'], 'floor.json'), 'w'))
        print(f"[ansfid] floor (reference as config): JSD {np.mean([r['jsd'] for r in F0]):.2e}, flip {np.mean([r['flip'] for r in F0]):.4f}", flush=True)
    for ci, c in enumerate(todo):
        O = rows(ev.sample(c['arch']))
        open(out, 'a').write(json.dumps(dict(id=c['id'], rows=O)) + '\n')
        print(f"[ansfid] {ci + 1}/{len(todo)} {c['id']} " + ', '.join(f"{f} JSD {np.mean([r['jsd'] for r in O if r['fam'] == f]):.4f}" for f in ('LB', 'HELMET', 'LongProc', 'RULER') if any(r['fam'] == f for r in O)), flush=True)
    print('[ansfid] done', flush=True)

def gold(a):
    """TASK-LOSS SUITE G (user 11-13: 'both in parallel'; rule in twin/gold_read.py). Gold-answer negative log-likelihood, teacher-forced through
    the deployed cache (prefill, then the answer in 128-token chunks), on a held-out development suite whose items never occur in the test
    benchmarks: RULER tasks generated with seed plan['ruler_seed'] (tests use seed 0), and next-line code completion cut from the Python
    standard library (no LongBench overlap), prompt format of LongBench lcc. Gold answer = FP16's greedy answer when it is right, else the
    references in the task's answer format (so configs that fix FP16's misses are rewarded). Row per item: answer tokens, NLL sum, FP16 right."""
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    import torch
    from accelerate import Accelerator
    from evaluator import LlamaEvaluator
    from model.kv_rotation import enable_kv_rotation, self_test
    from utils.func import process_dtype
    from utils.ruler import eval_ruler
    from utils.data import load_longbench_split
    plan = json.load(open(a.plan)); P = plan['protocol']
    os.makedirs(plan['out'], exist_ok=True)
    out = os.path.join(plan['out'], f'shard{a.shard}.jsonl')
    done = {json.loads(l)['id'] for l in open(out)} if os.path.exists(out) else set()
    todo = [c for c in plan['configs'][a.shard::a.n_shard] if c['id'] not in done]
    print(f'[gold] {len(todo)} configs (shard {a.shard}/{a.n_shard})', flush=True)
    if not todo:
        return
    self_test(); enable_kv_rotation(parts='kv')
    config = json.load(open(a.config))[a.model_name]; acc = Accelerator(); mid = f'{a.model_path}/{a.model_name}'
    ev = LlamaEvaluator(
        config, accelerator=acc, device_map={'': 0}, model_id=mid,
        method={'w': ['awq_table'], 'kv': ['kivi', 'think']}, seqlen=P['seqlen'], min_seqlen=P['min_seqlen'], n_sample=P['n_sample'],
        datasets=[P['dataset']], dtype=process_dtype('bfloat16'), bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
        group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]},
        residual_length=P['residual_length'], attn_sink=P['attn_sink'], k_quant_scheme='channel', v_quant_scheme='token',
        loss_func=P['loss_func'], last_tokens=P['last_tokens'], awq_table=a.awq_table, doc_ids=P['doc_ids'])
    tok = ev.tokenizer; eos = ev.model.generation_config.eos_token_id; eos = list(eos) if isinstance(eos, (list, tuple)) else [eos]
    pad = tok.pad_token_id if tok.pad_token_id is not None else eos[0]
    fp = os.path.join(plan['out'], 'prompts.json')
    if not os.path.exists(fp):                      # build once (first shard); every shard reads the same file
        items = []
        m = ev.model; cap = []
        def stub(input_ids=None, **kw):
            cap.append(input_ids[0].tolist())
            return torch.cat([input_ids, torch.full((input_ids.shape[0], 1), eos[0], device=input_ids.device)], 1)
        m.generate = stub
        for t, n in plan['ruler'].items():
            cap.clear(); pe = os.path.join(plan['out'], f'ruler_{t}.jsonl')
            eval_ruler(m, tok, mid, yaml_path='utils/ruler_utils', tasks=[t], length=[plan['ruler_length']], batch_size=1, nsample=n, seed=plan['ruler_seed'],
                       topk_logits=0, per_example_path=pe)
            R = [json.loads(l) for l in open(pe)]; assert len(R) == len(cap) == n, (t, len(R), len(cap))
            for r, ids in zip(R, cap):
                refs = r['references'] if isinstance(r['references'], list) else [r['references']]
                items.append(dict(fam='ruler', task=t, key=r['input_sha256'][:16], ids=ids, refs=refs))
        del m.generate
        D = load_longbench_split('pystdlib'); fmt = 'Please complete the code given below. \n{context}Next line of code:\n'; rng = np.random.default_rng(plan.get('code_seed', 0))
        for j in range(len(D)):
            if sum(i['fam'] == 'code' for i in items) >= plan['code_n']: break
            lines = D[j]['context'].split('\n'); ids_all = tok('\n'.join(lines), add_special_tokens=False).input_ids
            if len(ids_all) < plan['code_ctx'] + 200: continue
            cand = [k for k in range(len(lines) // 2, len(lines)) if len(lines[k].strip()) > 12 and not lines[k].strip().startswith('#')]
            for k in rng.choice(cand, size=plan.get('code_per_doc', 1), replace=False):   # 11-13: code_per_doc cut points per document (default 1 = as before)
                k = int(k); pre = '\n'.join(lines[:k]) + '\n'
                pid = tok(pre, add_special_tokens=False).input_ids[-plan['code_ctx']:]; ctx = tok.decode(pid)
                ids = tok(fmt.format(context=ctx), return_tensors='pt').input_ids[0].tolist()
                items.append(dict(fam='code', task='pystdlib', key=f'{j}:{k}', ids=ids, refs=[lines[k]]))
        json.dump(items, open(fp + f'.{a.shard}', 'w'))
        try: os.link(fp + f'.{a.shard}', fp)
        except FileExistsError: pass
    items = json.load(open(fp))
    print(f"[gold] {len(items)} items: " + ', '.join(f"{t} {sum(i['task'] == t for i in items)}" for t in sorted({i['task'] for i in items})), flush=True)

    def lg(model, x, y):                            # log-probs of y's tokens after x (as ansfid)
        with torch.no_grad():
            try:
                o = model(x[None].to(model.device), use_cache=True, logits_to_keep=1)
            except TypeError:
                o = model(x[None].to(model.device), use_cache=True, num_logits_to_keep=1)
            pkv, L, seq = o.past_key_values, [o.logits[0, -1:].float()], y.to(model.device)
            for s0 in range(0, len(y) - 1, 128):
                o = model(seq[None, s0:min(s0 + 128, len(y) - 1)], past_key_values=pkv, use_cache=True)
                pkv = o.past_key_values; L.append(o.logits[0].float())
            del pkv
            return torch.cat(L, 0)[:len(y)].log_softmax(-1)

    def cache_mode(model):
        model.config.kivi_config.residual_length = P['residual_length']; model.config.quant_kv_output = False; model.config.use_cache = True
    from utils.ruler_utils import common_utils as _cu
    fg = os.path.join(plan['out'], 'gold.json')
    if not os.path.exists(fg):                      # FP16 answers; gold = FP16's answer if right, else the references in the answer format
        model = ev.sample(plan['reference']); cache_mode(model); G = []
        with torch.inference_mode():
            for it in items:
                x = torch.tensor(it['ids']); gen = 64 if it['fam'] == 'code' else plan.get('ruler_gen', 128)
                o = model.generate(x[None].to(model.device), attention_mask=torch.ones_like(x[None]).to(model.device), max_new_tokens=gen,
                                   do_sample=False, num_beams=1, temperature=1.0, eos_token_id=eos, pad_token_id=pad)
                txt = tok.decode(o[0, len(x):], skip_special_tokens=True)
                if it['fam'] == 'code':
                    first = next((l_ for l_ in txt.lstrip('\n').split('\n') if l_.strip()), ''); right = first.strip() == it['refs'][0].strip()
                    gold = (txt.split('\n')[0] if right else it['refs'][0]).rstrip() + '\n'
                    if right: gold = first.rstrip() + '\n'
                else:
                    sc = float(_cu.string_match_all([txt], [it['refs']])) if hasattr(_cu, 'string_match_all') else float(all(r_.lower() in txt.lower() for r_ in it['refs']))
                    right = sc >= 1.0; gold = txt if right else ' ' + ', '.join(it['refs'])
                G.append(dict(gold=tok(gold, add_special_tokens=False).input_ids, fp_right=bool(right), fp_text=txt[:300]))
        torch.cuda.empty_cache(); json.dump(G, open(fg + f'.{a.shard}', 'w'))
        try: os.link(fg + f'.{a.shard}', fg)
        except FileExistsError: pass
    G = json.load(open(fg)); assert len(G) == len(items)
    print(f"[gold] FP16 right: " + ', '.join(f"{t} {sum(g['fp_right'] for g, i in zip(G, items) if i['task'] == t)}/{sum(i['task'] == t for i in items)}" for t in sorted({i['task'] for i in items})), flush=True)

    def rows(model):
        cache_mode(model); O = []
        with torch.inference_mode():
            for it, g in zip(items, G):
                y = torch.tensor(g['gold']); l = lg(model, torch.tensor(it['ids']), y)
                nl_ = -l[torch.arange(len(y)), y.to(l.device)]
                O.append(dict(task=it['task'], n=len(y), nll=round(float(nl_.sum()), 5), first=round(float(nl_[0]), 5), right=g['fp_right']))
                del l
        torch.cuda.empty_cache(); return O
    if a.shard == 0 and not os.path.exists(os.path.join(plan['out'], 'fp16.json')):
        F0 = rows(ev.sample(plan['reference'])); json.dump(F0, open(os.path.join(plan['out'], 'fp16.json'), 'w'))
    for ci, c in enumerate(todo):
        O = rows(ev.sample(c['arch']))
        open(out, 'a').write(json.dumps(dict(id=c['id'], rows=O)) + '\n')
        print(f"[gold] {ci + 1}/{len(todo)} {c['id']} " + ', '.join(f"{t} {np.sum([r['nll'] for r in O if r['task'] == t]) / np.sum([r['n'] for r in O if r['task'] == t]):.4f}" for t in sorted({r['task'] for r in O})), flush=True)
    print('[gold] done', flush=True)


def copy(a):
    """WHERE DOES THE RECALL ANSWER GO WRONG (PROJECT.md 11-11 13:5x; user: look at generated tokens and logits, not only accuracy).
    HELMET json_kv at 16K, the 50 rows the benchmark scores, prompts as utils/helmet.py builds them. Per config, the GOLD value
    (' ' + answer) is teacher-forced through the deployed cache path (prefill the prompt, then the answer in one chunk, as ansfid):
    per answer token the gold token's log-prob and rank, the top-1 token and the top-1 / top-2 log-probs. Attention, exactly as the
    model forms it (its queries, its cache's keys, its mask): for the query that predicts each answer token (the prefill's last
    position for token 0), every head's mass on five context spans: tv = the asked key's value in the JSON object, tk = the asked
    key in the object, ov = the other values, ok = the other keys, qk = the key as asked after the object; and, first, ex = the
    exact copy source (the context tokens holding the characters of the answer token being predicted; part of tv). Saved per item
    as mean over answer tokens (Mm) and at token 0 (M0), shape (layers, heads, 6) = (ex, tv, tk, ov, ok, qk), in <out>/<id>.npz."""
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    import re, random as _r
    import torch
    import datasets as _dsets
    from types import SimpleNamespace
    from accelerate import Accelerator
    from evaluator import LlamaEvaluator
    from model.kv_rotation import enable_kv_rotation, self_test
    from utils.func import process_dtype
    from utils.helmet import load_helmet, TASKS, LENGTH_KEY, HELMET_DIR
    import model.llama_kivi as _lk, model.qwen2_kivi as _qk
    try:
        import model.qwen3_kivi as _q3
    except ImportError:
        _q3 = None
    plan = json.load(open(a.plan)); P = plan['protocol']; L = int(plan.get('max_length', 16384))
    os.makedirs(plan['out'], exist_ok=True)
    todo = [c for c in plan['configs'][a.shard::a.n_shard] if not os.path.exists(os.path.join(plan['out'], c['id'].replace(':', '_') + '.npz'))]
    print(f'[copy] {len(todo)} configs (shard {a.shard}/{a.n_shard})', flush=True)
    if not todo:
        return
    self_test(); enable_kv_rotation(parts='kv')
    config = json.load(open(a.config))[a.model_name]; acc = Accelerator(); mid = f'{a.model_path}/{a.model_name}'
    ev = LlamaEvaluator(
        config, accelerator=acc, device_map={'': 0}, model_id=mid,
        method={'w': ['awq_table'], 'kv': ['kivi', 'think']}, seqlen=P['seqlen'], min_seqlen=P['min_seqlen'], n_sample=P['n_sample'],
        datasets=[P['dataset']], dtype=process_dtype('bfloat16'), bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
        group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]},
        residual_length=P['residual_length'], attn_sink=P['attn_sink'], k_quant_scheme='channel', v_quant_scheme='token',
        loss_func=P['loss_func'], last_tokens=P['last_tokens'], awq_table=a.awq_table, doc_ids=P['doc_ids'])
    tok = ev.tokenizer
    if not getattr(tok, 'is_fast', False):
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(tok.name_or_path, use_fast=True)
    # the benchmark's prompts (utils/helmet.py: row selection, _tokenize with the context cut kept as text for the span offsets)
    hdata, mm = load_helmet(); c_ = mm['json_kv'][LENGTH_KEY[L]]; _, shots, _, _, _ = TASKS['json_kv']
    args_h = SimpleNamespace(max_test_samples=plan.get('helmet_samples', 50), shots=shots, seed=42)
    tf = os.path.join(HELMET_DIR, c_['test_files']) if c_.get('test_files') else None
    df = os.path.join(HELMET_DIR, c_['demo_files']) if c_.get('demo_files') else None
    _r.seed(42); _map = _dsets.Dataset.map
    _dsets.Dataset.map = lambda self, *x, **kw: _map(self, *x, **{k: v for k, v in kw.items() if k != 'num_proc'})
    try:
        data = hdata.load_data(args_h, 'json_kv' + c_.get('name_postfix', ''), tf, df)
    finally:
        _dsets.Dataset.map = _map
    items = data['data']; gen = int(c_['generation_max_length']); rp = plan.get('helmet_rows', 50)
    if rp and len(items) > rp:
        bb = len(items) // rp; items = [items[k * bb + k % bb] for k in range(rp)]
    U = re.compile(r'[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}')
    prompts = []
    for i, it in enumerate(items):
        s = dict(it); text = data['prompt_template'].format(**s); enc = tok([text], return_tensors='pt')
        if enc.input_ids.size(1) > L - gen:
            cut = enc.input_ids.size(1) - (L - gen); ctx = tok([s['context']], return_offsets_mapping=True)
            s['context'] = s['context'][:ctx['offset_mapping'][0][-cut][0]]; text = data['prompt_template'].format(**s)
        enc = tok([text], return_offsets_mapping=True); ids = enc['input_ids'][0]; off = enc['offset_mapping'][0]
        ans = s['answer'][0] if isinstance(s['answer'], (list, tuple)) else s['answer']; q = s['question']
        ce = len(s['context']); pos = text.find(f'"{q}": "{ans}"')
        spans = dict(tv=[], tk=[], ov=[], ok=[], qk=[])
        if pos >= 0:
            spans['tk'].append((pos + 1, pos + 1 + len(q))); vs = pos + len(f'"{q}": "'); spans['tv'].append((vs, vs + len(ans)))
        for m_ in U.finditer(text[:ce]):
            if pos >= 0 and pos <= m_.start() < pos + len(f'"{q}": "{ans}"'):
                continue
            pre = text[max(0, m_.start() - 3):m_.start()]
            spans['ov' if pre.endswith(': "') else 'ok'].append((m_.start(), m_.end()))
        qa = text.rfind('Key: ' + q)
        if qa >= ce: spans['qk'].append((qa + 5, qa + 5 + len(q)))
        c2t = np.full(len(text), -1, dtype=np.int64)
        for j, (s0, e0) in enumerate(off):
            if e0 > s0: c2t[s0:e0] = j
        tix = {k_: sorted({int(j) for (cs, cE) in v_ for j in c2t[cs:cE] if j >= 0}) for k_, v_ in spans.items()}
        ye = tok(' ' + ans, add_special_tokens=False, return_offsets_mapping=True); y = ye['input_ids']
        src = []                                    # per answer token: the context tokens holding the same value characters (the copy source)
        for (s0, e0) in ye['offset_mapping']:
            cs, cE = max(s0, 1) - 1, max(e0, 1) - 1
            src.append(sorted({int(j) for j in c2t[vs + cs:vs + max(cE, cs + 1)] if j >= 0}) if pos >= 0 else [])
        prompts.append(dict(i=i, x=torch.tensor(ids), y=torch.tensor(y), tix=tix, src=src, found=pos >= 0))
    print(f"[copy] {len(prompts)} json_kv rows, gold pair located in {sum(p['found'] for p in prompts)}, answer tokens {np.mean([len(p['y']) for p in prompts]):.1f}, "
          f"value tokens {np.mean([len(p['tix']['tv']) for p in prompts]):.1f}, other values {np.mean([len(p['tix']['ov']) for p in prompts]):.0f} tokens", flush=True)
    CATS = ('tv', 'tk', 'ov', 'ok', 'qk')
    ST = dict(on=False, M=None, chk=0.0, idx=None)

    def record(mod, q, k, v, mask, outp, sc, prefill):
        l = mod.layer_idx
        if prefill:
            q = q[:, :, -1:]
        S, T = q.shape[2], k.shape[2]
        kk = k.repeat_interleave(q.shape[1] // k.shape[1], 1)
        s = (q[0].float() @ kk[0].float().transpose(-1, -2)) * sc            # (H, S, T)
        if not prefill:
            if mask is not None and mask.dim() == 4:
                allow = mask[0, 0, -S:, :T] > torch.finfo(mask.dtype).min / 2
            else:
                allow = torch.arange(T, device=q.device)[None] <= (T - S + torch.arange(S, device=q.device))[:, None]
            s = s.masked_fill(~allow[None], float('-inf'))
        p = s.softmax(-1)
        if ST['chk'] == 0.0 and not prefill:
            vv = v.repeat_interleave(q.shape[1] // v.shape[1], 1)[0].float(); o = (p @ vv).transpose(0, 1); r = outp[0].float()
            ST['chk'] = float((o - r).norm() / r.norm())
        m = torch.stack([p[:, :, ST['idx'][c]].sum(-1) if len(ST['idx'][c]) else torch.zeros_like(p[:, :, 0]) for c in CATS], -1)   # (H, S, 5)
        t0 = 0 if prefill else 1                    # answer token predicted by query s: t0 + s
        ex = torch.stack([p[:, s_, ST['src'][t0 + s_]].sum(-1) if len(ST['src'][t0 + s_]) else torch.zeros_like(p[:, 0, 0]) for s_ in range(S)], 1)   # (H, S)
        m = torch.cat([ex[..., None], m], -1)       # (H, S, 6): exact copy source first
        ST['M'].setdefault(l, []).append(m.transpose(0, 1).cpu())          # (S, H, 5)

    def patched(orig):
        def af(module, pkv):
            ip, f = orig(module, pkv)
            if not ST['on']:
                return ip, f
            def g(mod, q, k, v, mask, **kw):
                o, w = f(mod, q, k, v, mask, **kw)
                with torch.no_grad():
                    record(mod, q, k, v, mask, o, kw.get('scaling', mod.scaling), ip)
                return o, w
            return ip, g
        return af
    for M_ in (_lk, _qk) + ((_q3,) if _q3 else ()):
        M_.attention_forward = patched(M_.attention_forward)

    def one(model, pr):
        x, y = pr['x'], pr['y']; ST.update(on=True, M={}, idx={c: torch.tensor(pr['tix'][c], dtype=torch.long, device=model.device) for c in CATS},
                  src=[torch.tensor(u, dtype=torch.long, device=model.device) for u in pr['src']])
        try:
            with torch.no_grad():
                try:
                    o = model(x[None].to(model.device), use_cache=True, logits_to_keep=1)
                except TypeError:
                    o = model(x[None].to(model.device), use_cache=True, num_logits_to_keep=1)
                pkv, Lg = o.past_key_values, [o.logits[0, -1:].float()]
                if len(y) > 1:
                    o = model(y[None, :-1].to(model.device), past_key_values=pkv, use_cache=True); Lg.append(o.logits[0].float())
                del pkv
        finally:
            ST['on'] = False
        lp = torch.cat(Lg, 0)[:len(y)].log_softmax(-1); yy = y.to(lp.device); g_ = lp.gather(1, yy[:, None])[:, 0]
        t2 = lp.topk(2, -1)
        rows = dict(lp=g_.tolist(), rank=(lp > g_[:, None]).sum(-1).tolist(), top=t2.indices[:, 0].tolist(), lp1=t2.values[:, 0].tolist(), lp2=t2.values[:, 1].tolist())
        nl = len(ST['M']); M = torch.stack([torch.cat(ST['M'][l], 0) for l in range(nl)], 0)   # (layers, n_ans, H, 5)
        assert M.shape[1] == len(y), (M.shape, len(y))
        return rows, M.mean(1).numpy(), M[:, 0].numpy()

    def cache_mode(model):
        model.config.kivi_config.residual_length = P['residual_length']; model.config.quant_kv_output = False; model.config.use_cache = True
    cf = ([dict(id='reference', arch=plan['reference'])] if a.shard == 0 and not os.path.exists(os.path.join(plan['out'], 'reference.npz')) else []) + todo
    for ci, c in enumerate(cf):
        model = ev.sample(c['arch']); cache_mode(model); ST['chk'] = 0.0; R, Mm, M0 = [], [], []
        for pr in prompts:
            r_, mm_, m0_ = one(model, pr); R.append(r_); Mm.append(mm_); M0.append(m0_)
        torch.cuda.empty_cache()
        f = os.path.join(plan['out'], c['id'].replace(':', '_') + '.npz')
        np.savez_compressed(f + '.tmp.npz', Mm=np.stack(Mm).astype(np.float32), M0=np.stack(M0).astype(np.float32), rows=json.dumps(R), id=c['id'],
                            y=json.dumps([p['y'].tolist() for p in prompts]), ntix=json.dumps([{k_: len(v_) for k_, v_ in p['tix'].items()} for p in prompts]))
        os.replace(f + '.tmp.npz', f)
        Mm_ = np.stack(Mm); print(f"[copy] {ci + 1}/{len(cf)} {c['id']} gold lp first {np.mean([r_['lp'][0] for r_ in R]):.3f} mean {np.mean([np.mean(r_['lp']) for r_ in R]):.3f}, "
                                 f"rank-0 tokens {np.mean([np.mean(np.array(r_['rank']) == 0) for r_ in R]):.3f}, max-head mass on the value {Mm_[..., 1].max(-1).mean():.3f}, on the exact source {Mm_[..., 0].max(-1).mean():.3f}, check {ST['chk']:.1e}", flush=True)
    print('[copy] done', flush=True)


def icl(a):
    """WHY DOES OURS LOSE HELMET ICL AT QWEN3 4.953 (PROJECT.md 11-12 03:3x; user: look at logits and attention, not only accuracy).
    HELMET icl_trec_coarse / trec_fine / banking77 / clinic150 at 16K, the 50 rows per task the benchmark scores, prompts as
    utils/helmet.py builds them (input_sha256 checked against plan['check_dir'] rows). Labels are random integers per item, so the
    answer must come from the demonstrations ('<text>\\nlabel: <n>'). Per config the gold continuation ' <n>\\n\\n' is teacher-forced
    through the deployed cache path (prefill, then the continuation in one chunk, as copy): per answer token the gold log-prob, rank,
    top-1 and the log-probs of the 10 digit tokens + '\\n\\n'. Attention as the model forms it, from the query that predicts each answer
    token, every head's mass on five context spans: sl = label digits of the demonstrations with the GOLD label, ol = label digits of
    the other demonstrations, st / ot = the texts of those demonstrations, qt = the query text. Saved per item at the query predicting
    the first digit (M1) and averaged over the digit-predicting queries (Md), shape (layers, heads, 5), in <out>/<id>.npz."""
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    import hashlib, random as _r
    import torch
    import datasets as _dsets
    from types import SimpleNamespace
    from accelerate import Accelerator
    from evaluator import LlamaEvaluator
    from model.kv_rotation import enable_kv_rotation, self_test
    from utils.func import process_dtype
    from utils.helmet import load_helmet, TASKS, LENGTH_KEY, HELMET_DIR
    import model.llama_kivi as _lk, model.qwen2_kivi as _qk
    try:
        import model.qwen3_kivi as _q3
    except ImportError:
        _q3 = None
    plan = json.load(open(a.plan)); P = plan['protocol']; L = int(plan.get('max_length', 16384))
    os.makedirs(plan['out'], exist_ok=True)
    todo = [c for c in plan['configs'][a.shard::a.n_shard] if not os.path.exists(os.path.join(plan['out'], c['id'].replace(':', '_') + '.npz'))]
    print(f'[icl] {len(todo)} configs (shard {a.shard}/{a.n_shard})', flush=True)
    if not todo:
        return
    self_test(); enable_kv_rotation(parts='kv')
    config = json.load(open(a.config))[a.model_name]; acc = Accelerator(); mid = f'{a.model_path}/{a.model_name}'
    ev = LlamaEvaluator(
        config, accelerator=acc, device_map={'': 0}, model_id=mid,
        method={'w': ['awq_table'], 'kv': ['kivi', 'think']}, seqlen=P['seqlen'], min_seqlen=P['min_seqlen'], n_sample=P['n_sample'],
        datasets=[P['dataset']], dtype=process_dtype('bfloat16'), bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
        group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]},
        residual_length=P['residual_length'], attn_sink=P['attn_sink'], k_quant_scheme='channel', v_quant_scheme='token',
        loss_func=P['loss_func'], last_tokens=P['last_tokens'], awq_table=a.awq_table, doc_ids=P['doc_ids'])
    tok = ev.tokenizer
    if not getattr(tok, 'is_fast', False):
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(tok.name_or_path, use_fast=True)
    CAND = [tok.convert_tokens_to_ids(str(d)) for d in range(10)] + [tok.convert_tokens_to_ids('ĊĊ')]
    assert None not in CAND and len(set(CAND)) == 11, CAND
    hdata, mm = load_helmet(); prompts = []; nsha = [0, 0]
    for task in plan.get('icl_tasks', ['icl_trec_coarse', 'icl_trec_fine', 'icl_banking77', 'icl_clinic150']):
        c_ = mm[task][LENGTH_KEY[L]]; _, shots, _, _, _ = TASKS[task]
        args_h = SimpleNamespace(max_test_samples=plan.get('helmet_samples', 50), shots=shots, seed=42)
        tf = os.path.join(HELMET_DIR, c_['test_files']) if c_.get('test_files') else None
        df = os.path.join(HELMET_DIR, c_['demo_files']) if c_.get('demo_files') else None
        _r.seed(42); _map = _dsets.Dataset.map
        _dsets.Dataset.map = lambda self, *x, **kw: _map(self, *x, **{k: v for k, v in kw.items() if k != 'num_proc'})
        try:
            data = hdata.load_data(args_h, task + c_.get('name_postfix', ''), tf, df)
        finally:
            _dsets.Dataset.map = _map
        items = data['data']; gen = int(c_['generation_max_length']); rp = plan.get('helmet_rows', 50)
        if rp and len(items) > rp:
            bb = len(items) // rp; items = [items[k * bb + k % bb] for k in range(rp)]
        chk = {}
        if plan.get('check_dir') and os.path.exists(os.path.join(plan['check_dir'], f'{task}.jsonl')):
            chk = {r['i']: r['input_sha256'] for r in map(json.loads, open(os.path.join(plan['check_dir'], f'{task}.jsonl')))}
        for i, it in enumerate(items):
            s = dict(it); text = data['prompt_template'].format(**s); enc = tok([text], return_tensors='pt')
            if enc.input_ids.size(1) > L - gen:
                cut = enc.input_ids.size(1) - (L - gen); ctx = tok([s['context']], return_offsets_mapping=True)
                s['context'] = s['context'][:ctx['offset_mapping'][0][-cut][0]]; text = data['prompt_template'].format(**s)
            enc = tok([text], return_offsets_mapping=True); ids = enc['input_ids'][0]; off = enc['offset_mapping'][0]
            sha = hashlib.sha256(np.array([ids], dtype=np.int64).tobytes()).hexdigest()
            if i in chk:
                nsha[0] += 1; nsha[1] += chk[i] == sha
            ans = str(s['answer']); c0 = text.find(s['context']); ce = c0 + len(s['context'])
            c2t = np.full(len(text), -1, dtype=np.int64)
            for j, (s0, e0) in enumerate(off):
                if e0 > s0: c2t[s0:e0] = j
            tk = lambda cs, cE: {int(j) for j in c2t[cs:cE] if j >= 0}
            sp = dict(sl=set(), ol=set(), st=set(), ot=set(), qt=set()); start = c0; nd = [0, 0]
            for blk in s['context'].split('\n\n'):               # demonstrations: '<text>\nlabel: <n>' joined by blank lines
                k_ = blk.rfind('\nlabel: ')
                if k_ >= 0:
                    lab = blk[k_ + 8:].strip(); same = lab == ans; nd[same] += 1
                    sp['st' if same else 'ot'] |= tk(start, start + k_)
                    sp['sl' if same else 'ol'] |= tk(start + k_ + 8, start + len(blk))
                start += len(blk) + 2
            qs = text.find(s['question'], ce)
            if qs >= 0: sp['qt'] = tk(qs, qs + len(s['question']))
            y = tok(' ' + ans + '\n\n', add_special_tokens=False)['input_ids']
            prompts.append(dict(task=task, i=i, x=torch.tensor(ids), y=torch.tensor(y), nd=nd, ans=ans,
                                tix={k_: sorted(v_) for k_, v_ in sp.items()}))
    print(f"[icl] {len(prompts)} rows, prompt hashes match the benchmark rows {nsha[1]} / {nsha[0]}; demonstrations same / other label "
          f"{np.mean([p['nd'][1] for p in prompts]):.0f} / {np.mean([p['nd'][0] for p in prompts]):.0f}; tokens sl {np.mean([len(p['tix']['sl']) for p in prompts]):.0f} "
          f"ol {np.mean([len(p['tix']['ol']) for p in prompts]):.0f} st {np.mean([len(p['tix']['st']) for p in prompts]):.0f} ot {np.mean([len(p['tix']['ot']) for p in prompts]):.0f} "
          f"qt {np.mean([len(p['tix']['qt']) for p in prompts]):.0f}", flush=True)
    assert nsha[0] == 0 or nsha[1] == nsha[0], 'prompts differ from the benchmark rows'
    CATS = ('sl', 'ol', 'st', 'ot', 'qt')
    ST = dict(on=False, M=None, chk=0.0, idx=None)

    def record(mod, q, k, v, mask, outp, sc, prefill):
        l = mod.layer_idx
        if prefill:
            q = q[:, :, -1:]
        S, T = q.shape[2], k.shape[2]
        kk = k.repeat_interleave(q.shape[1] // k.shape[1], 1)
        s = (q[0].float() @ kk[0].float().transpose(-1, -2)) * sc            # (H, S, T)
        if not prefill:
            if mask is not None and mask.dim() == 4:
                allow = mask[0, 0, -S:, :T] > torch.finfo(mask.dtype).min / 2
            else:
                allow = torch.arange(T, device=q.device)[None] <= (T - S + torch.arange(S, device=q.device))[:, None]
            s = s.masked_fill(~allow[None], float('-inf'))
        p = s.softmax(-1)
        if ST['chk'] == 0.0 and not prefill:
            vv = v.repeat_interleave(q.shape[1] // v.shape[1], 1)[0].float(); o = (p @ vv).transpose(0, 1); r = outp[0].float()
            ST['chk'] = float((o - r).norm() / r.norm())
        m = torch.stack([p[:, :, ST['idx'][c]].sum(-1) if len(ST['idx'][c]) else torch.zeros_like(p[:, :, 0]) for c in CATS], -1)   # (H, S, 5)
        ST['M'].setdefault(l, []).append(m.transpose(0, 1).cpu())          # (S, H, 5)

    def patched(orig):
        def af(module, pkv):
            ip, f = orig(module, pkv)
            if not ST['on']:
                return ip, f
            def g(mod, q, k, v, mask, **kw):
                o, w = f(mod, q, k, v, mask, **kw)
                with torch.no_grad():
                    record(mod, q, k, v, mask, o, kw.get('scaling', mod.scaling), ip)
                return o, w
            return ip, g
        return af
    for M_ in (_lk, _qk) + ((_q3,) if _q3 else ()):
        M_.attention_forward = patched(M_.attention_forward)
    cand = torch.tensor(CAND)

    def one(model, pr):
        x, y = pr['x'], pr['y']; ST.update(on=True, M={}, idx={c: torch.tensor(pr['tix'][c], dtype=torch.long, device=model.device) for c in CATS})
        try:
            with torch.no_grad():
                try:
                    o = model(x[None].to(model.device), use_cache=True, logits_to_keep=1)
                except TypeError:
                    o = model(x[None].to(model.device), use_cache=True, num_logits_to_keep=1)
                pkv, Lg = o.past_key_values, [o.logits[0, -1:].float()]
                o = model(y[None, :-1].to(model.device), past_key_values=pkv, use_cache=True); Lg.append(o.logits[0].float())
                del pkv
        finally:
            ST['on'] = False
        lp = torch.cat(Lg, 0)[:len(y)].log_softmax(-1); yy = y.to(lp.device); g_ = lp.gather(1, yy[:, None])[:, 0]
        rows = dict(task=pr['task'], i=pr['i'], lp=g_.tolist(), rank=(lp > g_[:, None]).sum(-1).tolist(), top=lp.argmax(-1).tolist(),
                    cand=lp[:, cand.to(lp.device)].tolist())
        nl = len(ST['M']); M = torch.stack([torch.cat(ST['M'][l], 0) for l in range(nl)], 0)   # (layers, n_ans, H, 5)
        assert M.shape[1] == len(y), (M.shape, len(y))
        return rows, M[:, 1:len(y) - 1].mean(1).numpy(), M[:, 1].numpy()     # queries 1 .. n-2 predict the digits

    def cache_mode(model):
        model.config.kivi_config.residual_length = P['residual_length']; model.config.quant_kv_output = False; model.config.use_cache = True
    cf = ([dict(id='reference', arch=plan['reference'])] if a.shard == 0 and not os.path.exists(os.path.join(plan['out'], 'reference.npz')) else []) + todo
    for ci, c in enumerate(cf):
        model = ev.sample(c['arch']); cache_mode(model); ST['chk'] = 0.0; R, Md, M1 = [], [], []
        for pr in prompts:
            r_, md_, m1_ = one(model, pr); R.append(r_); Md.append(md_); M1.append(m1_)
        torch.cuda.empty_cache()
        f = os.path.join(plan['out'], c['id'].replace(':', '_') + '.npz')
        np.savez_compressed(f + '.tmp.npz', Md=np.stack(Md).astype(np.float32), M1=np.stack(M1).astype(np.float32), rows=json.dumps(R), id=c['id'],
                            cand=json.dumps(CAND), y=json.dumps([p['y'].tolist() for p in prompts]), nd=json.dumps([p['nd'] for p in prompts]),
                            ntix=json.dumps([{k_: len(v_) for k_, v_ in p['tix'].items()} for p in prompts]))
        os.replace(f + '.tmp.npz', f)
        Md_ = np.stack(Md); sl = Md_[..., 0] / np.maximum(Md_[..., 0] + Md_[..., 1], 1e-9)
        print(f"[icl] {ci + 1}/{len(cf)} {c['id']} gold label log-prob {np.mean([sum(r_['lp'][1:-1]) for r_ in R]):.3f}, all digits rank 0 "
              f"{np.mean([all(v == 0 for v in r_['rank'][1:-1]) for r_ in R]):.3f}, max-head same-label share of label mass {sl.max(-1).mean():.3f}, check {ST['chk']:.1e}", flush=True)
    print('[icl] done', flush=True)


def benchlayer(a):
    """WHERE DOES THE BENCHMARK DAMAGE SIT, AND DOES THE SEARCH TEXT SEE IT (PROJECT.md 11-18; central question: why the search loss stops
    tracking benchmarks between ours and the knapsack on Qwen3). Diagnostic only. Prompts as ansfid (benchmarks' own builds at 16K) plus
    plan['gov'] gov_report TEST documents (the search corpus, not the 16 search docs) in one chat turn with a generic summarize instruction.
    FP16 (reference) writes its greedy answer (<= gen_cap); every config is teacher-forced along it through its deployed cache (prefill,
    then 128-token chunks). Every decoder layer's output hidden state is compared with FP16's at three spans: ctx = 128 evenly spaced
    context positions, qt = the last 64 prompt positions (question / instruction), ans = the answer positions. Row per prompt and config:
    E[span][layer] = sum ||h - h_ref||^2 / sum ||h_ref||^2 (propagated, no teacher forcing of states), answer-token JSD (top-32), CE, flip."""
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    import torch
    from accelerate import Accelerator
    from evaluator import LlamaEvaluator
    from model.kv_rotation import enable_kv_rotation, self_test
    from utils.func import process_dtype
    from utils.longbench import _prepare_prompt
    from utils.data import load_longbench_split
    plan = json.load(open(a.plan)); P = plan['protocol']; CAP = plan.get('gen_cap', 64)
    os.makedirs(plan['out'], exist_ok=True)
    out = os.path.join(plan['out'], f'shard{a.shard}.jsonl')
    done = {json.loads(l)['id'] for l in open(out)} if os.path.exists(out) else set()
    todo = [c for c in plan['configs'][a.shard::a.n_shard] if c['id'] not in done]
    print(f'[benchlayer] {len(todo)} configs (shard {a.shard}/{a.n_shard})', flush=True)
    if not todo:
        return
    self_test(); enable_kv_rotation(parts='kv')
    config = json.load(open(a.config))[a.model_name]; acc = Accelerator(); mid = f'{a.model_path}/{a.model_name}'
    ev = LlamaEvaluator(
        config, accelerator=acc, device_map={'': 0}, model_id=mid,
        method={'w': ['awq_table'], 'kv': ['kivi', 'think']}, seqlen=P['seqlen'], min_seqlen=P['min_seqlen'], n_sample=P['n_sample'],
        datasets=[P['dataset']], dtype=process_dtype('bfloat16'), bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
        group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]},
        residual_length=P['residual_length'], attn_sink=P['attn_sink'], k_quant_scheme='channel', v_quant_scheme='token',
        loss_func=P['loss_func'], last_tokens=P['last_tokens'], awq_table=a.awq_table, doc_ids=P['doc_ids'])
    tok = ev.tokenizer; eos = ev.model.generation_config.eos_token_id; eos = list(eos) if isinstance(eos, (list, tuple)) else [eos]
    pad = tok.pad_token_id if tok.pad_token_id is not None else eos[0]
    spread = lambda n_all, n: sorted({int(round(k * (n_all - 1) / max(1, n - 1))) for k in range(n)}) if n_all > n else list(range(n_all))
    prompts = []                                    # (family, task, item key as the benchmark rows store it, input ids, gen, stop ids)
    fmt = json.load(open('utils/longbench_config/dataset2prompt.json')); mx = json.load(open('utils/longbench_config/dataset2maxlen.json'))
    for ds, n in plan['longbench'].items():
        D_ = load_longbench_split(ds)
        for j in spread(len(D_), n):
            x = D_[j]; s_ = _prepare_prompt(tok, x, plan['max_length'], fmt[ds], ds, a.model_name); bos = getattr(tok, 'bos_token', None)
            prompts.append(('LB', ds, x['_id'], tok(s_, return_tensors='pt', add_special_tokens=not (bos and s_.startswith(bos))).input_ids[0], min(CAP, mx[ds]), eos))
    if plan.get('helmet'):
        import random as _r
        import datasets as _dsets
        from types import SimpleNamespace
        from utils.helmet import load_helmet, TASKS, LENGTH_KEY, HELMET_DIR, _tokenize
        hdata, mm = load_helmet(); lk = LENGTH_KEY[int(plan['max_length'])]
        tk_h = tok
        if not getattr(tok, 'is_fast', False):
            from transformers import AutoTokenizer
            tk_h = AutoTokenizer.from_pretrained(tok.name_or_path, use_fast=True)
        nl = list({tk_h.convert_tokens_to_ids(t) for t in ('\n', 'Ċ', 'ĊĊ', '<0x0A>')} - {None, tk_h.unk_token_id})
        for task, n in plan['helmet'].items():
            cat, shots, stop_nl, _, _ = TASKS[task]; c = mm[task][lk]
            args_h = SimpleNamespace(max_test_samples=plan.get('helmet_samples', 50), shots=shots, seed=42)
            tf = os.path.join(HELMET_DIR, c['test_files']) if c.get('test_files') else None
            df = os.path.join(HELMET_DIR, c['demo_files']) if c.get('demo_files') else None
            _r.seed(42); _map = _dsets.Dataset.map
            _dsets.Dataset.map = lambda self, *x, **kw: _map(self, *x, **{k: v for k, v in kw.items() if k != 'num_proc'})
            try:
                data = hdata.load_data(args_h, task + c.get('name_postfix', ''), tf, df)
            finally:
                _dsets.Dataset.map = _map
            items = data['data']; gen = int(c['generation_max_length']); rp = plan.get('helmet_rows', 0)
            if rp and len(items) > rp:                  # the benchmark's own row selection (utils/helmet.py rows_per_task); key = row index i there
                bb = len(items) // rp; items = [items[k * bb + k % bb] for k in range(rp)]
            for j in spread(len(items), n):
                it = items[j]; enc = _tokenize(it, data, tk_h, int(plan['max_length']), gen)
                prompts.append(('HELMET', task, j, enc.input_ids[0], min(CAP, gen), eos + (nl if stop_nl else [])))
    if plan.get('longproc'):
        from utils.longgen import _load_longproc, LONGPROC_DIR
        for name, n in plan['longproc'].items():
            items, _ = _load_longproc(name, 0, LONGPROC_DIR)
            for j in range(min(n, len(items))):
                msg = [{'role': 'user', 'content': items[j]['input_prompt']}]
                s_ = tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                prompts.append(('LongProc', 'lp:' + name, j, tok(s_, return_tensors='pt').input_ids[0], plan.get('longproc_gen', 128), eos))
    if plan.get('custom'):                         # 11-19: self-generated decision states (selfq mode output): one prompt per line
        for x in map(json.loads, open(plan['custom'])):
            prompts.append(('SELF', x['task'], x['key'], torch.tensor(x['ids']), CAP, eos))
    if plan.get('gov'):
        from utils.longbench import build_chat
        from datasets import load_dataset
        gv = [d['document'] for d in load_dataset('launch/gov_report', 'plain_text', split='test').shuffle(seed=3)][:plan['gov']]
        for j, d in enumerate(gv):
            ids = tok(d, add_special_tokens=False).input_ids[:int(plan['max_length']) - 256]
            s_ = build_chat(tok, tok.decode(ids) + '\n\nSummarize the report above in one paragraph.', a.model_name); bos = getattr(tok, 'bos_token', None)
            prompts.append(('GOV', 'gov', j, tok(s_, return_tensors='pt', add_special_tokens=not (bos and s_.startswith(bos))).input_ids[0], CAP, eos))
    print(f'[benchlayer] {len(prompts)} prompts: ' + ', '.join(f'{f} {sum(p[0] == f for p in prompts)}' for f in ('LB', 'HELMET', 'LongProc', 'GOV')), flush=True)
    NQ, NC = 64, 128
    ST = dict(on=False, call=0, H={})

    def is_layer(mod):
        return type(mod).__name__.endswith('DecoderLayer')

    def post(mod, inp, outp):
        if not ST['on'] or not is_layer(mod):
            return
        h = (outp[0] if isinstance(outp, tuple) else outp)[0]; l = mod.self_attn.layer_idx
        if ST['pre']:
            n = h.shape[0]; ST['H'].setdefault(('ctx', l), []).append(h[ST['ci']].detach().float().cpu()); ST['H'].setdefault(('qt', l), []).append(h[n - NQ:].detach().float().cpu())
        else:
            ST['H'].setdefault(('ans', l), []).append(h.detach().float().cpu())

    def run(model, x, y):                           # log-probs of y after x and the per-layer states at the three spans
        n = len(x); ST.update(on=True, H={}, pre=True, ci=torch.linspace(0, max(n - NQ - 1, 0), NC).long())
        hk = torch.nn.modules.module.register_module_forward_hook(post)
        try:
            with torch.no_grad():
                try:
                    o = model(x[None].to(model.device), use_cache=True, logits_to_keep=1)
                except TypeError:
                    o = model(x[None].to(model.device), use_cache=True, num_logits_to_keep=1)
                ST['pre'] = False
                pkv, L, seq = o.past_key_values, [o.logits[0, -1:].float()], y.to(model.device)
                for s0 in range(0, len(y) - 1, 128):
                    o = model(seq[None, s0:min(s0 + 128, len(y) - 1)], past_key_values=pkv, use_cache=True)
                    pkv = o.past_key_values; L.append(o.logits[0].float())
                del pkv
        finally:
            hk.remove(); ST['on'] = False
        H = {k: torch.cat(v, 0) for k, v in ST['H'].items()}; ST['H'] = {}
        return torch.cat(L, 0)[:len(y)].log_softmax(-1), H

    def cache_mode(model):
        model.config.kivi_config.residual_length = P['residual_length']; model.config.quant_kv_output = False; model.config.use_cache = True
    rd = os.path.join(plan['out'], f'ref{a.shard}'); os.makedirs(rd, exist_ok=True); fl = os.path.join(rd, 'answers.json')
    if not os.path.exists(fl):                      # each shard keeps its own FP16 answers and states (no cross-shard dependency)
        model = ev.sample(plan['reference']); cache_mode(model); R0 = []
        for pi, (fam, task, key, x, gen, stop) in enumerate(prompts):
            with torch.inference_mode():
                o = model.generate(x[None].to(model.device), attention_mask=torch.ones_like(x[None]).to(model.device), max_new_tokens=gen,
                                   do_sample=False, num_beams=1, temperature=1.0, eos_token_id=stop, pad_token_id=pad)
            ref = o[0, len(x):].cpu()
            if len(ref) < 2:
                ref = torch.cat([ref, torch.tensor([eos[0]] * (2 - len(ref)))])
            l, H = run(model, x, ref); t = l.topk(32, -1)
            if not plan.get('no_states'):
                torch.save({k: v.half() for k, v in H.items()}, os.path.join(rd, f'{pi}.pt'))
            R0.append(dict(fam=fam, task=task, key=key, ref=ref.tolist(), top_ids=t.indices.cpu().tolist(), top_lp=[[round(v, 4) for v in u] for u in t.values.cpu().tolist()]))
        torch.cuda.empty_cache(); json.dump(R0, open(fl, 'w'))
    R0 = json.load(open(fl)); assert len(R0) == len(prompts) and all(r['task'] == p[1] and str(r['key']) == str(p[2]) for r, p in zip(R0, prompts))
    nl = None

    def rows(model):
        cache_mode(model); O = []
        for pi, ((fam, task, key, x, _, _), r) in enumerate(zip(prompts, R0)):
            ref = torch.tensor(r['ref']); l, H = run(model, x, ref); HR = None if plan.get('no_states') else torch.load(os.path.join(rd, f'{pi}.pt'))
            ti = torch.tensor(r['top_ids'], device=l.device); p = torch.tensor(r['top_lp'], device=l.device).exp()
            q = l.gather(1, ti).exp(); p = torch.cat([p, (1 - p.sum(1, keepdim=True)).clamp_min(1e-6)], 1); q = torch.cat([q, (1 - q.sum(1, keepdim=True)).clamp_min(1e-6)], 1); m_ = (p + q) / 2
            j = (.5 * (p * (p / m_).log()).sum(1) + .5 * (q * (q / m_).log()).sum(1))
            L_ = sorted({k[1] for k in H}); E = {}
            for sp in (() if HR is None else ('ctx', 'qt', 'ans')):
                E[sp] = [round(float((H[sp, k] - HR[sp, k].float()).pow(2).sum() / HR[sp, k].float().pow(2).sum().clamp_min(1e-12)), 7) for k in L_]
            O.append(dict(fam=fam, task=task, key=key, n=len(ref), jsd=round(float(j.mean()), 7), ce=round(float(-l[torch.arange(len(ref)), ref.to(l.device)].mean()), 6),
                          flip=round(float((l.argmax(-1).cpu() != ref).float().mean()), 4), E=E, jsd_t=[round(v, 5) for v in j.tolist()], p1=[round(v, 4) for v in p[:, 0].tolist()],
                          gap=[round(v, 4) for v in (l.max(-1).values - l[torch.arange(len(ref)), ref.to(l.device)]).tolist()],
                          mg=[round(v, 4) for v in (l[torch.arange(len(ref)), ref.to(l.device)] - l.scatter(1, ref.to(l.device)[:, None], float('-inf')).max(-1).values).tolist()[:8]]))
            del l, H, HR
        torch.cuda.empty_cache(); return O
    if not os.path.exists(os.path.join(plan['out'], f'floor{a.shard}.json')):
        F0 = rows(ev.sample(plan['reference'])); json.dump(F0, open(os.path.join(plan['out'], f'floor{a.shard}.json'), 'w'))
        mx = max([max(max(v) for v in r['E'].values()) for r in F0 if r['E']] or [0.])
        print(f"[benchlayer] floor (reference as config): JSD {np.mean([r['jsd'] for r in F0]):.2e}, max state error {mx:.2e}", flush=True)
    for ci, c in enumerate(todo):
        O = rows(ev.sample(c['arch']))
        open(out, 'a').write(json.dumps(dict(id=c['id'], rows=O)) + '\n')
        print(f"[benchlayer] {ci + 1}/{len(todo)} {c['id']} " + ', '.join(f"{f} JSD {np.mean([r['jsd'] for r in O if r['fam'] == f]):.4f} flip {np.mean([r['flip'] for r in O if r['fam'] == f]):.4f}" for f in ('LB', 'HELMET', 'GOV') if any(r['fam'] == f for r in O)), flush=True)
    print('[benchlayer] done', flush=True)


def selfq(a):
    """SELF-GENERATED DECISION STATES (PROJECT.md 11-19, P1). The reference (FP16) model reads a generic long document (gov_report
    TEST split, never the search documents) truncated to each plan length, writes ONE short question about a specific fact in it
    (greedy, <= 48 tokens), and the answer prompt (document + question, the model's chat template) is stored as token ids. Output:
    plan['out']/prompts.jsonl with task 'selfqa_<L>', for benchlayer's plan['custom']. Benchmark-agnostic: no benchmark data."""
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    import torch
    from accelerate import Accelerator
    from evaluator import LlamaEvaluator
    from model.kv_rotation import enable_kv_rotation, self_test
    from utils.func import process_dtype
    from utils.longbench import build_chat
    from datasets import load_dataset
    plan = json.load(open(a.plan)); P = plan['protocol']
    os.makedirs(plan['out'], exist_ok=True); fo = os.path.join(plan['out'], 'prompts.jsonl')
    self_test(); enable_kv_rotation(parts='kv')
    config = json.load(open(a.config))[a.model_name]; acc = Accelerator(); mid = f'{a.model_path}/{a.model_name}'
    ev = LlamaEvaluator(
        config, accelerator=acc, device_map={'': 0}, model_id=mid,
        method={'w': ['awq_table'], 'kv': ['kivi', 'think']}, seqlen=P['seqlen'], min_seqlen=P['min_seqlen'], n_sample=P['n_sample'],
        datasets=[P['dataset']], dtype=process_dtype('bfloat16'), bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
        group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]},
        residual_length=P['residual_length'], attn_sink=P['attn_sink'], k_quant_scheme='channel', v_quant_scheme='token',
        loss_func=P['loss_func'], last_tokens=P['last_tokens'], awq_table=a.awq_table, doc_ids=P['doc_ids'])
    tok = ev.tokenizer; model = ev.sample(plan['reference'])
    model.config.kivi_config.residual_length = P['residual_length']; model.config.quant_kv_output = False; model.config.use_cache = True
    eos = model.generation_config.eos_token_id; eos = list(eos) if isinstance(eos, (list, tuple)) else [eos]
    pad = tok.pad_token_id if tok.pad_token_id is not None else eos[0]
    if plan.get('corpus') == 'pg19':   # 11-20: PG19 test books (offline copy), long enough for 32K-128K
        docs = [x['context'] for x in map(json.loads, open('utils/longbench_data/pg19.jsonl'))]
        ASK0 = '\n\nAsk one short question about a specific fact stated in the text above. Output only the question.'
    else:
        docs = [d['document'] for d in load_dataset('launch/gov_report', 'plain_text', split='test').shuffle(seed=7)]
    ASK = '\n\nAsk one short question about a specific fact stated in the report above. Output only the question.'
    if plan.get('corpus') == 'pg19': ASK = ASK0
    ANS = '\n\nAnswer the question briefly using only the ' + ('text' if plan.get('corpus') == 'pg19' else 'report') + ' above.\nQuestion: '
    bos = getattr(tok, 'bos_token', None); n_done = 0
    types = plan.get('types', ['qa'])
    if plan.get('deep'):   # 11-20: evidence outside the last full-precision cache window, per related-work scan 3
        ASK = ASK.replace('a specific fact stated in the', 'a specific fact stated in the FIRST HALF of the')
    code_docs = [x['context'] for x in map(json.loads, open('utils/longbench_data/pystdlib.jsonl'))] if 'code' in types else []
    def enc(s_):
        return tok(s_, add_special_tokens=not (bos and s_.startswith(bos))).input_ids
    with open(fo, 'w') as f:
        for L in plan['lengths']:
            for ty in types:
                k = 0; src = code_docs if ty == 'code' else docs
                for j, d in enumerate(src):
                    if k >= plan['n_per_length']: break
                    ids = tok(d, add_special_tokens=False).input_ids
                    if len(ids) < L - 256: continue
                    body = tok.decode(ids[:L - 256])
                    if ty == 'qa':
                        q_s = build_chat(tok, body + ASK, a.model_name)
                        x = torch.tensor([enc(q_s)], device=model.device)
                        with torch.inference_mode():
                            o = model.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=48, do_sample=False, num_beams=1, eos_token_id=eos, pad_token_id=pad)
                        q = tok.decode(o[0, x.shape[1]:], skip_special_tokens=True).strip().split('\n')[0]
                        if not q.endswith('?') or len(q) < 10: continue
                        p_s = build_chat(tok, body + ANS + q, a.model_name)
                    elif ty == 'summ':
                        q = ''; p_s = build_chat(tok, body + '\n\nSummarize the text above in one sentence.', a.model_name)
                    else:
                        body = body[:body.rfind('\n') + 1] if '\n' in body else body
                        q = ''; p_s = build_chat(tok, body + '\n\nContinue the code above. Output only code.', a.model_name)
                    f.write(json.dumps(dict(task=f'{ty}_{plan.get("corpus", "gov")}_{L}', key=j, q=q, ids=enc(p_s))) + '\n'); k += 1; n_done += 1
                print(f'[selfq] length {L} type {ty}: {k}', flush=True)
    print(f'[selfq] done, {n_done} prompts -> {fo}', flush=True)


def ctxfid(a):
    """CONTEXT-CONTRIBUTION FIDELITY (rule: PROJECT.md 11-22 06:1x, METRIC C). Per config and document, on the 512 answer-span
    positions of the search protocol (prefill, then 128-token chunks through the deployed cache path), twice: on the full
    document (z_x) and on its last local_window + 512 tokens only (z_x^loc, same path). The far-context contribution of the
    config is z_x - z_x^loc; FP16's (the plan's reference, same two passes) is z_f - z_f^loc. C = mean over positions of
    JSD(softmax z_f, softmax(z_f + (z_x - z_x^loc) - (z_f - z_f^loc))) = JSD(z_f, z_x - z_x^loc + z_f^loc): FP16's output with
    only the config's error in what the far context adds. To first order, damage to local computation enters z_x and z_x^loc
    alike and cancels; damage to reading the far context (routing, cached K / V, what far positions wrote) remains.
    Also per document: J = JSD(z_f, z_x), Jloc = JSD(z_f^loc, z_x^loc), G = JSD(z_f, z_f^loc) (how much the far context moves
    FP16, reference only). The reference run twice gives the floor."""
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    import torch
    from accelerate import Accelerator
    from evaluator import LlamaEvaluator
    from model.kv_rotation import enable_kv_rotation, self_test
    from utils.func import process_dtype
    import utils.eval as _ue
    plan = json.load(open(a.plan)); P = plan['protocol']
    os.environ['KV_STRIDE_KEEP'] = '1'
    os.makedirs(plan['out'], exist_ok=True)
    out = os.path.join(plan['out'], f'shard{a.shard}.jsonl')
    done = {json.loads(l)['id'] for l in open(out)} if os.path.exists(out) else set()
    todo = [c for c in plan['configs'][a.shard::a.n_shard] if c['id'] not in done]
    print(f'[ctxfid] {len(todo)} configs (shard {a.shard}/{a.n_shard})', flush=True)
    if not todo:
        return
    self_test(); enable_kv_rotation(parts='kv')
    config = json.load(open(a.config))[a.model_name]; acc = Accelerator(); mid = f'{a.model_path}/{a.model_name}'
    ev = LlamaEvaluator(
        config, accelerator=acc, device_map={'': 0}, model_id=mid,
        method={'w': ['awq_table'], 'kv': ['kivi', 'think']}, seqlen=P['seqlen'], min_seqlen=P['min_seqlen'], n_sample=P['n_sample'],
        datasets=[P['dataset']], dtype=process_dtype('bfloat16'), bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
        group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]},
        residual_length=P['residual_length'], attn_sink=P['attn_sink'], k_quant_scheme='channel', v_quant_scheme='token',
        loss_func=P['loss_func'], last_tokens=P['last_tokens'], awq_table=a.awq_table, doc_ids=P['doc_ids'])
    _ue.KEEP_LAST_PREFILL = True
    ds, W, WL = P['dataset'], P['last_tokens'], int(plan.get('local_window', 1024))
    FULL = ev.train_loaders[ds]; docs = list(FULL); nd = len(docs)
    cut = lambda x: x[:, -(WL + W):] if torch.is_tensor(x) else x
    LOC = [tuple(cut(x) for x in b) for b in docs]
    print(f'[ctxfid] {nd} documents, full {docs[0][0].shape[1]} tokens, local {LOC[0][0].shape[1]} tokens', flush=True)

    def logits(arch, loader):
        ev.train_loaders[ds] = loader; _ue.LOGIT_CAPTURE = []; _ue.LABEL_CAPTURE = []; _ue.PER_SEQ = []
        try:
            with torch.no_grad():
                ev.eval(acc, arch, 'loss', loss_func=P['loss_func'], stride=P['stride'], prefill_prompt=P['prefill_prompt'], score=P.get('score', 'last'))
            Z = _ue.LOGIT_CAPTURE; LAB.append(_ue.LABEL_CAPTURE)
        finally:
            _ue.LOGIT_CAPTURE = None; _ue.LABEL_CAPTURE = None; _ue.PER_SEQ = None; ev.train_loaders[ds] = FULL
        assert len(Z) == nd and Z[0].shape[0] == W, (len(Z), Z[0].shape)
        return Z

    def jsd(lp, lq):             # rows of log-probabilities -> per-row JSD (log-space mixture)
        m = torch.logsumexp(torch.stack([lp, lq]), 0) - math.log(2.0)
        return 0.5 * ((lp.exp() * (lp - m)).sum(-1) + (lq.exp() * (lq - m)).sum(-1))

    def read(XF, XL):
        r = dict(J=[], Jloc=[], C=[], dCE=[], dCEloc=[])
        for d in range(nd):
            zf, zl = RF[d].cuda().float(), RL[d].cuda().float(); xf, xl = XF[d].cuda().float(), XL[d].cuda().float()
            ls = lambda z: torch.log_softmax(z, -1)
            r['J'].append(float(jsd(ls(zf), ls(xf)).mean())); r['Jloc'].append(float(jsd(ls(zl), ls(xl)).mean()))
            r['C'].append(float(jsd(ls(zf), ls(xf - xl + zl)).mean()))
            y = LAB[0][d].cuda(); assert torch.equal(y, LAB[1][d].cuda())   # full and local passes score the same targets
            ce = lambda z: float(-ls(z).gather(-1, y[:, None]).mean())        # 11-22 METRIC dCE: capability loss, not fidelity
            r['dCE'].append(ce(xf) - ce(zf)); r['dCEloc'].append(ce(xl) - ce(zl))
            del zf, zl, xf, xl
        torch.cuda.empty_cache(); return {k: [round(v, 8) for v in vs] for k, vs in r.items()}

    LAB = []
    ref = plan['reference']; RF = logits(ref, FULL); RL = logits(ref, LOC)
    G = []
    for d in range(nd):
        G.append(round(float(jsd(torch.log_softmax(RF[d].cuda().float(), -1), torch.log_softmax(RL[d].cuda().float(), -1)).mean()), 8))
    fl = os.path.join(plan['out'], f'reference_shard{a.shard}.json')
    if not os.path.exists(fl):
        LAB.clear(); F0 = read(logits(ref, FULL), logits(ref, LOC))
        print(f"[ctxfid] floor: reference twice, max J {max(F0['J']):.2e} Jloc {max(F0['Jloc']):.2e} C {max(F0['C']):.2e}; far-context gain G per doc " + ' '.join(f'{g:.3f}' for g in G), flush=True)
        assert max(max(F0['J']), max(F0['Jloc']), max(F0['C'])) <= 1e-4, 'the same weights through the same path disagree'
        json.dump(dict(G=G, **F0), open(fl, 'w'))
    for ci, c in enumerate(todo):
        LAB.clear(); R = read(logits(c['arch'], FULL), logits(c['arch'], LOC))
        open(out, 'a').write(json.dumps(dict(id=c['id'], G=G, **R)) + '\n')
        print(f"[ctxfid] {ci + 1}/{len(todo)} {c['id']} J {np.mean(R['J']):.5f} Jloc {np.mean(R['Jloc']):.5f} C {np.mean(R['C']):.5f} dCE {np.mean(R['dCE']):+.5f}", flush=True)
    print('[ctxfid] done', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--plan', required=True)
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--n_shard', type=int, default=1)
    p.add_argument('--awq_table', required=True)
    p.add_argument('--model_path', required=True)
    p.add_argument('--model_name', required=True)
    p.add_argument('--config', required=True)
    args_ = p.parse_args()
    pl_ = json.load(open(args_.plan))
    if os.environ.get('STAGE') and pl_.get('out'):   # 11-11: write on /local-data, the wrapper moves it to /home1 (utils/stage.py)
        from utils.stage import staged
        pl_['out'] = staged(pl_['out']); sp = os.path.join(os.environ['STAGE'], 'plan_' + os.path.basename(args_.plan))
        json.dump(pl_, open(sp, 'w')); args_.plan = sp
    (ctxfid if pl_.get('ctxfid') else selfq if pl_.get("selfq") else benchlayer if pl_.get("benchlayer") else gold if pl_.get("gold") else icl if pl_.get("icl") else copy if pl_.get("copy") else ansfid if pl_.get('ansfid') else onset if pl_.get('onset') else local if pl_.get('local') else fisher if pl_.get('fisher') else route if pl_.get('route') else lens if pl_.get('lens') else onp if pl_.get('onp') else wrl if pl_.get('wrl') else wr if pl_.get('wr') else jfix if pl_.get('jfix') else mech if pl_.get('mech') else main)(args_)
