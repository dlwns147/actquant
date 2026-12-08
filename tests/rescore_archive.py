"""Re-measure a stage-1 archive under another loss (user, 2026-09-26: "why not smargin in the 1st
stage? just re-measure them"). The stage-1 searches ran on JSD (W axis) / margin (KV axis); stage 2
optimises smargin. Re-scoring the archive keeps the stage-1 COVERAGE (JSD found the full W range,
finding 87) while stage 2's building blocks get picked by the same objective it optimises.

Only the eps-band of the stored loss is re-measured (stage 2 draws its blocks from a 5 % band;
--eps_rel 0.10 leaves room for the ranking to change). Shard over single-GPU jobs, then --merge.

    python tests/rescore_archive.py --stats <iter_N.stats> --axis w|kv --loss_func smargin \
        --eps_rel 0.10 --shard 0 --n_shard 4 --out <dir>
    python tests/rescore_archive.py --merge --stats <iter_N.stats> --loss_func smargin --out <dir>
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def unique(stats):
    s = json.load(open(stats)); seen, U = set(), []
    for e in s['archive'] + s.get('candidates', []):
        k = json.dumps(e[0], sort_keys=True)
        if k not in seen:
            seen.add(k); U.append(e)
    return s, U


def band(U, eps_rel):
    j = np.array([e[1] for e in U]); c = np.array([e[2] for e in U])
    idx = np.lexsort((j, c)); b = np.inf; f = []
    for i in idx:
        if j[i] < b: f.append(i); b = j[i]
    f = np.array(f); o = np.argsort(c[f]); best = np.interp(c, c[f][o], j[f][o])
    return np.where(j <= best * (1 + eps_rel))[0].tolist()


def measure(a):
    import torch  # noqa: F401
    from accelerate import Accelerator
    from evaluator import LlamaEvaluator
    from model.kv_rotation import enable_kv_rotation, self_test
    from utils.func import process_dtype
    s, U = unique(a.stats); proto = dict(s['protocol'])
    if a.stride: proto['stride'] = a.stride
    if a.last_tokens: proto['last_tokens'] = a.last_tokens
    todo = band(U, a.eps_rel)[a.shard::a.n_shard]
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f'{a.loss_func}_shard{a.shard}.jsonl')
    done = {json.loads(l)['u'] for l in open(path)} if os.path.exists(path) else set()
    todo = [i for i in todo if i not in done]
    print(f'[rescore] {len(todo)} archs to measure (shard {a.shard}/{a.n_shard}, eps {a.eps_rel})', flush=True)
    if not todo:
        return
    self_test(); enable_kv_rotation(parts='kv')
    if a.rope_yarn:                         # 2026-10-27: YaRN beyond Qwen2.5's native 32K, as correlation.py --rope_yarn
        import utils.func as _uf
        _uf.ROPE_YARN = float(a.rope_yarn); print(f'[rope] YaRN factor {a.rope_yarn}', flush=True)
    config = json.load(open(a.config))[a.model_name]
    kv = a.axis in ('kv', 'joint')          # joint = W 2/3/4 x KV 2/3/4 + ThinK (anchor grid)
    wb = [2, 3, 4] if a.axis in ('w', 'joint') else [4]
    acc = Accelerator()
    ev = LlamaEvaluator(
        config, accelerator=acc, device_map={'': 0}, model_id=f'{a.model_path}/{a.model_name}',
        method={'w': ['awq_table'], 'kv': ['fp16'] if a.kv_fp16 else ['kivi', 'think'] if kv else ['kivi']},
        seqlen=a.seqlen or proto['seqlen'], min_seqlen=a.min_seqlen or proto['min_seqlen'],
        **({} if a.n_sample else {'n_sample': proto['n_sample']}),
        datasets=[a.dataset or proto['dataset']], dtype=process_dtype('bfloat16'),
        bits={'w': wb, 'k': [2, 3, 4] if kv else [4], 'v': [2, 3, 4] if kv else [4]},
        group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]] if kv else [[128]],
                    'v': [[32, 64, 128], [32, 64, 128], [128]] if kv else [[128]]},
        residual_length=proto['residual_length'], attn_sink=proto['attn_sink'],
        k_quant_scheme='channel', v_quant_scheme='token', loss_func=a.loss_func,
        last_tokens=proto['last_tokens'], awq_table=a.awq_table, doc_ids=a.doc_ids or None,
        **({'n_sample': a.n_sample} if a.n_sample else {}),
        dense_logits_device='cpu' if a.dense_cpu else None,
        route_fisher=a.route_fisher or None)   # 2026-11-10: S = sum_h F_h Ah_h as the value (stage 2 under S: seed + sets rescored)
    import utils.eval as _ue
    if a.keep_last_prefill: _ue.KEEP_LAST_PREFILL = True   # 2026-10-30: the 8K stage-1 protocol on 24 GB GPUs
    CD = None
    if a.component or a.resid:
        # 2026-10-18 (user: "find an attention / MLP-bits aware proxy, consider diverse aspects"): COMPONENT DAMAGE. Forward hooks on
        # every decoder layer's attention and MLP sublayer record their outputs at the SCORED positions (the stride-sized
        # chunks after the prefill) for a reference config (all weights 4-bit, all K/V 4-bit, no channel pruning: the most
        # precise point of the space, a stand-in for the FP model that the AWQ-table evaluator cannot run), then every config
        # gets, per layer, ||out - ref||^2 / ||ref||^2 summed over the scored tokens -> attention damage / MLP damage (32 x 2).
        # Same forward passes as the loss, so the cost is the comparison only (reference kept on the CPU in bf16).
        import torch
        lay = ev.model.model.layers; nlay = len(lay)
        CD = dict(mode=None, step=0, ref={}, err=None, nrm=None)
        def mk(li, kind):
            def hook(mod, inp, out):
                o = out[0] if isinstance(out, tuple) else out
                if o.shape[1] > proto['stride']: return          # the prefill call: not scored
                k_ = (CD['step'], li, kind)
                if CD['mode'] == 'ref': CD['ref'][k_] = o.detach().to('cpu', torch.bfloat16)
                elif CD['mode'] == 'cmp' and k_ in CD['ref']:
                    r_ = CD['ref'][k_].to(o.device, torch.float32); d_ = o.detach().float() - r_
                    j_ = 2 * li + (kind == 'mlp'); CD['err'][j_] += float((d_ ** 2).sum()); CD['nrm'][j_] += float((r_ ** 2).sum())
            return hook
        def step_hook(mod, inp, out): CD['step'] += 1           # one model forward = one step (deterministic order across configs)
        # --resid (2026-10-18): the sublayer outputs above mix the sublayer's own error with everything upstream (attention and
        # MLP damage correlate 0.97 on Llama). The RESIDUAL STREAM at three points per layer -- before attention (input of
        # input_layernorm), after attention (input of post_attention_layernorm), after the MLP (next layer's input / final norm)
        # -- gives per-sublayer INCREMENTS of the stream error: attn_inc[l] = e_mid[l] - e_pre[l], mlp_inc[l] = e_post[l] - e_mid[l].
        def mkr(li, kind):
            def hook(mod, inp, out):
                o = inp[0]
                if o.shape[1] > proto['stride']: return
                k_ = (CD['step'], li, kind)
                if CD['mode'] == 'ref': CD['ref'][k_] = o.detach().to('cpu', torch.bfloat16)
                elif CD['mode'] == 'cmp' and k_ in CD['ref']:
                    r_ = CD['ref'][k_].to(o.device, torch.float32); d_ = o.detach().float() - r_
                    j_ = 2 * nlay + (0 if kind == 'pre' else 1) * (nlay + 1) + li
                    CD['err'][j_] += float((d_ ** 2).sum()); CD['nrm'][j_] += float((r_ ** 2).sum())
            return hook
        H = [ev.model.model.register_forward_hook(step_hook)]
        for li, L_ in enumerate(lay):
            if a.component: H.append(L_.self_attn.register_forward_hook(mk(li, 'attn'))); H.append(L_.mlp.register_forward_hook(mk(li, 'mlp')))
            if a.resid: H.append(L_.input_layernorm.register_forward_hook(mkr(li, 'pre'))); H.append(L_.post_attention_layernorm.register_forward_hook(mkr(li, 'mid')))
        if a.resid: H.append(ev.model.model.norm.register_forward_hook(mkr(nlay, 'pre')))   # stream after the last MLP
        x0 = U[0][0]; ref = json.loads(json.dumps(x0))
        for nm_ in ref['q']['w']: ref['q']['w'][nm_] = [4] * len(ref['q']['w'][nm_])
        ref['q']['k'] = [[4, 128]] * len(ref['q']['k']); ref['q']['v'] = [[4, 128]] * len(ref['q']['v'])
        ref['p']['k'] = [0] * len(ref['p']['k']); ref['p']['v'] = [0] * len(ref['p']['v'])
        CD['mode'] = 'ref'; CD['step'] = 0
        ev.eval(acc, ref, 'loss', loss_func=a.loss_func, stride=proto['stride'], prefill_prompt=proto['prefill_prompt'], score=proto.get('score', 'last'))
        print(f'[rescore] component reference: {len(CD["ref"])} sublayer outputs kept', flush=True)
    with open(path, 'a') as f:
        for n, i in enumerate(todo):
            if a.per_doc: _ue.PER_SEQ = []                       # item responses for document selection (IRT)
            if a.per_tok: _ue.PER_TOK = []                       # per-token window record (utils.eval.PER_TOK)
            if CD is not None:
                CD['mode'] = 'cmp'; CD['step'] = 0; CD['err'] = np.zeros(2 * nlay + 2 * (nlay + 1)); CD['nrm'] = np.zeros(2 * nlay + 2 * (nlay + 1))
            m, _ = ev.eval(acc, U[i][0], 'loss', loss_func=a.loss_func, stride=proto['stride'],
                           prefill_prompt=proto['prefill_prompt'], score=proto.get('score', 'last'))
            y = float(list(m.values())[0])
            row = {'u': i, 'old': U[i][1], 'new': y, 'comp': U[i][2]}
            if CD is not None and a.component:
                row['damage_attn'] = (CD['err'][0:2 * nlay:2] / np.maximum(CD['nrm'][0:2 * nlay:2], 1e-12)).round(8).tolist()
                row['damage_mlp'] = (CD['err'][1:2 * nlay:2] / np.maximum(CD['nrm'][1:2 * nlay:2], 1e-12)).round(8).tolist()
            if CD is not None and a.resid:              # relative stream error at each point; increments per sublayer
                e_pre = CD['err'][2 * nlay:2 * nlay + nlay + 1] / np.maximum(CD['nrm'][2 * nlay:2 * nlay + nlay + 1], 1e-12)
                e_mid = CD['err'][2 * nlay + nlay + 1:2 * nlay + nlay + 1 + nlay] / np.maximum(CD['nrm'][2 * nlay + nlay + 1:2 * nlay + nlay + 1 + nlay], 1e-12)
                row['stream_pre'] = e_pre.round(8).tolist(); row['stream_mid'] = e_mid.round(8).tolist()
                row['inc_attn'] = (e_mid - e_pre[:nlay]).round(8).tolist(); row['inc_mlp'] = (e_pre[1:] - e_mid).round(8).tolist()
            if a.per_doc: row['per_doc'] = _ue.PER_SEQ; _ue.PER_SEQ = None
            if a.per_tok: row['per_tok'] = _ue.PER_TOK; _ue.PER_TOK = None
            f.write(json.dumps(row) + '\n'); f.flush()
            if n % 50 == 0:
                print(f'[rescore] {n + 1}/{len(todo)} u {i} comp {U[i][2]:.3f} old {U[i][1]:.4f} new {y:.4f}', flush=True)


def merge(a):
    """Write <out>/iter_<N>.stats: the re-measured archs with the NEW loss (same entry layout),
    protocol loss_func updated, plus results.txt so stage-2 launchers accept it. Written to
    --merge_out (default save/awq_table/rescored/<out basename>): the shard dir is created by the
    container (root-owned), the merge runs on the login node."""
    s, U = unique(a.stats)
    mo = a.merge_out or os.path.join('save/awq_table/rescored', os.path.basename(os.path.normpath(a.out)))
    os.makedirs(mo, exist_ok=True)
    rows = [json.loads(l) for f in glob.glob(os.path.join(a.out, f'{a.loss_func}_shard*.jsonl')) for l in open(f)]
    rows = {r['u']: r for r in rows}
    A = [[U[i][0], r['new'], *U[i][2:]] for i, r in rows.items()]
    proto = dict(s['protocol']); proto['loss_func'] = a.loss_func
    if a.route_fisher: proto['route_fisher'] = a.route_fisher   # 2026-11-10: values are S, not J
    # 2026-10-13: the values were measured under the overrides -> the merged archive's protocol says so (a search
    # seeded from it then evaluates new configs on the same documents)
    for k_, v_ in (('seqlen', a.seqlen), ('min_seqlen', a.min_seqlen), ('n_sample', a.n_sample), ('dataset', a.dataset),
                   ('stride', getattr(a, 'stride', 0)), ('last_tokens', getattr(a, 'last_tokens', 0))):
        if v_: proto[k_] = v_
    if a.doc_ids: proto['doc_ids'] = list(a.doc_ids)
    it = os.path.basename(a.stats)
    if it == 'grid.stats':            # anchor grid (tests/anchor_grid.py): post_search wants iter_<N>
        it = 'iter_0.stats'
    out = dict(archive=A, candidates=[], protocol=proto, iteration=s.get('iteration'),
               rescored_from=os.path.abspath(a.stats), rescore_eps_rel=a.eps_rel)
    json.dump(out, open(os.path.join(mo, it), 'w'))
    old = np.array([r['old'] for r in rows.values()]); new = np.array([r['new'] for r in rows.values()])
    c = np.array([r['comp'] for r in rows.values()])
    from scipy.stats import spearmanr
    msg = (f'rescored {len(A)} archs of {a.stats} under {a.loss_func}; spearman(old, new) '
           f'{spearmanr(old, new)[0]:.3f}; comp range {c.min():.3f}-{c.max():.3f}\nTotal time: n/a (rescore)\n')
    open(os.path.join(mo, 'results.txt'), 'w').write(msg); print(msg, '->', os.path.join(mo, it))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--stats', required=True)
    p.add_argument('--axis', choices=['w', 'kv', 'joint'], default='w')
    p.add_argument('--loss_func', default='smargin')
    p.add_argument('--eps_rel', type=float, default=0.10)
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--n_shard', type=int, default=1)
    p.add_argument('--out', required=True)
    p.add_argument('--merge', action='store_true')
    p.add_argument('--merge_out', default='')
    p.add_argument('--doc_ids', type=int, nargs='*', default=[], help='held-out documents (with --n_sample >= max id + 1)')
    p.add_argument('--n_sample', type=int, default=0)
    p.add_argument('--dense_cpu', action='store_true', help='park the teacher logits on the CPU (2026-10-29: 112 documents x 512 x vocab '
                   '= 14.7 GB does not fit next to the model on a 24 GB RTX3090)')
    p.add_argument('--per_doc', action='store_true', help='also store each document\'s own loss (IRT document selection)')
    p.add_argument('--per_tok', action='store_true', help='also store the per-token window record of every document '
                   '(utils.eval.PER_TOK: margin terms, flips, label NLL, copy distance)')
    p.add_argument('--seqlen', type=int, default=0, help='override the protocol document length (0 = the archive\'s)')
    p.add_argument('--min_seqlen', type=int, default=0, help='override the document-length floor: keep it at the protocol\'s '
                   '8192 with a shorter --seqlen to score the SAME documents truncated (gov_report keeps docs >= the floor, '
                   'then cuts them to seqlen)')
    p.add_argument('--dataset', default='', help='override the protocol corpus (e.g. chat:longbench:qmsum) to score other '
                   'document types for the document pool (2026-10-12)')
    p.add_argument('--stride', type=int, default=0, help='override the protocol stride (0 = the archive\'s; 2026-10-15 window test)')
    p.add_argument('--last_tokens', type=int, default=0, help='override the protocol scoring window (0 = the archive\'s)')
    p.add_argument('--component', action='store_true', help='also record attention / MLP sublayer damage per layer vs the all-4-bit '
                   'reference config at the scored positions (2026-10-18, attention / MLP-aware proxy panel)')
    p.add_argument('--resid', action='store_true', help='also record the residual-stream error before / after each attention and '
                   'MLP sublayer and their increments (vs the same all-4-bit reference)')
    p.add_argument('--rope_yarn', type=float, default=0.0, help='YaRN factor (Qwen2.5 beyond 32K: 2 at 64K, 4 at 128K)')
    p.add_argument('--kv_fp16', action='store_true', help='no KV quantisation (evaluator kv method fp16), as search.py --background '
                   'fp16 scores a weight-group search; with the frozen group\'s linears stored at 16 bits = the stage-1 FP16 background')
    p.add_argument('--keep_last_prefill', action='store_true', help='prefill keeps only its last logit (utils.eval.KEEP_LAST_PREFILL): '
                   'the 8K stage-1 protocol then fits a 24 GB GPU; same scored positions')
    p.add_argument('--route_fisher', default='', help='head-gate Fisher json: the value is the Fisher-weighted routing divergence S (utils/route_metric.py)')
    p.add_argument('--awq_table', default=None)
    p.add_argument('--model_path', default='/SSD/huggingface/meta-llama')
    p.add_argument('--model_name', default='Llama-3.1-8B-Instruct')
    p.add_argument('--config', default='config/llama.json')
    a = p.parse_args()
    merge(a) if a.merge else measure(a)
