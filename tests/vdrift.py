"""What do the ThinK-dropped channels carry at read time? (PROJECT.md 11-09 08:25; analysis inside the FP16 model, no search use)

ThinK picks the channels to drop at prefill from the LAST 32 prompt queries (model/KIVICache.py: V by ||softmax(q_tail K^T) V[:, c]||^2,
K by mean q_tail^2 * mean k^2). Pruning V channel c removes exactly channel c of every head output, so the damage at a read query is the
read-time output energy in the dropped set. This script measures, per layer, the share of read-time energy in the channels the tail
selection drops (k = 16 / 32 / 48 / 64), against the smallest achievable share (oracle: the k channels with least read energy) and
the tail's own share, on (a) the search documents (chat:gov_report, prefill then the 512 answer tokens teacher-forced) and (b) RULER
16K generations (seed 0, the 13 tasks, decode reads). K side: the same with read-time q^2 * mean k^2 in place of the tail's.

Usage: python tests/vdrift.py <model_path> <model_name> <plan json (protocol)> <out jsonl> [ruler nsample=25] [ruler length=16384]

11-09 18:1x: alternative V channel choices scored on the same reads (keys V{k}_<name>): 'all' = ThinK's score with 256 evenly spaced
prompt queries instead of the last 32; 'norm' = query-free value energy sum_j v_jc^2; 'acc' = value energy weighted by the attention mass
each cached token receives from those 256 queries (sum_q a_qj v_jc^2). Same budget k; the best possible choice stays V{k}_or."""
import json, os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

KS = (16, 32, 48, 64)
ST = {'cur': None, 'label': None, 'rows': [], 'nl': None}


def alt_scores(q, k, v, sc, nq=256):
    """alternative V selections, per KV head (n_kv, D): all-query ThinK score, query-free energy, attention-mass-weighted energy"""
    nh, nkv, D, T = q.shape[1], k.shape[1], q.shape[-1], q.shape[2]; g = nh // nkv
    idx = torch.linspace(0, T - 1, min(nq, T), device=q.device).long()
    qs = q[0][:, idx].float(); ke = k[0].float().repeat_interleave(g, 0); ve = v[0].float().repeat_interleave(g, 0)
    s_ = (qs @ ke.transpose(-1, -2)) * sc
    s_ = s_.masked_fill(torch.arange(T, device=q.device)[None, None] > idx[None, :, None], float('-inf'))   # causal: query i reads tokens <= i
    a = s_.softmax(-1)                                                   # (h, nq, T)
    sall = (a @ ve).pow(2).sum(1).view(nkv, g, D).mean(1)
    snorm = v[0].float().pow(2).sum(1)                                   # (n_kv, D)
    m = a.sum(1).view(nkv, g, T).mean(1)                                 # attention mass per cached token (n_kv, T)
    sacc = (m[..., None] * v[0].float().pow(2)).sum(1)
    return {'all': sall, 'norm': snorm, 'acc': sacc}


def tail_scores(q, k, v, sc):
    """ThinK's own selection scores from the last 32 queries (no mask, as in KIVICache), per KV head: V (n_kv, D), q^2 (n_kv, D), k^2."""
    nh, nkv, D = q.shape[1], k.shape[1], q.shape[-1]; g = nh // nkv
    qt = q[0, :, -32:].float(); kk = k[0].float(); vv = v[0].float()
    ke = kk.repeat_interleave(g, 0); ve = vv.repeat_interleave(g, 0)
    a = ((qt @ ke.transpose(-1, -2)) * sc).softmax(-1)
    av = (a @ ve).view(nkv, g, -1, D).mean(1)                       # (n_kv, 32, D), group mean as ThinK
    sv = av.pow(2).sum(1)
    qn = qt.pow(2).mean(1).view(nkv, g, D).mean(1); kn = kk.pow(2).mean(1)
    return sv, qn, kn


def finalize():
    c = ST['cur']
    if c is None or c['n'] == 0:
        ST['cur'] = None; return
    row = {'label': c['label'], 'T': c['T'], 'nread': c['n'] // ST['nl']}
    for side in ('V', 'K'):
        tail = torch.stack(c['tail' + side])                         # (L, n_kv, D)
        E = c['E' + side]                                            # (L, n_kv, D) read energy
        if side == 'K':
            E = E * torch.stack(c['kn'])
        tot = E.sum(-1); order = tail.argsort(-1)
        for k in KS:
            drop = order[..., :k]
            sh = (E.gather(-1, drop).sum(-1).sum(-1) / tot.sum(-1))
            orc = (E.sort(-1).values[..., :k].sum(-1).sum(-1) / tot.sum(-1))
            ts = (tail.gather(-1, drop).sum(-1).sum(-1) / tail.sum(-1).sum(-1))
            row[f'{side}{k}'] = [round(float(x), 6) for x in sh]
            row[f'{side}{k}_or'] = [round(float(x), 6) for x in orc]
            row[f'{side}{k}_tail'] = [round(float(x), 6) for x in ts]
            if side == 'V':
                for nm in ('all', 'norm', 'acc'):
                    dr = torch.stack(c['alt_' + nm]).argsort(-1)[..., :k]
                    row[f'V{k}_{nm}'] = [round(float(x), 6) for x in (E.gather(-1, dr).sum(-1).sum(-1) / tot.sum(-1))]
    ST['rows'].append(row); ST['cur'] = None


def patched(f):
    def g(mod, q, k, v, mask, *a, **kw):
        o, w = f(mod, q, k, v, mask, *a, **kw)
        l = mod.layer_idx; sc = kw.get('scaling', getattr(mod, 'scaling', q.shape[-1] ** -0.5))
        with torch.no_grad():
            if q.shape[2] == k.shape[2] and q.shape[2] >= 32:         # prefill: the selection
                if l == 0:
                    finalize()
                    nkv, D = k.shape[1], k.shape[-1]
                    ST['cur'] = {'label': ST['label'], 'T': int(k.shape[2]), 'n': 0, 'tailV': [], 'tailK': [], 'kn': [],
                                 'EV': torch.zeros(ST['nl'], nkv, D, device=q.device), 'EK': torch.zeros(ST['nl'], nkv, D, device=q.device)}
                sv, qn, kn = tail_scores(q, k, v, sc); c = ST['cur']
                c['tailV'].append(sv); c['tailK'].append(qn * kn); c['kn'].append(kn)
                for nm, sc_ in alt_scores(q, k, v, sc).items():
                    c.setdefault('alt_' + nm, []).append(sc_)
            elif k.shape[2] > q.shape[2] and ST['cur'] is not None:     # a read against the cache
                c = ST['cur']; nh, nkv, D = q.shape[1], k.shape[1], q.shape[-1]; gg = nh // nkv
                ob = o[0].float()                                         # (q, h, d)
                c['EV'][l] += ob.pow(2).sum(0).view(nkv, gg, D).sum(1)
                c['EK'][l] += q[0].float().pow(2).sum(1).view(nkv, gg, D).mean(1)
                c['n'] += 1
        return o, w
    g._vdrift = True
    return g


def main(model_path, model_name, plan_p, out, nsample=25, length=16384):
    from transformers import AutoModelForCausalLM
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS as T_
    from utils.data import get_loader, get_tokenizer
    from utils.ruler import eval_ruler
    P = json.load(open(plan_p))['protocol']; mid = f'{model_path}/{model_name}'
    model = AutoModelForCausalLM.from_pretrained(mid, torch_dtype=torch.bfloat16, device_map={'': 0}, attn_implementation='sdpa').eval()
    ST['nl'] = model.config.num_hidden_layers
    T_['sdpa'] = patched(T_['sdpa'])
    tok = get_tokenizer(mid)
    # (a) the search documents: prefill, then the answer window teacher-forced against the cache
    ld = get_loader(P['dataset'], model=mid, n_sample=P['n_sample'], train=True, seed=0, seqlen=P['seqlen'], min_seqlen=P['min_seqlen'],
                    answer_tokens=P['last_tokens'])
    W = int(P['last_tokens'])
    for i in P['doc_ids']:
        x = ld.dataset[i][0]
        x = (x if x.dim() == 2 else x[None]).to(model.device)
        ST['label'] = f'gov:{i}'
        with torch.no_grad():
            pkv = model(x[:, :-W], use_cache=True).past_key_values
            model(x[:, -W:], past_key_values=pkv, use_cache=True)
        finalize()
    print(f'[vdrift] {len(ST["rows"])} documents', flush=True)
    # (b) RULER generations, FP16, task by task (the label follows the sample count)
    tasks = ['niah_single_1', 'niah_single_2', 'niah_single_3', 'niah_multikey_1', 'niah_multikey_2', 'niah_multikey_3', 'niah_multivalue',
             'niah_multiquery', 'ruler_vt', 'ruler_cwe', 'ruler_fwe', 'ruler_qa_squad', 'ruler_qa_hotpot']
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
    for t in tasks:
        ST['label'] = f'ruler:{t}'
        r = eval_ruler(model, tokenizer=get_tokenizer(mid), model_id=mid, tasks=[t], yaml_path='utils/ruler_utils', length=[int(length)],
                       nsample=int(nsample), seed=0, gen_toks=128, result_path=f'{out}.ruler_{t}.json', per_example_path='', topk_logits=0)
        finalize()
        print(f'[vdrift] {t}: {r} ({len(ST["rows"])} rows)', flush=True)
        with open(out, 'w') as fo:
            for row in ST['rows']:
                fo.write(json.dumps(row) + '\n')


if __name__ == '__main__':
    main(*sys.argv[1:5], *[int(x) for x in sys.argv[5:7]])
