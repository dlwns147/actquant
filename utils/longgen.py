"""Long-generation benchmarks (2026-11-04, user: Qwen3-8B, thinking mode, long-context generation benchmarks).

Two families, both scored per example with every generation persisted (as utils/ruler.py / utils/helmet.py do):
  reasoning  thinking-mode math: MATH-500, AIME 2024, AIME 2025 (utils/reasoning_data/, fetched by
             `python utils/fetch_offline_data.py --only reasoning`). The KV cache grows DURING decoding (traces of
             4K-32K tokens), the regime prefill benchmarks (RULER / HELMET) never exercise. Qwen3's recommended thinking
             sampling (temperature 0.6, top-p 0.95, top-k 20); k samples per problem through num_return_sequences, so a
             batch never holds two prompts: left padding would put pad tokens in the attention-sink slots and inside
             the K channel-quantization groups of the shorter rows. The sampler is seeded per problem, the same seed for
             every config (paired comparisons). Answer = the last \\boxed{} after </think>; a trace that never closes
             </think> within max_new_tokens scores 0 and is flagged `truncated`. Checked with math_verify (HF Math-Verify)
             when importable, else exact match on a normalized string (integers for AIME).
  longproc   LongProc (Ye et al., COLM 2025; long procedural generation, outputs ~0.5K / 2K / 8K tokens from long inputs):
             LongProc's own loader and evaluators from /NAS/SJ/LongProc, non-thinking chat (the procedure trace IS the
             output), greedy, generation caps as HELMET's LongProc add-on (1024 / 3072 / 10240).
Set names: 'math500', 'aime24', 'aime25', and 'lp:<longproc dataset>' (e.g. 'lp:path_traversal_2k').
  fid        DECODE FIDELITY (2026-11-05, a benchmark-agnostic search-metric candidate, PROJECT.md section 4): 'fid:gov_<C>k_<G>'
             = 16 gov_report test documents (seed 101 selection, >= C*1024 tokens), raw-text continuation of their first C*1024
             tokens, greedy, G new tokens. The FP16 run (stamp idx 0, or no reference yet) writes the reference continuation per
             document; every config reports per document the first position where its greedy continuation leaves the reference
             (FDP), the agreement over the G steps, and the cross-entropy of the reference continuation under the config with the
             cache grown in 128-token chunks (as decoding does) minus FP16's own. score = mean FDP / G (1 = never leaves it)."""
import hashlib
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REASONING_DIR = os.path.join(HERE, 'reasoning_data')
LONGPROC_DIR = '/NAS/SJ/LongProc'
MATH_SETS = ('math500', 'aime24', 'aime25')
DEFAULT_SETS = ('aime24', 'aime25', 'math500')
MATH_SUFFIX = '\nPlease reason step by step, and put your final answer within \\boxed{}.'   # Qwen3 model card's math prompt
THINK_SAMPLING = dict(do_sample=True, temperature=0.6, top_p=0.95, top_k=20)
LP_GEN = {'0.5k': 1024, '2k': 3072, '8k': 10240}


def last_boxed(text):
    """content of the last \\boxed{...} (balanced braces), or None"""
    i = text.rfind('\\boxed')
    if i < 0:
        return None
    j = text.find('{', i)
    if j < 0:
        return None
    d = 0
    for k in range(j, len(text)):
        d += {'{': 1, '}': -1}.get(text[k], 0)
        if d == 0:
            return text[j + 1:k]
    return None


def _norm(s):
    s = s.strip().strip('$').replace('\\left', '').replace('\\right', '').replace('\\dfrac', '\\frac').replace('\\tfrac', '\\frac')
    s = re.sub(r'\\text\{\s*([^}]*)\}', r'\1', s).replace('^\\circ', '').replace('^{\\circ}', '').replace('\\%', '').replace('\\!', '')
    s = re.sub(r'\s+', '', s).rstrip('.')
    return s


def check_math(pred, ref):
    if pred is None:
        return False
    try:
        from math_verify import parse, verify
        return bool(verify(parse(f'${ref}$'), parse(f'\\boxed{{{pred}}}')))
    except ImportError:
        pass
    except Exception:                                        # noqa: BLE001  (a parse failure falls back to string match)
        pass
    a, b = _norm(pred), _norm(ref)
    if a == b:
        return True
    try:
        return float(a) == float(b)
    except ValueError:
        return False


FID_DIR = os.path.join(HERE, 'fid_ref')


def _fid(model, tokenizer, name, save_path, stamp):
    import torch
    from datasets import load_dataset
    _, spec = name.split(':', 1); corpus, ck, gen = spec.split('_'); C = int(ck.rstrip('k')) * 1024; G = int(gen)
    assert corpus == 'gov', name
    os.makedirs(FID_DIR, exist_ok=True)
    mname = os.path.basename(str(getattr(tokenizer, 'name_or_path', 'model')).rstrip('/'))
    ref_f = os.path.join(FID_DIR, f'{mname}_{spec}.json')
    docs = load_dataset('launch/gov_report', 'plain_text', split='test').shuffle(seed=101)
    ctx = []
    for d in docs:
        ids = tokenizer(d['document'], return_tensors='pt').input_ids[0]
        if len(ids) >= C:
            ctx.append(ids[:C])
        if len(ctx) == 16:
            break
    eos = model.generation_config.eos_token_id
    eos = list(eos) if isinstance(eos, (list, tuple)) else [eos]
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos[0]

    def greedy(x):
        with torch.no_grad():
            out = model.generate(x[None].to(model.device), max_new_tokens=G, min_new_tokens=G, do_sample=False, num_beams=1,
                                 eos_token_id=eos, pad_token_id=pad)
        return out[0, len(x):].cpu()

    def ce(x, y):                                  # CE of y after x, the cache grown in 128-token chunks (decode-like)
        with torch.no_grad():
            o = model(x[None].to(model.device), use_cache=True)
            pkv, L, seq = o.past_key_values, [o.logits[0, -1:].float()], y.to(model.device)
            for s0 in range(0, len(y) - 1, 128):
                o = model(seq[None, s0:s0 + 128], past_key_values=pkv, use_cache=True)
                pkv = o.past_key_values; L.append(o.logits[0].float())
            lg = torch.cat(L, 0)[:len(y)]
            return float(torch.nn.functional.cross_entropy(lg, seq, reduction='mean'))

    is_ref = (stamp or {}).get('idx') in (0, '0') or not os.path.exists(ref_f)
    if is_ref:
        R = [dict(ref=greedy(x).tolist()) for x in ctx]
        for r, x in zip(R, ctx):
            r['ce_fp16'] = ce(x, torch.tensor(r['ref']))
        json.dump(dict(C=C, G=G, docs=R), open(ref_f, 'w'))
    R = json.load(open(ref_f))['docs']
    rows = []
    for i, (x, r) in enumerate(zip(ctx, R)):
        ref = torch.tensor(r['ref']); g = greedy(x); n = min(len(g), len(ref))
        diff = (g[:n] != ref[:n]).nonzero(); fdp = int(diff[0]) if len(diff) else n
        rows.append({**(stamp or {}), 'set': name, 'i': i, 'fdp': fdp, 'agree': float((g[:n] == ref[:n]).float().mean()),
                     'ce': ce(x, ref), 'ce_fp16': r['ce_fp16'], 'is_ref': is_ref, 'score': fdp / G})
    return rows


ANS_INSTR = ('Summarize the document above.', 'List the organizations, people and numbers named in the document above, in the order they appear.',
             'Quote the first sentence of each section of the document above.')


def _ans(model, tokenizer, name, save_path, stamp):
    """ANSWER-TOKEN FIDELITY (11-06, PROJECT.md section 6): 'ans:gov_<C>k_<G>'. The search loss averages over running-prose tokens; RULER's answer tokens price the cache axes
    far below it. Benchmark-free twin: the first C tokens of a report + a generic instruction; FP16's greedy answer (<= G tokens, idx 0 writes the reference with its top-32 per token);
    every config is teacher-forced along that answer, cache grown in 128-token chunks as in _fid. Row: JSD to FP16 per answer token (top-32 + rest), CE of FP16's token."""
    import torch
    from datasets import load_dataset
    _, spec = name.split(':', 1); corpus, ck, gen = spec.split('_'); C = int(ck.rstrip('k')) * 1024; G = int(gen)
    assert corpus == 'gov', name
    os.makedirs(FID_DIR, exist_ok=True)
    mname = os.path.basename(str(getattr(tokenizer, 'name_or_path', 'model')).rstrip('/'))
    ref_f = os.path.join(FID_DIR, f'{mname}_ans_{spec}.json')
    docs = load_dataset('launch/gov_report', 'plain_text', split='test').shuffle(seed=101)
    ctx = []
    for d in docs:
        ids = tokenizer(d['document'], return_tensors='pt').input_ids[0]
        if len(ids) >= C:
            msg = [{'role': 'user', 'content': tokenizer.decode(ids[:C], skip_special_tokens=True) + '\n\n' + ANS_INSTR[len(ctx) % len(ANS_INSTR)]}]
            ctx.append(tokenizer(tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False), return_tensors='pt', add_special_tokens=False).input_ids[0])
        if len(ctx) == 16:
            break
    eos = model.generation_config.eos_token_id
    eos = list(eos) if isinstance(eos, (list, tuple)) else [eos]
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos[0]

    def lg(x, y):                                  # logits of y's tokens after x, the cache grown in 128-token chunks (decode-like)
        with torch.no_grad():
            o = model(x[None].to(model.device), use_cache=True)
            pkv, L, seq = o.past_key_values, [o.logits[0, -1:].float()], y.to(model.device)
            for s0 in range(0, len(y) - 1, 128):
                o = model(seq[None, s0:s0 + 128], past_key_values=pkv, use_cache=True)
                pkv = o.past_key_values; L.append(o.logits[0].float())
            return torch.cat(L, 0)[:len(y)].log_softmax(-1)

    is_ref = (stamp or {}).get('idx') in (0, '0') or not os.path.exists(ref_f)
    if is_ref:
        R = []
        for x in ctx:
            with torch.no_grad():
                out = model.generate(x[None].to(model.device), max_new_tokens=G, do_sample=False, num_beams=1, eos_token_id=eos, pad_token_id=pad)
            ref = out[0, len(x):].cpu(); t = lg(x, ref).topk(32, -1)
            R.append(dict(ref=ref.tolist(), top_ids=t.indices.tolist(), top_lp=[[round(v, 4) for v in u] for u in t.values.tolist()]))
        json.dump(dict(C=C, G=G, docs=R), open(ref_f, 'w'))
    R = json.load(open(ref_f))['docs']
    rows = []
    for i, (x, r) in enumerate(zip(ctx, R)):
        ref = torch.tensor(r['ref']); l = lg(x, ref); ti = torch.tensor(r['top_ids'], device=l.device); p = torch.tensor(r['top_lp'], device=l.device).exp()
        q = l.gather(1, ti).exp(); p = torch.cat([p, (1 - p.sum(1, keepdim=True)).clamp_min(1e-6)], 1); q = torch.cat([q, (1 - q.sum(1, keepdim=True)).clamp_min(1e-6)], 1); m_ = (p + q) / 2
        j = (.5 * (p * (p / m_).log()).sum(1) + .5 * (q * (q / m_).log()).sum(1))
        rows.append({**(stamp or {}), 'set': name, 'i': i, 'instr': i % len(ANS_INSTR), 'n': len(ref), 'jsd': float(j.mean()), 'jsd_t': [round(v, 5) for v in j.tolist()],
                     'ce': float(-l[torch.arange(len(ref)), ref.to(l.device)].mean()), 'is_ref': is_ref, 'score': float(j.mean())})
    return rows


def _load_math(name, n):
    rows = [json.loads(l) for l in open(os.path.join(REASONING_DIR, f'{name}.jsonl'))]
    return rows[:n] if n else rows


def _load_longproc(dataset, n, longproc_dir):
    if longproc_dir not in sys.path:
        sys.path.insert(0, longproc_dir)
    from longproc.longproc_data import load_longproc_data
    data, eval_func = load_longproc_data(dataset, os.path.join(longproc_dir, 'data'))
    return (data[:n] if n else data), eval_func


def pred_longgen(model, tokenizer, save_path, sets=None, max_new_tokens=32768, n_per_set=0, k=1, seed=0, stamp=None,
                 longproc_dir=LONGPROC_DIR, start=0):
    """Generate + score every set. Writes <save_path>/<set>.jsonl (one row per sample: score, extracted answer,
    reference, generated / thinking tokens, truncated, the full output, input_sha256) and <save_path>/result.json.
    Returns {set: score (%), '<set>_trunc': % truncated, '<set>_gen_tokens': mean generated tokens}.
    start / n_per_set select items [start, start + n) (a shard; its file is <set>_s<start>_n<n>.jsonl)."""
    import torch
    from tqdm import tqdm
    os.makedirs(save_path, exist_ok=True)
    eos = model.generation_config.eos_token_id
    eos = list(eos) if isinstance(eos, (list, tuple)) else [eos]
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos[0]
    think_end = tokenizer.convert_tokens_to_ids('</think>')
    scores = {}
    for name in (sets or DEFAULT_SETS):
        if name.startswith('ans:'):
            rows = _ans(model, tokenizer, name, save_path, stamp)
            with open(os.path.join(save_path, name.replace(':', '_') + '.jsonl'), 'w') as f:
                for r in rows:
                    f.write(json.dumps(r) + '\n')
            scores[name] = round(float(np.mean([r['jsd'] for r in rows])), 6)
            scores[f'{name}_ce'] = round(float(np.mean([r['ce'] for r in rows])), 5)
            print(f"[longgen] {name}: JSD {scores[name]:.5f}, CE {scores[f'{name}_ce']:.4f}, answer tokens {np.mean([r['n'] for r in rows]):.0f}", flush=True)
            continue
        if name.startswith('fid:'):
            rows = _fid(model, tokenizer, name, save_path, stamp)
            with open(os.path.join(save_path, name.replace(':', '_') + '.jsonl'), 'w') as f:
                for r in rows:
                    f.write(json.dumps(r) + '\n')
            scores[name] = round(100 * float(np.mean([r['score'] for r in rows])), 2)
            scores[f'{name}_dce'] = round(float(np.mean([r['ce'] - r['ce_fp16'] for r in rows])), 5)
            scores[f'{name}_agree'] = round(100 * float(np.mean([r['agree'] for r in rows])), 2)
            print(f"[longgen] {name}: FDP / G {scores[name]:.2f} %, dCE {scores[f'{name}_dce']:.4f}, agreement {scores[f'{name}_agree']:.1f} %", flush=True)
            continue
        if name.split(':')[0] in ('lbv2', 'scbkv', 'scbmc', 'lgb'):   # 11-21: LongBench v2 / SCBench / LongGenBench (utils/longgen3.py)
            from utils import longgen3 as L3
            its = L3.items(name, tokenizer); its = its[start:start + n_per_set if n_per_set else None]
            think, cap = L3.gen_cfg(name, getattr(model.config, '_name_or_path', '') + str(type(model)))
            rows, vals = [], []
            for i, it in tqdm(list(enumerate(its)), desc=f'longgen {name}'):
                msgs, outs, n_gen, trunc, n_in_tot = [], [], 0, False, 0
                for t_i, turn in enumerate(it['turns']):
                    msgs.append({'role': 'user', 'content': turn})
                    try:
                        prompt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=think)
                    except TypeError:
                        prompt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                    enc = tokenizer(prompt, return_tensors='pt', add_special_tokens=False).to(model.device)
                    n_in = enc.input_ids.size(1); n_in_tot = max(n_in_tot, n_in)
                    torch.manual_seed(seed * 1000003 + i * 101 + t_i)
                    kw = dict(THINK_SAMPLING) if think else dict(do_sample=False, num_beams=1, temperature=1.0)
                    with torch.no_grad():
                        out = model.generate(**enc, max_new_tokens=cap, eos_token_id=eos, pad_token_id=pad, **kw)
                    toks = out[0, n_in:].tolist(); e = next((p_ for p_, tk in enumerate(toks) if tk in eos), None)
                    trunc = trunc or e is None; toks = toks[:e] if e is not None else toks; n_gen += len(toks)
                    text = tokenizer.decode(toks, skip_special_tokens=True); outs.append(text)
                    msgs.append({'role': 'assistant', 'content': text.split('</think>')[-1].strip()})
                v, hits = L3.score(it, outs); vals.append(v)
                rows.append({**(stamp or {}), 'set': name, 'i': start + i, 'id': it['id'], 'score': v, 'hits': hits, 'refs': it['refs'],
                             'context_tokens': n_in_tot, 'generated_tokens': n_gen, 'truncated': trunc, 'turns': len(it['turns']),
                             'input_sha256': hashlib.sha256(it['turns'][0].encode()).hexdigest(), 'output': [o[-4000:] for o in outs]})
            fn = name.replace(':', '_') + (f'_s{start}_n{n_per_set}' if start or n_per_set else '')
            with open(os.path.join(save_path, f'{fn}.jsonl'), 'w') as f:
                for r in rows:
                    f.write(json.dumps(r, default=str) + '\n')
            scores[name] = round(100 * float(np.mean(vals)), 2)
            scores[f'{name}_trunc'] = round(100 * float(np.mean([r['truncated'] for r in rows])), 2)
            scores[f'{name}_gen_tokens'] = round(float(np.mean([r['generated_tokens'] for r in rows])), 1)
            print(f"[longgen] {name}: {scores[name]:.2f} (n={len(vals)}, truncated {scores[f'{name}_trunc']:.1f} %, mean generated {scores[f'{name}_gen_tokens']:.0f} tokens, context {np.mean([r['context_tokens'] for r in rows]):.0f})", flush=True)
            continue
        lp = name.startswith('lp:')
        if lp:
            items, eval_func = _load_longproc(name[3:], 0, longproc_dir)
            gen = int(os.environ.get('LONGGEN_LP_CAP', 0)) or LP_GEN[name.rsplit('_', 1)[-1]]   # 11-20: override for the long-gen protocol (FP16 must terminate)
        else:
            items, gen = _load_math(name, 0), int(max_new_tokens)
        items = list(enumerate(items))[start:start + n_per_set if n_per_set else None]
        rows, vals = [], []
        for i, it in tqdm(items, desc=f'longgen {name}'):
            msg = [{'role': 'user', 'content': it['input_prompt'] if lp else it['problem'] + MATH_SUFFIX}]
            prompt = tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=not lp)
            enc = tokenizer(prompt, return_tensors='pt').to(model.device)
            n_in = enc.input_ids.size(1)
            torch.manual_seed(seed * 1000003 + i)
            kw = dict(do_sample=False, num_beams=1, temperature=1.0) if lp else dict(THINK_SAMPLING, num_return_sequences=k)
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=gen, eos_token_id=eos, pad_token_id=pad, **kw)
            sha = hashlib.sha256(enc.input_ids.cpu().numpy().tobytes()).hexdigest()
            for j in range(out.size(0)):
                toks = out[j, n_in:].tolist()
                e = next((p for p, t in enumerate(toks) if t in eos), None)   # rows that stop early are padded to the
                ended = e is not None                                         # batch length (Qwen3's pad is an eos id)
                toks = toks[:e + 1] if ended else toks
                g = out[j, n_in:n_in + len(toks)]; n_gen = len(toks)
                text = tokenizer.decode(g, skip_special_tokens=True)
                r = {**(stamp or {}), 'set': name, 'i': i, 'sample': j, 'context_tokens': n_in, 'generated_tokens': n_gen,
                     'truncated': not ended, 'input_sha256': sha}
                if lp:
                    mets, others = eval_func(text, it)
                    v = float(list(mets.values())[0]) if not isinstance(mets, (int, float)) else float(mets)
                    r.update(score=v, partial=float(mets.get('partial_accuracy', mets.get('f1', v))) if isinstance(mets, dict) else v,
                             metrics={a: float(b) for a, b in mets.items()} if isinstance(mets, dict) else None,
                             info=str(others)[:2000], output=text)
                else:
                    has_think = think_end is not None and tokenizer.convert_ids_to_tokens(think_end) == '</think>'   # 11-21: Llama has no thinking; its whole output is the answer
                    closed = (think_end in toks) if has_think else True
                    tail = (tokenizer.decode(g[toks.index(think_end) + 1:], skip_special_tokens=True) if has_think else text) if closed else ''
                    pred = last_boxed(tail) if closed else None
                    v = float(check_math(pred, it['answer']))
                    r.update(id=it['id'], score=v, pred=pred, reference=it['answer'], think_closed=closed,
                             think_tokens=toks.index(think_end) if closed else n_gen, output=text)
                vals.append(v); rows.append(r)
        fn = name.replace(':', '_') + (f'_s{start}_n{n_per_set}' if start or n_per_set else '')
        with open(os.path.join(save_path, f'{fn}.jsonl'), 'w') as f:
            for r in rows:
                f.write(json.dumps(r, default=str) + '\n')
        scores[name] = round(100 * float(np.mean(vals)), 2)
        scores[f'{name}_trunc'] = round(100 * float(np.mean([r['truncated'] for r in rows])), 2)
        scores[f'{name}_gen_tokens'] = round(float(np.mean([r['generated_tokens'] for r in rows])), 1)
        if lp:
            scores[f'{name}_partial'] = round(100 * float(np.mean([r['partial'] for r in rows])), 2)
        print(f"[longgen] {name}: {scores[name]:.2f} (n={len(vals)}, truncated {scores[f'{name}_trunc']:.1f} %, "
              f"mean generated {scores[f'{name}_gen_tokens']:.0f} tokens)", flush=True)
    json.dump(scores, open(os.path.join(save_path, 'result.json'), 'w'), indent=1)
    return scores
