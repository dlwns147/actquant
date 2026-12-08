"""Three long-context / long-generation benchmarks for the long-generation protocol (2026-11-21, user: "you can test three benchmarks").
Data: /SSD/longgen_data (downloaded on the login node from the HF Hub: THUDM/LongBench-v2 data.json, microsoft/SCBench
data/scbench_{kv,choice_eng}.jsonl, openai/gsm8k main/test parquet).

Set names (L = context length in tokens, e.g. 16384):
  lbv2:<L>        LongBench v2 (Bai et al. 2024), the 'short' length split (180 items), context middle-truncated to L - 1024 tokens,
                  the official 0-shot prompt; the model reasons (Qwen3: thinking mode, sampled as THINK_SAMPLING; Llama: greedy)
                  and must end with "The correct answer is (X)". Score = extracted letter == answer (chance 25 %).
  scbkv:<L>       SCBench retr.kv (Li et al. 2024, KV-cache-centric, multi-turn on one shared context): the JSON key-value
                  context rebuilt from every asked key + as many of the original distractor entries (original order) as fit L - 1024 tokens; the turns are
                  asked in sequence in one chat (earlier turns and the model's own answers stay in the conversation); greedy,
                  non-thinking, 64 new tokens per turn. Score = the value string appears in the answer.
  scbmc:<L>       SCBench En.MultiChoice: novel context middle-truncated to L - 1024 tokens, 4 options lettered (A)-(D),
                  multi-turn as above, greedy, non-thinking, 32 new tokens. Score = first letter A-D in the answer == the
                  answer option's letter.
  lgb:<K>         LongGenBench (Liu et al., EMNLP Findings 2024): K GSM8K test questions in ONE prompt, the model answers all of
                  them in order in one long output (non-thinking, greedy, cap 16384). Score = fraction of the K answers correct
                  (segment 'Answer i:' ... 'The answer is N'). Prompts are built from a fixed permutation (seed 0) of the test set.
"""
import json
import os
import re

import numpy as np

DATA = os.environ.get('LONGGEN3_DATA', '/SSD/longgen_data')
LBV2_TMPL = ('Please read the following text and answer the question below.\n\n<text>\n{context}\n</text>\n\n'
             'What is the correct answer to this question: {question}\nChoices:\n(A) {A}\n(B) {B}\n(C) {C}\n(D) {D}\n\n'
             'Format your response as follows: "The correct answer is (insert answer here)".')


def _mid_trunc(tok, text, budget):
    ids = tok(text, add_special_tokens=False).input_ids
    if len(ids) <= budget:
        return text
    h = budget // 2
    return tok.decode(ids[:h], skip_special_tokens=True) + tok.decode(ids[-(budget - h):], skip_special_tokens=True)


def items(name, tok):
    """-> list of dicts: {'id', 'turns': [prompt text per turn] (first turn holds the context), 'refs': [...], 'kind'}"""
    kind, arg = name.split(':')
    if kind == 'lbv2':
        L = int(arg); D = [x for x in json.load(open(os.path.join(DATA, 'data.json'))) if x['length'] == 'short']
        out = []
        for x in D:
            ctx = _mid_trunc(tok, x['context'], L - 1024)
            out.append(dict(id=x['_id'], kind=kind, refs=[x['answer']], turns=[LBV2_TMPL.format(context=ctx, question=x['question'],
                            A=x['choice_A'], B=x['choice_B'], C=x['choice_C'], D=x['choice_D'])]))
        return out
    if kind in ('scbkv', 'scbmc'):
        L = int(arg); f = 'scbench_kv.jsonl' if kind == 'scbkv' else 'scbench_choice_eng.jsonl'
        out = []
        for x in map(json.loads, open(os.path.join(DATA, 'data', f))):
            T = x['multi_turns']
            if kind == 'scbkv':
                head, body = x['context'].split('\n', 1)
                kv = json.loads(body); keys = list(kv)
                need = {re.search(r'Key: "([^"]+)"', t['input']).group(1) for t in T if re.search(r'Key: "([^"]+)"', t['input'])}
                others = [k for k in keys if k not in need]
                def sel(n):                                      # every asked key + the first n distractors, in original order
                    ch = need | set(others[:n]); return [k for k in keys if k in ch]
                lo, hi = 0, len(others)
                while lo < hi:                                   # most distractors whose serialization fits L - 1024 tokens
                    mid = (lo + hi + 1) // 2
                    s = head + '\n' + json.dumps({k: kv[k] for k in sel(mid)})
                    if len(tok(s, add_special_tokens=False).input_ids) <= L - 1024: lo = mid
                    else: hi = mid - 1
                ks = sel(lo); keep = set(ks); ctx = head + '\n' + json.dumps({k: kv[k] for k in ks})
                T = [t for t in T if re.search(r'Key: "([^"]+)"', t['input']) and re.search(r'Key: "([^"]+)"', t['input']).group(1) in keep]
                if not T: continue
                turns = [t['input'] for t in T]; refs = [t['answer'] for t in T]
            else:
                ctx = _mid_trunc(tok, x['context'], L - 1024)
                turns, refs = [], []
                for t in T:
                    opts = t['options']; letter = 'ABCD'[opts.index(t['answer'])] if t['answer'] in opts else None
                    if letter is None: continue
                    turns.append(t['input'] + '\n' + '\n'.join(f'({"ABCD"[j]}) {o}' for j, o in enumerate(opts)) +
                                 '\nAnswer with the letter of the correct option only.')
                    refs.append(letter)
                if not turns: continue
            turns[0] = ctx + '\n\n' + turns[0]
            out.append(dict(id=x['id'], kind=kind, refs=refs, turns=turns))
        return out
    if kind == 'lgb':
        K = int(arg)
        try:
            import pandas as pd
            D = pd.read_parquet(os.path.join(DATA, 'main', 'test-00000-of-00001.parquet')).to_dict('records')
        except Exception:
            import pyarrow.parquet as pq
            D = pq.read_table(os.path.join(DATA, 'main', 'test-00000-of-00001.parquet')).to_pylist()
        perm = np.random.default_rng(0).permutation(len(D)); out = []
        for p in range(len(D) // K):
            Q = [D[i] for i in perm[p * K:(p + 1) * K]]
            txt = (f'Answer the following {K} math questions in order. For each question write "Answer i:" (i = its number), reason '
                   'briefly, and end that answer with "The answer is N." where N is a number.\n\n' +
                   '\n'.join(f'Question {i + 1}: {q["question"]}' for i, q in enumerate(Q)))
            out.append(dict(id=f'lgb{K}_{p}', kind=kind, refs=[q['answer'].split('####')[-1].strip().replace(',', '') for q in Q], turns=[txt]))
        return out
    raise ValueError(name)


def _num(s):
    try:
        return float(s.replace(',', '').rstrip('.'))
    except Exception:
        return None


def score(it, outs):
    """-> (score in [0, 1], per-turn / per-question hits)"""
    k = it['kind']
    if k == 'lbv2':
        o = outs[0]; m = re.findall(r'correct answer is \(?\s*([ABCD])\s*\)?', o.split('</think>')[-1])
        p = m[-1] if m else None
        return float(p == it['refs'][0]), [p]
    if k == 'scbkv':
        h = [float(r in o) for r, o in zip(it['refs'], outs)]
        return float(np.mean(h)), h
    if k == 'scbmc':
        h = []
        for r, o in zip(it['refs'], outs):
            m = re.search(r'\(?([ABCD])\)?', o.strip()); h.append(float(bool(m) and m.group(1) == r))
        return float(np.mean(h)), h
    if k == 'lgb':
        o = outs[0]; segs = re.split(r'Answer\s*(\d+)\s*:', o); got = {}
        for j in range(1, len(segs) - 1, 2):
            i = int(segs[j]); m = re.findall(r'answer is\s*\$?\s*(-?[\d,]*\.?\d+)', segs[j + 1])
            if m and i not in got: got[i] = _num(m[-1])
        h = [float(got.get(i + 1) is not None and _num(r) is not None and abs(got[i + 1] - _num(r)) < 1e-6) for i, r in enumerate(it['refs'])]
        return float(np.mean(h)), h
    raise ValueError(k)


def gen_cfg(name, model_name):
    """-> (enable_thinking, max_new_tokens per turn, sampling kwargs or None for greedy)"""
    k = name.split(':')[0]
    think = k == 'lbv2' and 'Qwen3' in model_name
    cap = {'lbv2': 8192 if think else 1024, 'scbkv': 128, 'scbmc': 32, 'lgb': 16384}[k]
    return think, cap
