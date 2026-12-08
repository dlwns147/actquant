"""HELMET (Yen et al., ICLR 2025; github.com/princeton-nlp/HELMET) adapter: REAL long-context tasks at a CONTROLLABLE
input length (4K..128K), the gap between RULER (any length, synthetic) and LongBench (real, fixed short lengths).

Uses HELMET's own code for everything task-specific -- data loading + prompt construction (data.py load_data),
per-length test files / shot counts (scripts/generate_configs.py master_mapping), truncation (model_utils.tokenize,
re-implemented verbatim below because model_utils imports every API client), output parsing + metrics (each task's
post_process) -- and only swaps the generator for our quantized model (greedy, batch 1, the same model.generate path
as utils/longbench.py, so the KIVI/ThinK cache configured by configure_model_cache is what runs).

Offline layout (fetched once on a CPU node with internet; SJ/actquant/twin/fetch_helmet*.py):
  <helmet_dir>/{data.py,utils.py,scripts/,data/}   code + data tarball
  <helmet_dir>/hf_offline/<org>__<name>[__cfg]/    the ICL tasks' HF datasets (save_to_disk)
  <helmet_dir>/pydeps/                             pytrec_eval (re-rank NDCG), not in the image

Default task set = the four HELMET categories scored without an LLM judge, minus RULER's own tasks (RULER is our
selection benchmark): Recall json_kv; RAG nq / triviaqa / hotpotqa / popqa; Re-rank msmarco; ICL trec coarse / fine,
banking77, clinic150 (icl_nlu's HF dataset is gone from the hub). Settings per category are HELMET's
helmet_configs(): shots, stop_new_line, use_chat_template=False, max_test_samples (100; ICL 500). NOTE: for RAG and
re-rank, max_test_samples counts unique QUESTIONS; each appears at several gold-passage depths (3-6 rows), so the
example count is 3-6x larger. Measured cost at 16K on A100 (smoke test): RAG ~1.3 s, json_kv ~5 s, msmarco ~9 s per
example -> ~2.4 h per config with the defaults."""
import hashlib
import importlib.util
import json
import os
import random
import sys
from types import SimpleNamespace

import numpy as np
from tqdm import tqdm

HELMET_DIR = '/NAS/SJ/HELMET'
LENGTH_KEY = {4096: '4k', 8192: '8k', 16384: '16k', 32768: '32k', 65536: '64k', 131072: '128k'}
# task -> (category, shots, stop_new_line, max_test_samples, metric)   (HELMET helmet_configs + collect_results)
TASKS = {
    'json_kv': ('Recall', 2, False, 100, 'substring_exact_match'),
    'kilt_nq': ('RAG', 2, True, 100, 'substring_exact_match'),
    'kilt_triviaqa': ('RAG', 2, True, 100, 'substring_exact_match'),
    'kilt_hotpotqa': ('RAG', 2, True, 100, 'substring_exact_match'),
    'kilt_popqa': ('RAG', 2, True, 100, 'substring_exact_match'),
    'msmarco_rerank_psg': ('Re-rank', 2, True, 100, 'NDCG@10'),
    'icl_trec_coarse': ('ICL', 0, True, 500, 'exact_match'),
    'icl_trec_fine': ('ICL', 0, True, 500, 'exact_match'),
    'icl_banking77': ('ICL', 0, True, 500, 'exact_match'),
    'icl_clinic150': ('ICL', 0, True, 500, 'exact_match'),
}
DEFAULT_TASKS = list(TASKS)
_HUB_OFFLINE = {('CogComp/trec', None): 'CogComp__trec', ('PolyAI/banking77', None): 'PolyAI__banking77',
                ('clinc/clinc_oos', 'plus'): 'clinc__clinc_oos__plus'}


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_helmet(helmet_dir=HELMET_DIR):
    """HELMET's data module (+ master_mapping) without clobbering our own `utils` package: HELMET's utils.py is
    loaded under another name and only shadows `utils` while data.py binds its imports."""
    pyd = os.path.join(helmet_dir, 'pydeps')
    if os.path.isdir(pyd) and pyd not in sys.path:
        sys.path.append(pyd)
    saved = sys.modules.get('utils')
    try:
        sys.modules['utils'] = _load_module('helmet_utils', os.path.join(helmet_dir, 'utils.py'))
        hdata = _load_module('helmet_data', os.path.join(helmet_dir, 'data.py'))
    finally:
        if saved is not None:
            sys.modules['utils'] = saved
        else:
            sys.modules.pop('utils', None)
    from datasets import load_from_disk
    _orig = hdata.load_dataset

    def _offline_load_dataset(path, *a, **kw):              # ICL tasks name hub datasets; serve the saved copies
        cfg = a[0] if a and isinstance(a[0], str) else kw.get('name')
        key = _HUB_OFFLINE.get((path, cfg))
        if key:
            return load_from_disk(os.path.join(helmet_dir, 'hf_offline', key))
        kw.pop('trust_remote_code', None)
        return _orig(path, *a, **kw)
    hdata.load_dataset = _offline_load_dataset
    gen = _load_module('helmet_generate_configs', os.path.join(helmet_dir, 'scripts', 'generate_configs.py'))
    return hdata, gen.master_mapping


def _tokenize(sample, data, tokenizer, max_length, generation_max_length):
    """HELMET model_utils.tokenize, use_chat_template=False branch (the setting of every default task): format the
    prompt, and if too long cut the CONTEXT from the right so prompt + generation fits max_length."""
    def fmt(s):
        return tokenizer([data['prompt_template'].format(**s)], return_tensors='pt')
    enc = fmt(sample)
    if enc.input_ids.size(1) > max_length - generation_max_length:
        cut = enc.input_ids.size(1) - (max_length - generation_max_length)
        sample = dict(sample)
        if getattr(tokenizer, 'is_fast', False):
            ctx = tokenizer([sample['context']], return_offsets_mapping=True)
            sample['context'] = sample['context'][:ctx['offset_mapping'][0][-cut][0]]
        else:                                                # HELMET's own branch for non-fast tokenizers
            ids = tokenizer(sample['context'])['input_ids']
            sample['context'] = tokenizer.decode(ids[:-cut])
        enc = fmt(sample)
    return enc


def pred_helmet(model, tokenizer, save_path, length, tasks=None, max_test_samples=None, seed=42, stamp=None, rows_per_task=0,
                helmet_dir=HELMET_DIR):
    """Generate + score every task at input length `length`. Writes <save_path>/<task>.jsonl (one row per example:
    parsed output, metric, input/output tokens, input_sha256) and <save_path>/result.json. Returns
    {task: score, '<Category>': mean of its tasks, 'avg': mean of the categories} (scores in %)."""
    import datasets
    import torch
    hdata, mm = load_helmet(helmet_dir)
    if not getattr(tokenizer, 'is_fast', False):            # HELMET's HFModel uses AutoTokenizer (fast); our harness may
        try:                                                 # hand a slow one (Qwen) -> load the fast twin when available
            from transformers import AutoTokenizer
            fast = AutoTokenizer.from_pretrained(tokenizer.name_or_path, use_fast=True)
            if getattr(fast, 'is_fast', False): tokenizer = fast
        except Exception as e:                               # noqa: BLE001
            print(f'[helmet] fast tokenizer unavailable ({e!r}); using the slow one (HELMET non-fast truncation)')
    lk = LENGTH_KEY[int(length)]
    os.makedirs(save_path, exist_ok=True)
    nl = list({tokenizer.convert_tokens_to_ids(t) for t in ('\n', 'Ċ', 'ĊĊ', '<0x0A>')} - {None, tokenizer.unk_token_id})
    eos = model.generation_config.eos_token_id
    eos = list(eos) if isinstance(eos, (list, tuple)) else [eos]
    scores = {}
    for task in (tasks or DEFAULT_TASKS):
        cat, shots, stop_nl, n_default, metric = TASKS[task]
        c = mm[task][lk]
        name = task + c.get('name_postfix', '')
        gen = int(c['generation_max_length'])
        args = SimpleNamespace(max_test_samples=max_test_samples or n_default, shots=shots, seed=seed)
        tf = os.path.join(helmet_dir, c['test_files']) if c.get('test_files') else None
        df = os.path.join(helmet_dir, c['demo_files']) if c.get('demo_files') else None
        random.seed(seed)                                    # HELMET run_test seeds `random` before load_data (question sampling)
        _map = datasets.Dataset.map                          # ICL preprocess asks for num_proc=40: 4 CPUs/GPU here, and
        datasets.Dataset.map = lambda self, *a, **kw: _map(self, *a, **{k: v for k, v in kw.items() if k != 'num_proc'})
        try:                                                 # worker pickling breaks on the vendored pytrec_eval -> in-process
            data = hdata.load_data(args, name, tf, df)
        finally:
            datasets.Dataset.map = _map
        stop = eos + (nl if stop_nl else [])
        rows, vals = [], []
        items = data['data']
        if rows_per_task and len(items) > rows_per_task:     # 11-06 (user: 50 samples as RULER): one row per question block, cycling the gold-passage depth
            b = len(items) // rows_per_task; sel = [j * b + j % b for j in range(rows_per_task)]
            items = items.select(sel) if hasattr(items, 'select') else [items[j] for j in sel]
        for i, item in enumerate(tqdm(items, desc=f'helmet {task} @{lk}')):
            enc = _tokenize(item, data, tokenizer, int(length), gen).to(model.device)
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=gen, do_sample=False, num_beams=1, temperature=1.0,
                                     eos_token_id=stop, pad_token_id=tokenizer.pad_token_id or eos[0])
            n_in = enc.input_ids.size(1)
            text = tokenizer.decode(out[0, n_in:], skip_special_tokens=True)
            o = {'output': data['system_template'].format(**item) + text, 'input_len': n_in, 'output_len': int(out.size(1) - n_in)}
            mets, others = data['post_process'](o, item)
            v = float(mets[metric]); vals.append(v)
            rows.append({**(stamp or {}), 'task': task, 'dataset': name, 'length': int(length), 'i': i,
                         'id': item.get('id', item.get('qid', i)), 'score': v, 'metrics': {k: float(x) for k, x in mets.items()},
                         'parsed_output': others.get('parsed_output'), 'output': text, 'context_tokens': n_in,
                         'generated_tokens': o['output_len'],
                         'input_sha256': hashlib.sha256(enc.input_ids.cpu().numpy().tobytes()).hexdigest()})
        with open(os.path.join(save_path, f'{task}.jsonl'), 'w') as f:
            for r in rows:
                f.write(json.dumps(r, default=str) + '\n')
        scores[task] = round(100 * float(np.mean(vals)), 2)
        print(f'[helmet] {task} @{lk}: {scores[task]:.2f} ({metric}, n={len(vals)})', flush=True)
    cats = {}
    for t, s in scores.items():
        cats.setdefault(TASKS[t][0], []).append(s)
    for k, v in cats.items():
        scores[k] = round(float(np.mean(v)), 2)
    scores['avg'] = round(float(np.mean([scores[k] for k in cats])), 2)
    json.dump(scores, open(os.path.join(save_path, 'result.json'), 'w'), indent=1)
    return scores
