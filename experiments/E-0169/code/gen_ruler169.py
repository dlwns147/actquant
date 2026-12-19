"""E-0169 p3: fresh RULER-hard items = E-0106 items106.py ruler() logic (tasks99 generator, 4 tasks x L in 8k/16k/32k x 50) with a NEW seed (E-0106/E-0108 used 106106, E-0099 99099).
usage (aqrl_main, E-0098 env.sh): python gen_ruler169.py <out_dir> <seed> <L,L,...>"""
import importlib, json, os, random, sys, hashlib
import numpy as np
import tasks99 as T
from transformers import AutoTokenizer
MODEL = '/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B'; OUT = sys.argv[1]; SEED = int(sys.argv[2]); LS = [int(x) for x in sys.argv[3].split(',')]
RU = ['ru_mk3', 'ru_vt', 'ru_cwe', 'ru_qa2']; N = 50
k = lambda L: f'{L // 1024}k'
tok = AutoTokenizer.from_pretrained(MODEL); os.makedirs(OUT, exist_ok=True); info = {}
for L in LS:
    for t in RU:
        T.ruler_common(); mod, fn, y = T.RULER_TASKS[t]; M = importlib.import_module(mod)
        if mod == 'qa_utils': M.CACHE_DIR = T.RU
        random.seed(SEED); np.random.seed(SEED)
        if mod == 'cwe_utils': M.RNG.seed(SEED)
        ds = getattr(M, fn)(model=MODEL, max_seq_lengths=[L], num_samples=N)['test']
        out = []
        for j, d in enumerate(ds):
            x = dict(id=f'{t}|{k(L)}|s{SEED}|{j}', doc=f'{t}|{T.h(d["input"])}', gold=list(d['outputs']), cap=T.ruler_cap(y), meta=dict(max_length=d['max_length']), **T.msg(d['input'], False, prefix=d['gen_prefix']))
            x['n_in'] = len(tok(T.template(tok, x), add_special_tokens=False).input_ids); out.append(x)
        cell = f'{t}@{k(L)}'; json.dump(out, open(f'{OUT}/{cell}.json', 'w')); ns = sorted(x['n_in'] for x in out)
        info[cell] = dict(n=len(out), in_min=ns[0], in_med=ns[len(ns) // 2], in_max=ns[-1], cap=out[0]['cap'], gold=T.score(t, out[0], ' '.join(out[0]['gold']))['value'], empty=T.score(t, out[0], '')['value'])
        print(cell, info[cell], flush=True)
json.dump(info, open(f'{OUT}/info.json', 'w'), indent=1)
