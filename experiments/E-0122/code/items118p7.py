"""E-0118 p7 RULER instances at 64K / 128K (CPU, tf5 container: source code/env118s.sh). = E-0106 items106.ruler (tasks99's RULER generators,
seed 106106 set before each task, max_seq_lengths=[L], tasks99.msg / template / ruler_cap, n_in = Qwen3.5-4B tokens of the templated prompt),
extended to more RULER tasks:
  hard set (E-0106): ru_mk3 niah_multikey_3, ru_vt vt, ru_cwe cwe, ru_qa2 qa_hotpot
  screen candidates: ru_mk2 niah_multikey_2, ru_mv niah_multivalue, ru_mq niah_multiquery, ru_fwe fwe, ru_qa1 qa_squad
The essay haystack (mv / mq) needs baber/paul_graham_essays; the offline copy has no vendored file, so prepare_niah.get_haystack('essay') is
replaced by the same code reading the pinned parquet (rev 792d672b, sha256 825448033be0..., same rows / order as the hub 'train' split).
  python items118p7.py <L> <task,task,...> <n> <outdir> [--essays essays.parquet]
Writes <outdir>/<task>@<L//1024>k.json (+ info line on stdout). Known-answer: the hard set at 64K must equal E-0106's ru_*@64k items."""
import importlib, json, os, random, re, sys
X = '/SSD/actquant_rloop/work/rloop/experiments'
sys.path[:0] = [f'{X}/E-0106/code', f'{X}/E-0099/code']
import tasks99 as T
MODEL = '/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B'
SEED = 106106
EXTRA = {'ru_mk2': ('niah_utils', 'niah_multikey_2', 'niah_multikey_2'), 'ru_mv': ('niah_utils', 'niah_multivalue', 'niah_multivalue'),
         'ru_mq': ('niah_utils', 'niah_multiquery', 'niah_multiquery'), 'ru_fwe': ('fwe_utils', 'fwe_download', 'fwe'),
         'ru_qa1': ('qa_utils', 'get_squad', 'qa_squad')}
T.RULER_TASKS.update(EXTRA)
PART = ('ru_qa1', 'ru_qa2')                      # RULER qa tasks: process_results_part (yaml), the rest process_results


def score(task, x, text):
    """RULER official per-item score (common_utils.process_results / _part, as tasks99.score) with qa_squad added to the part tasks."""
    C = T.ruler_common()
    f = C.process_results_part if task in PART else C.process_results
    doc = dict(outputs=x['gold'], max_length=x['meta']['max_length'])
    return float(f(doc, [text])[str(doc['max_length'])])


def essay_patch(parquet):
    import pyarrow.parquet as pq
    import niah_utils
    PN = importlib.import_module('prepare_niah'); orig = PN.get_haystack

    def gh(type_haystack):
        if type_haystack != 'essay': return orig(type_haystack)
        essay = " ".join(pq.read_table(parquet).column('text').to_pylist())
        return re.sub(r"\s+", " ", essay).split(" ")
    niah_utils.get_haystack = gh


def build(L, tasks, n, outdir, essays):
    import numpy as np
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL); os.makedirs(outdir, exist_ok=True)
    k = f'{L // 1024}k'
    for t in tasks:
        T.ruler_common(); mod, fn, y = T.RULER_TASKS[t]; M = importlib.import_module(mod)
        if mod == 'qa_utils': M.CACHE_DIR = T.RU
        if mod == 'niah_utils' and essays: essay_patch(essays)
        random.seed(SEED); np.random.seed(SEED)
        if mod == 'cwe_utils': M.RNG.seed(SEED)
        ds = getattr(M, fn)(model=MODEL, max_seq_lengths=[L], num_samples=n)['test']
        out = []
        for j, d in enumerate(ds):
            x = dict(id=f'{t}|{k}|s{SEED}|{j}', doc=f'{t}|{T.h(d["input"])}', gold=list(d['outputs']), cap=T.ruler_cap(y), meta=dict(max_length=d['max_length']),
                     **T.msg(d['input'], False, prefix=d['gen_prefix']))
            x['n_in'] = len(tok(T.template(tok, x), add_special_tokens=False).input_ids); out.append(x)
        fn_ = f'{outdir}/{t}@{k}.json'; json.dump(out, open(fn_ + '.part', 'w')); os.replace(fn_ + '.part', fn_)
        ns = sorted(x['n_in'] for x in out)
        info = dict(cell=f'{t}@{k}', n=len(out), in_min=ns[0], in_med=ns[len(ns) // 2], in_max=ns[-1], cap=out[0]['cap'],
                    gold=score(t, out[0], ' '.join(out[0]['gold'])), empty=score(t, out[0], ''))
        print(json.dumps(info), flush=True)


if __name__ == '__main__':
    a = sys.argv[1:]; es = a[a.index('--essays') + 1] if '--essays' in a else ''
    build(int(a[0]), a[1].split(','), int(a[2]), a[3], es)
