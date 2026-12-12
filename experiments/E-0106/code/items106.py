"""E-0106 item sets (CPU, in the tf5 container).
  python items106.py select             long-output cells, LongBench v2, HELMET 32K from the E-0099 items (screen split, manifest order, n = min(100, pool));
                                        smoke sets (2 per cell) from the E-0099 hybrid probe items (judge split; A0 vs E-0099 fp sanity)
  python items106.py ruler <L>          RULER hard (mk3, vt, cwe, qa_2) at input length L, 50 instances per task, seed 106106 (E-0099's 32K
                                        instances were seed 99099: none reused); tasks99's generator with max_seq_lengths=[L]
  python items106.py helmet <L,L,...>   HELMET judge-free tasks at L (official *_short.yaml files / names per length), E-0099 helmet99 build
                                        with the truncation limit L; items restricted to E-0099's 32K screen ids (same questions at every length).
                                        Needs network for the data files absent offline (k105 / k440, msmarco k130 / k600, ICL / InfBench HF sets)."""
import collections, hashlib, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common106 as C
MODEL = '/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B'


def dump(obj, fn):
    os.makedirs(os.path.dirname(fn), exist_ok=True); json.dump(obj, open(fn + '.part', 'w')); os.replace(fn + '.part', fn)


def screen(task):
    el = json.load(open(f'{C.E99I}/{task}.json'))
    sc = sorted([x for x in el if x.get('split') == 'screen'], key=lambda x: x['order'])
    return el, sc[:C.N_MAX]


def select():
    probes = json.load(open(f'{C.E99P}/probe_items.json')); info = {}
    for t in C.LO + ['lbv2'] + C.HE:
        el, sc = screen(t); cell = t if not t.startswith('he_') else f'{t}@32k'
        dump(sc, C.item_file(cell))
        pid = [i for i, _ in probes.get(f'hybrid|{t}', [])]
        if pid: sm = [x for x in el if x['id'] in pid][:2]
        else: sm = [x for x in el if x.get('split') == 'judge'][-2:]      # HELMET: the E-0099 thr2 block items (last judge items)
        dump(sm, C.item_file(cell, True))
        info[cell] = dict(n=len(sc), docs=len({x['doc'] for x in sc}), smoke=[x['id'] for x in sm], in_max=max(x['n_in'] for x in sc))
    for t in C.RU:                                                       # 32K probe items for the smoke (sanity vs E-0099 fp)
        el = json.load(open(f'{C.E99I}/{t}.json')); pid = [i for i, _ in probes[f'hybrid|{t}']]
        dump([x for x in el if x['id'] in pid][:2], C.item_file(f'{t}@32k-e99', True))
    print(json.dumps(info, indent=1)); dump(info, f'{C.ITEMS}/select_info.json')


def ruler(L):
    import importlib
    import numpy as np
    import tasks99 as T
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL); SEED = 106106; info = {}
    for t in C.RU:
        T.ruler_common(); mod, fn, y = T.RULER_TASKS[t]; M = importlib.import_module(mod)
        if mod == 'qa_utils': M.CACHE_DIR = T.RU
        random.seed(SEED); np.random.seed(SEED)
        if mod == 'cwe_utils': M.RNG.seed(SEED)
        ds = getattr(M, fn)(model=MODEL, max_seq_lengths=[L], num_samples=C.RU_N)['test']
        out = []
        for j, d in enumerate(ds):
            x = dict(id=f'{t}|{C.k(L)}|s{SEED}|{j}', doc=f'{t}|{T.h(d["input"])}', gold=list(d['outputs']), cap=T.ruler_cap(y), meta=dict(max_length=d['max_length']),
                     **T.msg(d['input'], False, prefix=d['gen_prefix']))
            x['n_in'] = len(tok(T.template(tok, x), add_special_tokens=False).input_ids); out.append(x)
        cell = f'{t}@{C.k(L)}'; dump(out, C.item_file(cell)); dump(out[:2], C.item_file(cell, True))
        ns = sorted(x['n_in'] for x in out)
        info[cell] = dict(n=len(out), in_min=ns[0], in_med=ns[len(ns) // 2], in_max=ns[-1], cap=out[0]['cap'],
                          gold=T.score(t, out[0], ' '.join(out[0]['gold']))['value'], empty=T.score(t, out[0], '')['value'])
        print(cell, info[cell], flush=True)
    dump(info, f'{C.ITEMS}/ruler_info_{C.k(L)}.json')


if __name__ == '__main__':
    m = sys.argv[1]
    if m == 'select': select()
    elif m == 'ruler': ruler(int(sys.argv[2]))
    elif m == 'helmet':
        import helmet106; helmet106.main([int(v) for v in sys.argv[2].split(',')])
