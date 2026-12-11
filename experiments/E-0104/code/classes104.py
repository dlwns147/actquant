"""E-0104 (exec_1): outcome classes per item and arm under KV / state compression. CPU only. Runs on gs15 in aqrl_main:
   source E-0098/code/env.sh; python3 classes104.py <dest> [--raw100 DIR ...]       (use code/run104.sh)
Classes (fixed before reading arm labels; the only fitted constant is LOOP_T, fitted on fp capped rows and then frozen):
  C finished-correct | W finished-wrong | D delayed finish (finished, n > 2 x fp_n and n > fp_n + 4096; correct or wrong kept in `acc`)
  L persistent loop (capped, tail repeat ratio >= LOOP_T) | N capped non-loop (capped, ratio < LOOP_T)
Tail repeat ratio rep4k = fraction of the last 4096 generated tokens whose 8-gram occurred earlier within the previous 2048 tokens.
LOOP_T = Otsu split (max between-class variance) of rep4k over fp capped rows (T/fp = E-0096 fp e90 + E-0097 fp new200). Constants N=8, LOOKBACK=2048, TAIL=4096
are design constants, not fitted. Onset = smallest p such that mean(r[p:]) >= 0.8 and r[p] = 1 (r = per-position repeat flag) of a capped row (L and N).
"""
import argparse, collections, hashlib, json, os, sys
from multiprocessing import Pool
import numpy as np
E = '/SSD/actquant_rloop/work/rloop/experiments'; sys.path.insert(0, f'{E}/E-0087/code')
R6, R7, R8 = '/SSD/actquant_rloop/E-0096/raw', '/SSD/actquant_rloop/E-0097/raw', '/SSD/actquant_rloop/E-0098/raw'
CAP, NG, LOOK, TAIL, ONS = 32768, 8, 2048, 4096, 0.8
BINS = ['<4K', '4-8K', '8-16K', '16-32K', 'cap']
CLS = ['C', 'W', 'D', 'L', 'N']
bn = lambda n: 'cap' if n >= CAP else BINS[int(np.searchsorted([4096, 8192, 16384], n, side='right'))]
ap = argparse.ArgumentParser(); ap.add_argument('dest'); ap.add_argument('--raw100', nargs='*', default=['/SSD/actquant_rloop/E-0100/raw']); ap.add_argument('--procs', type=int, default=32); a = ap.parse_args()
os.makedirs(a.dest, exist_ok=True)
ITEMS = dict(e90=json.load(open(f'{E}/E-0090/results/items/items.json')), new200=json.load(open(f'{E}/E-0097/results/items/new200.json')))
part_of = {x['id']: p for p, its in ITEMS.items() for x in its}
tc = lambda k: dict(e90=[f'{R7}/Tc_{k}_e90.jsonl'], new200=[f'{R7}/Tc_{k}_new200.jsonl'])
SRC = {'fp': dict(e90=[f'{R6}/fp.jsonl'], new200=[f'{R7}/fp.jsonl']),
       'kv4': dict(e90=[f'{R6}/kv4.jsonl']), 'kv3': dict(e90=[f'{R6}/kv3.jsonl'], new200=[f'{R7}/kv3.jsonl']), 'kv2p': dict(e90=[f'{R6}/kv2p.jsonl']),
       'kv2': dict(e90=[f'{R7}/kv2_e90s0.jsonl', f'{R7}/kv2_e90s1.jsonl'], new200=[f'{R7}/kv2_new200.jsonl']),
       'knap': tc('2_knap_short_kl'), 'grid': tc('3_grid_short_kl'), 'knap_long': tc('4_knap_long'), 'progressive': tc('6_progressive'),
       'A0_bf16kv': dict(e90=[f'{R8}/A0_w4fp_e90.jsonl'], new200=[f'{R8}/A0_w4fp_new200.jsonl'])}
for g in ['R', 'K', 'K2', 'S', 'Sb', 'S5']:
    SRC['E100/' + g] = {p: [f'{d}/{g}_{p}.jsonl' for d in a.raw100] for p in ITEMS}

_tok = None
def rflags(ids):
    """r[i] = 1 if the 8-gram starting at i occurred earlier, at most LOOK tokens before (positions i < n - NG + 1; the rest copy the last flag)."""
    n = len(ids); r = np.zeros(n, np.int8); last = {}
    for i in range(n - NG + 1):
        g = tuple(ids[i:i + NG]); j = last.get(g)
        if j is not None and i - j <= LOOK: r[i] = 1
        last[g] = i
    return r

def row(task):
    global _tok
    g, p, fn = task
    from finalize87 import score
    if _tok is None:
        from transformers import AutoTokenizer
        _tok = AutoTokenizer.from_pretrained(os.environ['M4B'])
    out, seen = [], set()
    if not os.path.exists(fn): return g, p, fn, out, 0
    for line in open(fn):
        x = json.loads(line); i = x['id']
        if part_of.get(i) != p or i in seen: continue
        seen.add(i)
        r = score(x, CAP, _tok); ids = x['gen_ids']; n = len(ids); m = np.array(x['margins']); en = np.array(x['ents'])
        d = dict(id=i, arm=g, part=p, level=x['level'], n_tokens=n, hit_cap=int(r['hit_cap']), acc=int(r['correct']), ftype=r['ftype'], closed=int(bool(r['think_closed'])),
                 prompt_len=x['prompt_len'], tail_margin_med=float(np.median(m[-1000:])), tail_ent_mean=float(en[-1000:].mean()), margin_med=float(np.median(m)), ent_mean=float(en.mean()))
        if r['hit_cap']:
            rf = rflags(ids); d['rep4k'] = float(rf[-TAIL:].mean())
            suf = np.cumsum(rf[::-1])[::-1] / (n - np.arange(n)); ok = np.where((suf >= ONS) & (rf == 1))[0]
            if len(ok):
                o = int(ok[0]); d['onset'] = o
                a0, a1 = max(0, o - 1000), o
                d['pre_margin_med'] = float(np.median(m[a0:a1])) if a1 > a0 else None; d['pre_ent_mean'] = float(en[a0:a1].mean()) if a1 > a0 else None
                d['post_margin_med'] = float(np.median(m[o:o + 1000])); d['post_ent_mean'] = float(en[o:o + 1000].mean())
        t = x['text']; d['head'] = t[:300]; d['tail'] = t[-300:]
        out.append(d)
    return g, p, fn, out, len(seen)

if __name__ == '__main__':
    tasks = [(g, p, fn) for g, parts in SRC.items() for p, fns in parts.items() for fn in fns]
    rows = collections.defaultdict(dict); inv = {}
    with Pool(a.procs) as pool:
        for g, p, fn, out, ns in pool.imap_unordered(row, tasks):
            inv[fn] = ns
            for d in out:
                if d['id'] in rows[g]: continue       # duplicate across files
                rows[g][d['id']] = d
    # --- threshold on fp capped rows only
    fpc = sorted(d['rep4k'] for d in rows['fp'].values() if d['hit_cap'])
    assert len(fpc) >= 6, ('too few fp capped rows', len(fpc))
    v = np.array(fpc); best, thr = -1, None
    for k in range(1, len(v)):
        w0, w1 = k / len(v), 1 - k / len(v); bv = w0 * w1 * (v[k:].mean() - v[:k].mean()) ** 2
        if bv > best: best, thr = bv, float((v[k - 1] + v[k]) / 2)
    json.dump(dict(LOOP_T=thr, n_fp_capped=len(fpc), fp_capped_rep4k=fpc, N=NG, LOOKBACK=LOOK, TAIL=TAIL, ONSET_FRAC=ONS, fitted_on='fp capped rows only (E-0096 fp e90 + E-0097 fp new200)'), open(f'{a.dest}/thresholds.json', 'w'), indent=1)
    fpn = {i: d['n_tokens'] for i, d in rows['fp'].items()}
    def cls(d):
        if not d['hit_cap']:
            f = fpn.get(d['id'])
            if d['arm'] != 'fp' and f is not None and d['n_tokens'] > 2 * f and d['n_tokens'] > f + 4096: return 'D'
            return 'C' if d['acc'] else 'W'
        return 'L' if d['rep4k'] >= thr else 'N'
    with open(f'{a.dest}/per_item.jsonl', 'w') as fo:
        for g in rows:
            for i, d in sorted(rows[g].items()):
                d['cls'] = cls(d); d['fp_n'] = fpn.get(i); d['fp_bin'] = bn(fpn[i]) if i in fpn else None; fo.write(json.dumps(d) + '\n')
    json.dump(inv, open(f'{a.dest}/inventory.json', 'w'), indent=1)
    print('LOOP_T', thr, 'fp capped', len(fpc), {g: len(r) for g, r in rows.items()})
