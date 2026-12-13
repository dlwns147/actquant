"""E-0110 analysis (tf5 env, CPU): LS vs K3S5 vs K per budget M, memory-budget re-read as in the E-0108 observation (each row scored as if generated with the
cap min(16384, L(M) - n_in), L(M) = largest total length with KV3 bytes(L) + state bytes <= M; prefix-exact under seeded sampling).
  python analysis110.py --ls <dir of LS rows> --out <dir>
Failure = MATH not correct / Zebra whole puzzle not exactly right (value 0); capped = hit the (truncated) cap. Unfinished LS items (window) are listed, excluded from pairs."""
import argparse, collections, json, math, os, sys
import numpy as np
sys.path[:0] = ['/SSD/actquant_rloop/work/rloop/experiments/E-0087/code', '/SSD/actquant_rloop/work/rloop/experiments/E-0074/code',
                '/SSD/actquant_rloop/work/rloop/experiments/E-0068/code', '/SSD/actquant_rloop/work/rloop/experiments/E-0099/code']
import finalize87 as F
from tasks99 import zebra_score
from transformers import AutoTokenizer
X = '/SSD/actquant_rloop'
p = argparse.ArgumentParser(); p.add_argument('--ls', required=True); p.add_argument('--out', required=True); p.add_argument('--sr', default=None); p.add_argument('--budgets', default='100,125,150'); a = p.parse_args()
tok = AutoTokenizer.from_pretrained(f'{X}/models/Qwen/Qwen3.5-4B')
NL, NKV, D, G = 8, 4, 256, 128; ST = dict(K=50_331_648, K3S5=9_088_000, LS=9_088_000); CAP = 16384
def kv_bytes(b, L):
    t = (L // G) * G; return NL * NKV * 2 * (D * t * b // 8 + 8 * t + D * (L - t) * 2)
def Lmax(M, st): return max(L for L in range(1, 60000) if kv_bytes(3, L) + st <= M * 1e6) if kv_bytes(3, 1) + st <= M * 1e6 else 0
Z = {x['id']: x for x in json.load(open(f'{X}/work/rloop/experiments/E-0106/results/raw/items/zebra.json'))}
def load(fn): return {json.loads(l)['id']: json.loads(l) for l in open(fn)} if os.path.exists(fn) else {}
def n_in_of(r): return r.get('n_in') or r['prompt_len']
def score(r, kind, capgen):
    g = list(r['gen_ids'])
    if kind == 'math':
        rr = dict(model='hybrid', bench='math', gold=r['gold'], gen_ids=g)
        s = F.score(rr, capgen, tok); return dict(ok=float(s['correct']), fail=float(not s['correct']), capped=float(not s['stopped']), ids=min(len(g), capgen))
    cut = len(g) > capgen or r['hit_cap']
    g2 = g[:capgen]; stop = (not cut) and bool(g2) and g2[-1] == tok.convert_tokens_to_ids('<|im_end|>')
    text = tok.decode(g2[:-1] if stop else g2, skip_special_tokens=False)
    s = zebra_score(text.split('</think>')[-1], Z[r['id']]['gold'])
    return dict(ok=float(s['cell_acc']), fail=float(s['value'] < 1), capped=float(not stop), ids=len(g2))
def paired(d, boot=10000):
    d = np.array(d, float); bs = d[np.random.default_rng(0).integers(0, len(d), (boot, len(d)))].mean(1)
    return f'{d.mean():+.3f} [{np.quantile(bs, .025):+.3f}, {np.quantile(bs, .975):+.3f}] (+{int((d > 0).sum())}/-{int((d < 0).sum())})'
res = {}; out = ['# E-0110 exec_2 (same runner): LS vs K3S5 vs K per budget (memory-budget re-read)', '']
for M in [int(m) for m in a.budgets.split(',')]:
    LM = {k: Lmax(M, v) for k, v in ST.items()}
    rows = {}
    for s in ('math', 'zebra'):
        ls = load(f'{a.ls}/LS_b{M}_{s}.jsonl')
        k3 = load(f'{a.ls}/K3S5_sr_{s}.jsonl'); kk = load(f'{a.ls}/K_sr_{s}.jsonl')   # same-runner rows (exec_2)
        for i, r in ls.items():
            n_in = n_in_of(r); cap_ls = min(CAP, LM['LS'] - n_in); capk3 = min(CAP, LM['K3S5'] - n_in); capk = min(CAP, LM['K'] - n_in)
            if i not in k3 or i not in kk: continue
            row = dict(set=s, id=i, n_in=n_in, lstar=r['lstar'], LS_uncut=score(r, s, CAP), LS=score(r, s, cap_ls), K3S5=score(k3[i], s, capk3), K=score(kk[i], s, capk), pre=r['preempted'])
            g, h = r['gen_ids'], kk[i]['gen_ids']
            fd = next((j for j in range(min(len(g), len(h))) if g[j] != h[j]), None)
            h3 = k3[i]['gen_ids']; row['fd_vs_K3'] = next((j for j in range(min(len(g), len(h3))) if g[j] != h3[j]), None); row['fd_vs_K'] = fd; row['switch_idx'] = r['lstar'] - n_in; row['n_gen'] = len(g)
            rows[(s, i)] = row
    res[M] = dict(LM=LM, n=len(rows), rows=list(rows.values()))
    out += [f'## Budget M = {M} MB per sequence', '', f'- L(M) (total length, KV3 + state): K {LM["K"]}, K3S5 {LM["K3S5"]} (= LS ceiling after the switch); L* = {next(iter(rows.values()))["lstar"] if rows else "?"}',
            f'- LS items finished: {len(rows)} of 271 eligible (MATH e90 A0 >= 4K: 171, Zebra: 100); preempted LS rows: {sum(1 for r in rows.values() if r["pre"])}', '']
    for s in ('math', 'zebra', 'all'):
        R = [r for r in rows.values() if s == 'all' or r['set'] == s]
        if not R: continue
        met = 'acc' if s == 'math' else 'cell acc' if s == 'zebra' else 'acc (MATH) / cell acc (Zebra) pooled'
        out += [f'### {s} (n {len(R)}): {met}', '', '| arm | score | failures (not right) | capped | mean gen tokens |', '|---|---|---|---|---|']
        for arm in ('K', 'K3S5', 'LS', 'LS_uncut'):
            v = [r[arm] for r in R]
            out.append(f'| {arm} | {np.mean([x["ok"] for x in v]):.3f} | {int(sum(x["fail"] for x in v))} ({np.mean([x["fail"] for x in v]):.3f}) | {int(sum(x["capped"] for x in v))} | {np.mean([x["ids"] for x in v]):.0f} |')
        out += ['', 'paired bootstrap (95%), diff of score: ' + '; '.join(f'{u} - {w}: {paired([r[u]["ok"] - r[w]["ok"] for r in R])}' for u, w in (('LS', 'K3S5'), ('LS', 'K'), ('K', 'K3S5'))), '']
    R = list(rows.values()); fl = int(sum(r['LS']['fail'] for r in R))
    pre = [r for r in R if r['fd_vs_K'] is not None and r['fd_vs_K'] >= r['switch_idx']]
    same = sum(1 for r in R if r['fd_vs_K'] is None)
    fdl = [r['fd_vs_K'] - r['switch_idx'] for r in R if r['fd_vs_K'] is not None and r['n_gen'] > r['switch_idx']]   # items that reached the switch
    reach = [r for r in R if r['n_gen'] > r['switch_idx']]; ident = sum(1 for r in reach if r['fd_vs_K'] is None)
    q = lambda v: ', '.join(f'{x:.0f}' for x in np.quantile(v, [0, .1, .25, .5, .75, .9, 1])) if v else 'n/a'
    out += [f'- first divergence LS vs K (same runner), items whose LS output passes the switch: {len(reach)}; identical to K throughout {ident}; diverged BEFORE the switch {sum(1 for x in fdl if x < 0)}; at/after: {sum(1 for x in fdl if x >= 0)}',
            f'  (fd - switch index, tokens) quantiles min/10/25/50/75/90/max: {q(fdl)}; fraction of post-switch divergences within 100 tokens of the switch: {np.mean([0 <= x < 100 for x in fdl]) if fdl else float("nan"):.2f}, within 1000: {np.mean([0 <= x < 1000 for x in fdl]) if fdl else float("nan"):.2f}']
    out += [f'**PARK count (LS failures, memory-truncated at K3S5 ceiling): {fl} of {len(R)} = {fl / max(len(R), 1):.3f}** (threshold: < 6 % of eligible = {0.06 * len(R):.1f}); uncut LS failures {int(sum(r["LS_uncut"]["fail"] for r in R))}',
            f'- LS rows token-identical to K over the whole output: {same}; first divergence from K at or after the switch index: {len(pre)}; before it: {sum(1 for r in R if r["fd_vs_K"] is not None and r["fd_vs_K"] < r["switch_idx"])}', '']
os.makedirs(a.out, exist_ok=True)
open(f'{a.out}/analysis110.md', 'w').write('\n'.join(out)); json.dump(res, open(f'{a.out}/analysis110.json', 'w'))
print('\n'.join(out))
