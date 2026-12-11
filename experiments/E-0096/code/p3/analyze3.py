"""E-0096 p3 analysis: <dir>/<var>.pt (tf3.py) -> <dir>/p3_table.md + p3_summary.json.
Per variant and trace: mean NLL of the fp trace, mean (NLL - fp NLL) paired per token, 95% bootstrap over 512-token blocks, by position bin,
top-1 agreement with the trace token, share of tokens with NLL - fp > 1 nat; per full-attention layer: relative error of the held K / V at
the fixed own positions vs the fp path's K / V (||x - x_fp|| / ||x_fp|| over heads x dims, mean over positions and traces), and the
relative difference between the HF and engine held K / V."""
import json, os, sys
import numpy as np, torch
D = sys.argv[1]; out = sys.argv[2] if len(sys.argv) > 2 else D
ORDER = ['fp', 'hf_pad_pace', 'hf_pad_fp', 'hf_one_pace', 'hf_one_fp', 'eng_pace', 'eng_fp']
DESC = dict(fp='HF fp (BF16 W, BF16 KV, fp32 state), batch 1', hf_pad_pace='HF W4+KIVI4, PACE48 state, 4 left-padded [= p1 path]',
            hf_pad_fp='HF W4+KIVI4, fp32 state, 4 left-padded', hf_one_pace='HF W4+KIVI4, PACE48 state, batch 1',
            hf_one_fp='HF W4+KIVI4, fp32 state, batch 1', eng_pace='engine W4+KIVI4 no rot, PACE48 state',
            eng_fp='engine W4+KIVI4 no rot, fp32 state [= p2 kv4norot path]')
import glob


def load(v):
    fs = sorted(glob.glob(f'{D}/{v}.pt') + glob.glob(f'{D}/{v}__*.pt'))
    if not fs: return None
    ds = [torch.load(f, weights_only=False) for f in fs]; d = ds[0]
    for e in ds[1:]:
        d['traces'] = d['traces'] + e['traces']; d['res'].update(e['res']); d['kv'].update(e['kv']); d['wall'] = max(d['wall'], e['wall'])
    return d


V = {v: load(v) for v in ORDER}; V = {v: d for v, d in V.items() if d is not None}
fp = V['fp']; tr = [t[0] for t in fp['traces']]; rng = np.random.default_rng(0)
TOK = {r['idx']: r['gen_ids'] for r in map(json.loads, open('/SSD/actquant_rloop/E-0096/raw/fp.jsonl')) if r['idx'] in tr}
BINS = [(0, 2000), (2000, 4000), (4000, 8000), (8000, 10 ** 9)]


def boot(d, blk=512, n=2000):
    nb = int(np.ceil(len(d) / blk)); means = [d[i * blk:(i + 1) * blk] for i in range(nb)]
    s = np.array([m.sum() for m in means]); c = np.array([len(m) for m in means]); idx = rng.integers(0, nb, (n, nb))
    b = s[idx].sum(1) / c[idx].sum(1); return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


L = ['# E-0096 p3: teacher-forced fp traces through the HF and engine KV4 paths (descriptive)', '',
     f'Traces (idx, prompt tokens, generated tokens): {fp["traces"]}; fixed own positions for K / V: {fp["pos"]}.', '',
     '## A. NLL of the fp trace (nats / token)', '',
     '| variant | trace | mean NLL | mean dNLL vs fp [95% block bootstrap] | top-1 = trace token | share dNLL > 1 | dNLL 0-2K | 2-4K | 4-8K | 8K+ |', '|---|---|---|---|---|---|---|---|---|---|']
S = {}
for v, d in V.items():
    S[v] = {}; alld = []; alln = []; allt = []
    for i in tr:
        n = np.array(d['res'][i]['nll']); n0 = np.array(fp['res'][i]['nll']); dd = n - n0
        top = float(np.mean([a == b for a, b in zip(d['res'][i]['top1'], TOK[i])]))
        bins = [float(dd[a:b].mean()) if len(dd[a:b]) else float('nan') for a, b in BINS]
        lo, hi = boot(dd); S[v][i] = dict(nll=float(n.mean()), dnll=float(dd.mean()), ci=(lo, hi), top1=top, big=float((dd > 1).mean()), bins=bins, n=len(n))
        alld.append(dd); alln.append(n)
        L.append(f'| {v} | {i} | {n.mean():.4f} | {dd.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] | {top:.3f} | {(dd > 1).mean():.4f} | ' + ' | '.join(f'{x:+.4f}' for x in bins) + ' |')
    a_ = np.concatenate(alld); lo, hi = boot(a_)
    S[v]['all'] = dict(nll=float(np.concatenate(alln).mean()), dnll=float(a_.mean()), ci=(lo, hi), big=float((a_ > 1).mean()))
    L.append(f'| **{v}** | all (token-weighted) | {np.concatenate(alln).mean():.4f} | **{a_.mean():+.4f}** [{lo:+.4f}, {hi:+.4f}] | | {(a_ > 1).mean():.4f} | | | | |')
L += ['', 'Variants: ' + '; '.join(f'{v} = {DESC[v]}' for v in V), '']

# ---- K / V relative error at fixed positions
att = sorted(k for k in fp['kv'][tr[0]] if isinstance(k, int))
L += ['## B. Held K / V at the fixed own positions: relative error vs the fp path (mean over positions and traces)', '',
      '| variant | ' + ' | '.join(f'K L{l}' for l in att) + ' | ' + ' | '.join(f'V L{l}' for l in att) + ' |', '|---|' + '---|' * (2 * len(att))]
KV = {}


def rel(x, y): return float((x - y).norm() / y.norm().clamp_min(1e-12))


for v, d in V.items():
    if v == 'fp': continue
    ek = {l: np.mean([rel(d['kv'][i][l][0][:, p], fp['kv'][i][l][0][:, p]) for i in tr for p in range(len(fp['pos']))]) for l in att}
    ev = {l: np.mean([rel(d['kv'][i][l][1][:, p], fp['kv'][i][l][1][:, p]) for i in tr for p in range(len(fp['pos']))]) for l in att}
    KV[v] = dict(k=ek, v=ev)
    L.append(f'| {v} | ' + ' | '.join(f'{ek[l]:.3f}' for l in att) + ' | ' + ' | '.join(f'{ev[l]:.3f}' for l in att) + ' |')
L += ['', '### B2. Relative error by position (mean over layers and traces)', '', '| variant | K/V | ' + ' | '.join(f'pos {p}' for p in fp['pos']) + ' |', '|---|---|' + '---|' * len(fp['pos'])]
for v, d in V.items():
    if v == 'fp': continue
    for j, nm in ((0, 'K'), (1, 'V')):
        L.append(f'| {v} | {nm} | ' + ' | '.join(f"{np.mean([rel(d['kv'][i][l][j][:, p], fp['kv'][i][l][j][:, p]) for i in tr for l in att]):.3f}" for p in range(len(fp['pos']))) + ' |')
pairs = [('hf_one_fp', 'eng_fp'), ('hf_one_pace', 'eng_pace'), ('hf_pad_pace', 'eng_fp'), ('hf_pad_pace', 'hf_one_pace'), ('hf_pad_pace', 'hf_pad_fp')]
L += ['', '### B3. Difference between two variants\' held K / V, relative to the fp K / V norm (mean over layers, positions, traces)', '', '| a | b | K | V |', '|---|---|---|---|']
for x, y in pairs:
    if x in V and y in V:
        dk = np.mean([float((V[x]['kv'][i][l][0][:, p] - V[y]['kv'][i][l][0][:, p]).norm() / fp['kv'][i][l][0][:, p].norm()) for i in tr for l in att for p in range(len(fp['pos']))])
        dv = np.mean([float((V[x]['kv'][i][l][1][:, p] - V[y]['kv'][i][l][1][:, p]).norm() / fp['kv'][i][l][1][:, p].norm()) for i in tr for l in att for p in range(len(fp['pos']))])
        L.append(f'| {x} | {y} | {dk:.4f} | {dv:.4f} |')
L += ['', f'pad per trace in hf_pad_*: {[V[v]["kv"][i]["pad"] for v in V if v.startswith("hf_pad") for i in tr][:4]}',
      f'W4 check (engine, packed vs fake): {[V[v]["wcheck"] for v in V if v.startswith("eng")]}; wall s / peak GiB: ' + ', '.join(f'{v} {V[v]["wall"]:.0f} / {V[v]["peak_gib"]:.1f}' for v in V)]
open(f'{out}/p3_table.md', 'w').write('\n'.join(L) + '\n'); json.dump(dict(nll=S, kv=KV), open(f'{out}/p3_summary.json', 'w'), indent=1, default=str)
print('\n'.join(L))
