"""E-0127 p1 (1): the one ordered list of one-step cuts (KV units {4->3->2}, state heads {32->16->8->6->4->2}) by marginal error per freed byte.
Inputs: calib118.pt (state cost per head per width, Eq. 8), kvcal121.pt (KV cost per unit per width, HF JSD), fit121b.json (alpha state, beta KV: both on the JSD scale).
Cost of a cut = scale x (c(new width) - c(old width)); scale = alpha (state) / beta (KV) / x lambda for KV (the one exchange knob, default 1).
Freed bytes: state head = head_bytes(old) - head_bytes(new) (fixed per request); KV unit = 32 x (w_old - w_new) bytes per token x up128(Lref) tokens (Lref = reference length of the byte
count; KV bytes grow with length, so Lref is the one place a length enters the ORDER; default 4096 -- state/KV interleave moves with it, printed).
Per item the chain is made convex (lower convex envelope of cost vs bytes freed; a step whose ratio is below the previous step's is merged with it), so the greedy order never
cuts 3->2 before 4->3 and the ratios along a chain increase. All steps of all chains are then sorted by ratio (ties: kind, index).  Negative marginal costs (the bf16 floor
of kvcal: not additive) are clamped to 0 before the hull.
Start point: --kv-start 4|3 (default 4, g128), --state-start 32|16 (default 32 = fp32).
usage: python ladder127.py <calib118.pt> <kvcal121.pt> <fit121b.json> <out.json> [--lref 4096] [--lam 1.0] [--kv-start 4] [--state-start 32] [--show 200]"""
import argparse, json, sys
import numpy as np
import torch
D = 128
SW = [2, 4, 6, 8, 16, 32]; KW = [2, 3, 4]
def head_bytes(b): return 4 * D * D if b == 32 else 2 * D * D if b == 16 else b * D * D // 8 + 2 * D + (2 * D * D // 32 if b == 2 else 2 * D)
def up(n): return (n + 127) // 128 * 128
STATE_CHAIN = [32, 16, 8, 6, 4, 2]; KV_CHAIN = [4, 3, 2]


def hull(chain):
    """chain: list of (w_from, w_to, dcost, dbytes) in order. Lower convex envelope: merge a step into the previous one while its ratio is lower. -> list of merged steps (w_from, w_to, dcost, dbytes, via)."""
    out = []
    for s in chain:
        s = list(s) + [[s[1]]]
        out.append(s)
        while len(out) > 1 and out[-1][2] / out[-1][3] < out[-2][2] / out[-2][3]:
            b = out.pop(); a = out.pop(); out.append([a[0], b[1], a[2] + b[2], a[3] + b[3], a[4] + b[4]])
    return out


def build(calib, kvcal, fit, lref=4096, lam=1.0, kv_start=4, state_start=32):
    C = torch.load(calib, weights_only=False); sc = C['cost'].numpy().astype(np.float64); assert C['widths'] == SW
    K = torch.load(kvcal, weights_only=False); kc = K['cost'].numpy().astype(np.float64); assert K['widths'] == KW, K['widths']
    F = json.load(open(fit)); alpha, beta = F['alpha'], F['beta']
    names, Hs = C['names'], C['H']; hn = [(nm, h) for nm, H in zip(names, Hs) for h in range(H)]; assert len(hn) == sc.shape[0] == 768
    steps = []
    for i in range(sc.shape[0]):
        ch = []; ws = [w for w in STATE_CHAIN if w <= state_start]
        for a, b in zip(ws[:-1], ws[1:]):
            dc = max(alpha * (sc[i, SW.index(b)] - sc[i, SW.index(a)]), 0.0); db = head_bytes(a) - head_bytes(b); ch.append((a, b, dc, db))
        for m in hull(ch): steps.append(dict(kind='state', idx=i, name=hn[i][0], head=hn[i][1], w_from=m[0], w_to=m[1], dcost=m[2], dbytes=m[3], via=m[4]))
    for u in range(kc.shape[0]):
        ch = []; ws = [w for w in KV_CHAIN if w <= kv_start]
        for a, b in zip(ws[:-1], ws[1:]):
            dc = max(lam * beta * (kc[u, KW.index(b)] - kc[u, KW.index(a)]), 0.0); db = 32 * (a - b) * up(lref); ch.append((a, b, dc, db))
        for m in hull(ch): steps.append(dict(kind='kv', idx=u, layer=u // 8, kvh=(u % 8) // 2, kv='KV'[(u % 2)] if False else 'KV'[u % 2], w_from=m[0], w_to=m[1], dcost=m[2], dbytes=m[3], via=m[4]))
    for s in steps: s['ratio'] = s['dcost'] / s['dbytes']
    run = {}                                        # effective ratio = running max along the chain (zero-cost / float ties cannot reorder a chain)
    for s in sorted(steps, key=lambda s: (s['kind'], s['idx'], -s['w_from'])):
        k = (s['kind'], s['idx']); run[k] = max(run.get(k, 0.0), s['ratio']); s['ratio_eff'] = run[k]
    steps.sort(key=lambda s: (s['ratio_eff'], s['kind'], s['idx'], -s['w_from']))
    # chains must stay in order: a merged hull keeps ratio increasing along a chain, so a stable sort keeps the order; assert
    seen = {}
    for n, s in enumerate(steps):
        k = (s['kind'], s['idx']); assert k not in seen or seen[k] == s['w_from'], (k, s, seen[k]); seen[k] = s['w_to']
        s['n'] = n
    return steps, dict(alpha=alpha, beta=beta, lref=lref, lam=lam, kv_start=kv_start, state_start=state_start)


def start_bytes(state_start, kv_start, lref):
    return 768 * head_bytes(state_start), 64 * (32 * kv_start + 8) * up(lref)


def report(steps, meta, show=200):
    cum = 0; cs = ck = 0; rows = []
    for s in steps:
        cum += s['dbytes']; (cs := cs + s['dbytes']) if s['kind'] == 'state' else None
        if s['kind'] == 'kv': ck += s['dbytes']
        s['cum_bytes'] = cum
    print(f"ladder: {len(steps)} cuts ({sum(s['kind'] == 'kv' for s in steps)} KV, {sum(s['kind'] == 'state' for s in steps)} state), total freed {cum / 1e6:.2f} MB at Lref {meta['lref']} "
          f"(state {cs / 1e6:.2f} MB, KV {ck / 1e6:.2f} MB); alpha {meta['alpha']:.4g} beta {meta['beta']:.4g} lambda {meta['lam']}")
    print('  n  kind  who                          from->to   dcost(JSD)   dbytes   ratio(JSD/B)   cum MB')
    for s in steps[:show]:
        who = f"{s['name']}.h{s['head']}" if s['kind'] == 'state' else f"L{s['layer']}.kvh{s['kvh']}.{s['kv']}"
        print(f"{s['n']:4d} {s['kind']:5s} {who:28s} {s['w_from']:>2}->{s['w_to']:<2}  {s['dcost']:.3e} {s['dbytes']:8d}  {s['ratio_eff']:10.3e}   {s['cum_bytes'] / 1e6:7.3f}")
    # interleave: for blocks of 100 cuts, KV vs state count; first KV / state of each kind
    print('interleave (per 100 cuts: KV / state):', [(sum(1 for s in steps[i:i + 100] if s['kind'] == 'kv'), sum(1 for s in steps[i:i + 100] if s['kind'] == 'state')) for i in range(0, len(steps), 100)])
    for kind in ('kv', 'state'):
        for wt in sorted({s['w_to'] for s in steps if s['kind'] == kind}, reverse=True):
            ns = [s['n'] for s in steps if s['kind'] == kind and s['w_to'] == wt]
            print(f'  {kind} cuts to {wt} b: {len(ns)}, first at {min(ns)}, median {int(np.median(ns))}, last {max(ns)}')
    # runs of KV vs state in the first `show`
    runs = []; 
    for s in steps[:show]:
        if runs and runs[-1][0] == s['kind']: runs[-1][1] += 1
        else: runs.append([s['kind'], 1])
    print('runs in the first', show, ':', ' '.join(f'{k}{n}' for k, n in runs))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('calib'); p.add_argument('kvcal'); p.add_argument('fit'); p.add_argument('out')
    p.add_argument('--lref', type=int, default=4096); p.add_argument('--lam', type=float, default=1.0); p.add_argument('--kv-start', type=int, default=4); p.add_argument('--state-start', type=int, default=32)
    p.add_argument('--show', type=int, default=200); a = p.parse_args()
    steps, meta = build(a.calib, a.kvcal, a.fit, a.lref, a.lam, a.kv_start, a.state_start)
    report(steps, meta, a.show)
    json.dump(dict(meta=meta, steps=[{k: (float(v) if isinstance(v, np.floating) else v) for k, v in s.items()} for s in steps], start_bytes=dict(zip(('state', 'kv_at_lref'), start_bytes(a.state_start, a.kv_start, a.lref)))), open(a.out, 'w'))
