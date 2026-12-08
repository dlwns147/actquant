"""E-0045 exec_8: table of chunk_diag.py outputs. usage: summarize_chunkdiag.py <dir> [<dir2> ...] [--x tf4dir tf5dir]
Per dir and model: per run exact / step-0 top1 vs fp_full / max|dlogit| / JSD / first divergence / lp0 / margin0, the step-0
pairs and the layer-0 cache comparison. --x A B: per run, old (A) vs new (B) stack: gen ids identical, step-0 max|dlogit|
(tiny runs: step0_<m>.pt)."""
import json, os, sys

args = sys.argv[1:]
X = None
if '--x' in args:
    i = args.index('--x'); X = args[i + 1:i + 3]; args = args[:i]


def rows(d, m):
    p = os.path.join(d, f'rows_{m}.jsonl')
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def f(v, n=4):
    return '-' if v is None else (f'{v:.{n}g}' if isinstance(v, float) else str(v))


for d in args:
    for m in ('llama', 'qwen3'):
        R = rows(d, m)
        if not R:
            continue
        pj = os.path.join(d, f'pairs_{m}.json'); P = json.load(open(pj)) if os.path.exists(pj) else {}
        print(f'\n### {d} {m}  {json.dumps(P.get("info", {}))}')
        print('| run | exact | top1=fp | max|dlogit| vs fp_full | JSD step0 | first div | lp0 | margin0 | text[:40] | error |')
        print('|---|---|---|---|---|---|---|---|---|---|')
        for r in R:
            v = r.get('vs_fp_full') or {}
            print(f"| {r['name']} | {r.get('exact')} | {v.get('top1_equal')} | {f(v.get('max_abs_dlogit'))} | {f(v.get('jsd_step0'))} | "
                  f"{v.get('first_divergence')} | {f((r.get('lp') or [None])[0])} | {f((r.get('margin') or [None])[0])} | "
                  f"`{(r.get('text') or '')[:40]!r}` | {(r.get('error') or '')[:60]} |")
        print('step-0 pairs:', json.dumps(P.get('step0_pairs')))
        for k, v in (P.get('layer0_cache') or {}).items():
            print('layer0', k, json.dumps(v))

if X:
    import torch
    a, b = X
    print(f'\n### old {a} vs new {b}')
    for m in ('llama', 'qwen3'):
        RA = {r['name']: r for r in rows(a, m)}; RB = {r['name']: r for r in rows(b, m)}
        SA = torch.load(os.path.join(a, f'step0_{m}.pt')) if os.path.exists(os.path.join(a, f'step0_{m}.pt')) else {}
        SB = torch.load(os.path.join(b, f'step0_{m}.pt')) if os.path.exists(os.path.join(b, f'step0_{m}.pt')) else {}
        for n in RA:
            if n not in RB:
                continue
            ga, gb = RA[n].get('gen_ids'), RB[n].get('gen_ids')
            dl = float((SA[n] - SB[n]).abs().max()) if n in SA and n in SB else None
            va, vb = (RA[n].get('vs_fp_full') or {}).get('max_abs_dlogit'), (RB[n].get('vs_fp_full') or {}).get('max_abs_dlogit')
            print(f'{m} {n}: gen identical {ga == gb if ga else None}; step0 old-new max|d| {f(dl)}; gap to fp_full old {f(va)} new {f(vb)}; '
                  f'errors {RA[n].get("error") is not None}/{RB[n].get("error") is not None}')
