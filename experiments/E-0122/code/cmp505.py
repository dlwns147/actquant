"""E-0118 p3 (0): compare diag505 dumps PK vs ALL32 per variant. For each layer j (0..23): prefill-end state (PK vLLM fp32 vs ALL32 vLLM fp32
before encode vs ALL32 shadow), then per decode step 0..2: inputs q / k / v / a / b, output, state after; first difference = (step, layer,
tensor, heads).  usage: python cmp505.py diag505_dir > cmp505.json"""
import json, sys
import torch
D = sys.argv[1]; out = {}
def md(x, y): return float((x - y).abs().max())
def heads(x, y, dim=0):
    d = (x - y).abs().flatten(1).amax(1) if x.dim() > 1 else (x - y).abs(); return [int(h) for h in torch.nonzero(d > 0).flatten()][:40]
for v in ('solo', 'second', 'later'):
    try: P = torch.load(f'{D}/PK_{v}.pt'); A = torch.load(f'{D}/ALL32_{v}.pt')
    except FileNotFoundError: continue
    r = dict(slot_PK=P['slot'], slot_ALL32=A['slot'], X=P['X'], tokens_PK=P['tokens'].get('r505', [])[:12], tokens_ALL32=A['tokens'].get('r505', [])[:12])
    tp, ta = P['tokens'].get('r505', []), A['tokens'].get('r505', [])
    r['first_token_diff_505'] = next((i for i, (x, y) in enumerate(zip(tp, ta)) if x != y), None)
    if 'rX' in P['tokens']:
        r['first_token_diff_X'] = next((i for i, (x, y) in enumerate(zip(P['tokens']['rX'], A['tokens']['rX'])) if x != y), None)
    L = sorted(set(P['pre']) | set(A['pre'])); pre = []
    for j in L:
        e = dict(j=j)
        if j in P['pre'] and j in A['pre']: e['pk_vs_all32_pre'] = md(P['pre'][j], A['pre'][j]); e['heads_pre'] = heads(P['pre'][j], A['pre'][j])
        if j in A['shadow'] and j in A['pre']: e['shadow_vs_all32_pre'] = md(A['shadow'][j], A['pre'][j])
        if j in A['shadow'] and j in P['pre']: e['shadow_vs_pk_pre'] = md(A['shadow'][j], P['pre'][j]); e['heads_shadow'] = heads(A['shadow'][j], P['pre'][j])
        pre.append(e)
    r['prefill_state'] = pre; dec = []; first = None
    for s in range(3):
        for j in range(24):
            if not (len(P['dec'].get(j, [])) > s and len(A['dec'].get(j, [])) > s): continue
            p, a = P['dec'][j][s], A['dec'][j][s]; e = dict(step=s, j=j, N_PK=p['N'], N_ALL32=a['N'], row_PK=p['row'], row_ALL32=a['row'])
            for t in ('q', 'k', 'v', 'a', 'b', 'out', 'post'):
                e[t] = md(p[t], a[t])
                if e[t] > 0 and t in ('q', 'k', 'v', 'out', 'post'): e[f'heads_{t}'] = heads(p[t], a[t])
                if e[t] > 0 and first is None: first = dict(step=s, layer=j, tensor=t, max_abs=e[t], heads=e.get(f'heads_{t}'))
            dec.append(e)
    r['decode'] = dec; r['first_difference'] = first; r['n_dec_layers'] = (len(P['dec']), len(A['dec']))
    out[v] = r
print(json.dumps(out, indent=1))
