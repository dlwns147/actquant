"""E-0098 exec_12: compare acc12 outputs with tag 'ref' (engine98g). usage: cmp12.py <dir> [<dir> ...] -> <first dir>/acceptance12.json + table.
Per case and tag: items with identical tokens, items with identical top-2 logits at every step (bitwise floats), first differing step,
max |top-1 logit difference| over the common prefix, step ms, peak GiB."""
import json, sys, glob, os, collections
R = {}
for d in sys.argv[1:]:
    for f in glob.glob(f'{d}/acc_*.json'):
        r = json.load(open(f)); R[(r['case'], r['tag'])] = r
out = collections.OrderedDict()
for (case, tag), r in sorted(R.items()):
    ref = R.get((case, 'ref'))
    row = dict(step_ms=round(r['step_ms_mean'], 1), wall_s=round(r['wall'], 1), peak_gib=round(r['peak_gib'], 1), MF=r['config']['MF'], w4c=r['config']['W4C'], pre=r['config']['PRE'], graph=r['graph'], gpu=r['gpu'], attn=r['attn'])
    if ref is not None and tag != 'ref':
        tok_ok = top_ok = 0; first = {}; mx = 0.0; ntok = 0
        for k, a in ref['items'].items():
            b = r['items'][k]; ntok += len(a['gen'])
            if a['gen'] == b['gen']: tok_ok += 1
            else: first[k] = next((j for j, (x, y) in enumerate(zip(a['gen'], b['gen'])) if x != y), min(len(a['gen']), len(b['gen'])))
            if a['top'] == b['top']: top_ok += 1
            for x, y in zip(a['top'], b['top']): mx = max(mx, abs(x[0] - y[0]))
        row.update(items=len(ref['items']), tokens_identical=tok_ok, top2_identical=top_ok, first_diff=first, max_abs_top1=mx, ref_tokens=ntok,
                   speedup_step=round(ref['step_ms_mean'] / r['step_ms_mean'], 2))
    out[f'{case}/{tag}'] = row
json.dump(out, open(f'{sys.argv[1]}/acceptance12.json', 'w'), indent=1)
for k, v in out.items():
    print(k, {x: v.get(x) for x in ('MF', 'step_ms', 'speedup_step', 'tokens_identical', 'top2_identical', 'items', 'first_diff', 'max_abs_top1', 'peak_gib')})
