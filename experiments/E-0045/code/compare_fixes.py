"""Compare test_fixes.py outputs: tf4_ref vs tf5_pre and tf4_ref vs tf5_post. Writes <dir>/compare_fixes.json.
Per test: PASS iff the test ran on both stacks and every recorded tensor is bitwise equal."""
import json, sys
import torch

d = sys.argv[1]
ref = torch.load(f'{d}/tf4_ref.pt'); sref = json.load(open(f'{d}/tf4_ref.json'))['status']
out = {}
for tag in ('pre', 'post'):
    new = torch.load(f'{d}/tf5_{tag}.pt'); snew = json.load(open(f'{d}/tf5_{tag}.json'))['status']
    rows = {}
    for test in sref:
        prefix = {'F1_hqq_explicit_': 'F1/{}/explicit|F1/{}/layer0', 'F1_hqq_generate_': 'F1/{}/gen',
                  'F2_reset_pos_': 'F2/{}/', 'F3_gemv': 'F3/'}
        keys = []
        for p, pat in prefix.items():
            if test.startswith(p):
                arch = test[len(p):].split('_')[0] if not p.startswith('F3') else ''
                keys = [k for k in ref if any(k.startswith(x.format(arch)) for x in pat.split('|'))]
        r = dict(ran_tf4=sref[test]['ok'], ran_tf5=snew.get(test, {}).get('ok', False), tensors={})
        if not r['ran_tf5']:
            r['tf5_error'] = snew.get(test, {}).get('error')
        for k in keys:
            if k not in new:
                r['tensors'][k] = 'missing on tf5'; continue
            x, y = ref[k], new[k]
            if x.shape != y.shape:
                r['tensors'][k] = dict(shape_tf4=list(x.shape), shape_tf5=list(y.shape)); continue
            e = dict(bitwise_equal=bool(torch.equal(x, y)))
            if x.dtype.is_floating_point and x.numel():
                e['max_abs'] = float((x.double() - y.double()).abs().max())
                if x.dim() >= 2 and x.shape[-1] > 100:  # logits: top-1 agreement
                    e['top1_agree'] = float((x.argmax(-1) == y.argmax(-1)).double().mean())
            r['tensors'][k] = e
        r['PASS'] = bool(r['ran_tf4'] and r['ran_tf5'] and keys and
                         all(isinstance(v, dict) and v.get('bitwise_equal') for v in r['tensors'].values()))
        rows[test] = r
    out[tag] = rows
json.dump(out, open(f'{d}/compare_fixes.json', 'w'), indent=1)
for tag, rows in out.items():
    for t, r in rows.items():
        worst = max([v.get('max_abs', 0.0) for v in r['tensors'].values() if isinstance(v, dict)] or [float('nan')])
        print(f"{tag:4s} {t:28s} PASS={r['PASS']} n_tensors={len(r['tensors'])} max_abs={worst:.3g}"
              + (f" tf5_error={r.get('tf5_error')[:90]}" if r.get('tf5_error') else ''))
