"""Compare test_blackwell_policy.py outputs: tf4 (4.x path) vs tf5 (port + policy). Per mode: number of SDPA calls,
per-call (q, k) shapes, is_causal, mask equality (additive form), logits bitwise / max |diff|. Writes <dir>/compare.json.
  python compare_blackwell.py <dir>"""
import collections, json, sys
import torch

d = sys.argv[1]
A, B = torch.load(f'{d}/tf4.pt', weights_only=False), torch.load(f'{d}/tf5.pt', weights_only=False)
out = {}
for key in sorted(A['calls']):
    ca, cb = A['calls'][key], B['calls'].get(key, [])
    r = dict(n_calls_tf4=len(ca), n_calls_tf5=len(cb))
    same_n = len(ca) == len(cb)
    shape_eq = causal_eq = mask_eq = same_n
    kinds = collections.Counter()
    if same_n:
        for x, y in zip(ca, cb):
            shape_eq &= x['q'] == y['q'] and x['k'] == y['k']
            causal_eq &= x['is_causal'] == y['is_causal']
            if (x['mask'] is None) != (y['mask'] is None):
                mask_eq = False
            elif x['mask'] is not None:
                mx, my = x['mask'], y['mask']
                if mx.shape != my.shape:  # broadcastable shapes count equal if the expanded masks are equal
                    try:
                        mx, my = torch.broadcast_tensors(mx, my)
                    except RuntimeError:
                        mask_eq = False; continue
                mask_eq &= bool(torch.equal(mx, my))
            kinds[f"q{'1' if y['q'][2] == 1 else ('=k' if y['q'][2] == y['k'][2] else '<k')}"
                  f"_mask{int(y['mask'] is not None)}_causal{int(y['is_causal'])}"] += 1
    r.update(shapes_equal=shape_eq, is_causal_equal=causal_eq, masks_equal=mask_eq, call_kinds_tf5=dict(kinds))
    if key in A['res'] and key in B['res']:
        x, y = A['res'][key], B['res'][key]
        r.update(logits_bitwise_equal=bool(torch.equal(x, y)), max_abs_logit=float((x - y).abs().max()),
                 top1_agree=float((x.argmax(-1) == y.argmax(-1)).double().mean()))
    out[key] = r
out['ALL_PASS'] = all(v['shapes_equal'] and v['is_causal_equal'] and v['masks_equal'] and v.get('top1_agree', 0) == 1.0
                      and v.get('max_abs_logit', 1) <= 1e-4 for v in out.values() if isinstance(v, dict))
json.dump(out, open(f'{d}/compare.json', 'w'), indent=1)
for k, v in out.items():
    print(k, json.dumps(v))
