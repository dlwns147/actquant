"""ref339.py [SPEC] (container, GPU; step 339): log-probs of a finished run against the model's OWN forward pass (transformers, the engine's W4 weights, no codec, no rotation, no hook) on prompt + generated ids,
one row after the other. Held against st[i][0] = log-prob of the chosen token gen[i + 1]. Told by kind: the EE rows are the check of the exact path (engine's numbers against the model's), the others how far a code moves it.
-> E-0194/b/SPEC.ref339.json"""
import json, os, sys
_h = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or '.') != _h]      # this folder has modules with the engine's names (the driver drops it too)
import numpy as np, torch
import lib97

A = '/SSD/actquant_rloop/'
spec = sys.argv[1] if len(sys.argv) > 1 else 's339'
rows = [json.loads(l) for l in open(f'{A}E-0194/b/{spec}.jsonl')]
model, tok, rt, wck = lib97.load()
if 'chunk169' in sys.modules:
    sys.modules['chunk169'].CK['on'] = 0
out = {}
for y in rows:
    p, gen = y['prompt_ids'], y['gen']
    G = len(gen)
    ids = torch.tensor([p + gen[:-1]], device='cuda')
    with torch.no_grad():
        lg = model(input_ids=ids, use_cache=False, logits_to_keep=G).logits[0]
    assert lg.shape[0] == G, ('logits_to_keep', tuple(lg.shape), G)
    lp = np.array([float(torch.log_softmax(lg[i].float(), -1)[gen[i]]) for i in range(1, G)])
    del lg
    st = np.array(y['st'], float)
    assert len(st) == G - 1, ('records', len(st), G)
    d = np.abs(st[:, 0] - lp)
    kind = y['rid'].split('_79kv')[1]
    out[y['rid']] = dict(kind=kind, n=len(d), mean=float(d.mean()), max=float(d.max()), over01=int((d > .1).sum()), signed=float((st[:, 0] - lp).mean()))
    print(f'[ref339] {y["rid"]}: {len(d)} tokens, |engine - model| log-prob of the chosen token mean {d.mean():.4f} max {d.max():.3f}, over 0.1 at {int((d > .1).sum())}', flush=True)
for k in ('EE', 'E8', 'Z4', 'C8'):
    q = [v for v in out.values() if v['kind'] == k]
    if q:
        n = sum(v['n'] for v in q)
        print(f'[ref339] {k}: mean |difference| {sum(v["mean"] * v["n"] for v in q) / n:.4f}, max {max(v["max"] for v in q):.3f} over {n} tokens', flush=True)
json.dump(out, open(f'{A}E-0194/b/{spec}.ref339.json', 'w'))
