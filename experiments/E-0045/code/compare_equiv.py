"""Compare port_equiv.py outputs of the two stacks (tf4 = 4.51.3 path, tf5 = the port). Writes <dir>/compare.json."""
import json, sys
import torch

d = sys.argv[1]
A, B = torch.load(f'{d}/tf4.pt'), torch.load(f'{d}/tf5.pt')
out = {}
for k in sorted(A):
    x, y = A[k], B[k]
    r = dict(shape=list(x.shape))
    if x.dtype.is_floating_point and k.endswith('inv_freq'):
        r.update(max_abs=float((x.double() - y.double()).abs().max()), equal=bool(torch.equal(x, y)))
    elif x.dtype.is_floating_point:
        lx, ly = torch.log_softmax(x.double(), -1), torch.log_softmax(y.double(), -1)
        m = 0.5 * (lx.exp() + ly.exp())
        jsd = 0.5 * ((lx.exp() * (lx - m.log())).sum(-1) + (ly.exp() * (ly - m.log())).sum(-1))
        t1x, t1y = x.argmax(-1), y.argmax(-1)
        r.update(max_abs_logit=float((x - y).abs().max()), mean_abs_logit=float((x - y).abs().mean()),
                 top1_agree=float((t1x == t1y).double().mean()), max_jsd=float(jsd.max()), mean_jsd=float(jsd.mean()),
                 bitwise_equal=bool(torch.equal(x, y)))
    else:
        r.update(equal=bool(torch.equal(x, y)), n_diff=int((x != y).sum()))
    out[k] = r
# reference scale: how far the compressed path is from FP on the same stack (so the old-vs-new gap can be read against it)
for arch in ('qwen3', 'llama'):
    fp = torch.log_softmax(A[f'{arch}/fp'].double(), -1)
    for mode in ('stride', 'qkv_output'):
        q = torch.log_softmax(A[f'{arch}/{mode}'].double(), -1); m = 0.5 * (fp.exp() + q.exp())
        j = 0.5 * ((fp.exp() * (fp - m.log())).sum(-1) + (q.exp() * (q - m.log())).sum(-1))
        out[f'{arch}/{mode}'][f'tf4_jsd_to_fp_mean'] = float(j.mean())
json.dump(out, open(f'{d}/compare.json', 'w'), indent=1)
for k, r in out.items():
    print(k, json.dumps({kk: (round(v, 8) if isinstance(v, float) else v) for kk, v in r.items() if kk != 'shape'}))
