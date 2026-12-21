"""E-0187 cmplsm187: compare two gen187 --dump-logits runs of the same spec (e.g. graph vs eager, same MF): per row, the common token prefix
(first step where the sampled tokens differ), and on it per step KL(p_a || p_b), max |d log p| over the vocabulary restricted to tokens with
log p_a > -20 (the fp16 dump has ~0.01-0.03 absolute resolution in the deep tail), max |d log p| over the full vocabulary, and the number of
bitwise-equal steps. Graph == eager bitwise at the same MF rules out a stale buffer / counter race in the captured Q9 (DYN) path.
usage: cmplsm187.py A.lsm.pt A.jsonl B.lsm.pt B.jsonl OUT.json"""
import sys, json, torch
a_l, a_j, b_l, b_j, outp = sys.argv[1:6]
A = torch.load(a_l); Bd = torch.load(b_l)
ga = {json.loads(l)['rid']: json.loads(l)['gen'] for l in open(a_j)}; gb = {json.loads(l)['rid']: json.loads(l)['gen'] for l in open(b_j)}
out = dict(a=a_l, b=b_l, arm_a=A.get('arm'), arm_b=Bd.get('arm'), rows={})
for i, rid in enumerate(A['rids']):
    k = Bd['rids'].index(rid); x, y = ga[rid], gb[rid]
    div = next((t for t in range(min(len(x), len(y))) if x[t] != y[t]), None)
    n = min(A['lsm'].shape[1], Bd['lsm'].shape[1], (div if div is not None else 10 ** 9))   # dump step s scores token gen[s]: valid while gen[:s] agree
    kl, dmx, dmx_all, eq = [], [], [], 0
    for s in range(n):
        p = A['lsm'][i, s].float(); q = Bd['lsm'][k, s].float()
        kl.append(float((p.exp() * (p - q)).sum())); m = p > -20
        dmx.append(float((p - q)[m].abs().max())); dmx_all.append(float((p - q).abs().max())); eq += int(torch.equal(A['lsm'][i, s], Bd['lsm'][k, s]))
    out['rows'][rid] = dict(first_token_divergence=div, steps_compared=n, bitwise_equal_steps=eq, kl_mean=sum(kl) / max(n, 1), kl_max=max(kl, default=None),
                            dlp_max_top=max(dmx, default=None), dlp_max_all=max(dmx_all, default=None), argmax_step_all=(dmx_all.index(max(dmx_all)) + 1) if dmx_all else None)
json.dump(out, open(outp, 'w'), indent=1); print(json.dumps(out, indent=1))
