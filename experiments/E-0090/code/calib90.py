"""E-0090 phase B calibration (arms 1 and 4): per full-attention layer l, half h in {K, V}, bits b in {2, 3}, the token-averaged JSD to the FP
model (BF16 weights / KV, FP32 state) of W4 AWQ-only + PACE48 + KIVI KV4 everywhere except (l, h) at b; and of the all-KV4 base.
E-0062-style short calibration: wikitext-2-raw TRAIN (no benchmark data; PACE calibrates on wikitext-2 TEST), --nseq sequences of 2048 tokens,
teacher-forced in calls of --chunk tokens on one cache; the KIVI rule (hybrid90.Sess90, groups of 32, last 32 BF16) runs after every call,
so later calls read the quantized history. JSD is averaged over tokens after the first call (the first call reads no quantized row).
Out: results/picks/calib.json (or --out)."""
import argparse, ast, json, os, time
import torch
import torch.nn.functional as F
p = argparse.ArgumentParser(); p.add_argument('--nseq', type=int, default=8); p.add_argument('--seqlen', type=int, default=2048); p.add_argument('--chunk', type=int, default=128)
p.add_argument('--limit', type=int, default=0, help='smoke: first N single-change configs only'); p.add_argument('--out', required=True); a = p.parse_args()
import arms68 as R
from e61 import Sess61, KV_G, KV_R, fq_asym, fq_masked
from datasets import load_dataset
ns = dict(torch=torch, Sess61=Sess61, KV_G=KV_G, KV_R=KV_R, fq_asym=fq_asym, fq_masked=fq_masked)
for n in ast.parse(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'hybrid90.py')).read()).body:
    if isinstance(n, ast.ClassDef) and n.name == 'Sess90': exec(compile(ast.Module([n], []), 'hybrid90.py', 'exec'), ns)
Sess90 = ns['Sess90']
torch.cuda.set_per_process_memory_fraction(0.25); t0 = time.time()
model, tok = R.load_model(os.environ['M4B'])
wt = load_dataset('wikitext', 'wikitext-2-raw-v1', split='train')['text']
ids = tok(''.join(wt[:20000]), return_tensors='pt').input_ids[0]; assert len(ids) >= a.nseq * a.seqlen
X = ids[: a.nseq * a.seqlen].view(a.nseq, a.seqlen)
C = a.chunk; nc = a.seqlen // C


def run(rt, sess):
    """-> list over sequences of [seqlen - C, V] float32 log-probs (CPU float16 for FP) or per-token JSD vs FP."""
    for s in range(a.nseq):
        cache = rt.make_cache(); lps = []
        with torch.no_grad(), rt.context():
            for c in range(nc):
                lg = model(input_ids=X[s:s + 1, c * C:(c + 1) * C].cuda(), past_key_values=cache, use_cache=True).logits[0].float()
                if sess is not None:
                    if c == 0: sess.kv_done = {}
                    sess.quant_kv(cache)
                if c: lps.append(F.log_softmax(lg, -1))
        yield torch.cat(lps); del cache, lps          # one sequence at a time (bounded GPU memory)


rt0 = R.ArmRuntime(model, 'a0', None)
FP = [x.half().cpu() for x in run(rt0, None)]; print(f'[c90] fp reference {time.time() - t0:.0f}s', flush=True)
ws, winfo = R.set_weights(model, 'awqgptq4'); pace, pinfo = R.calibrate_pace(model, tok); rt = R.ArmRuntime(model, 'a4', pace)
att = Sess61(model, dict(w=4, wq=None, kv=4, state='fp')).att


def jsd(cfg_k, cfg_v):
    sess = Sess90(model, cfg_k, cfg_v); tot = n = 0; per = []
    for s, q in enumerate(run(rt, sess)):
        js = []
        for r in range(0, q.shape[0], 256):                  # row blocks: bounded GPU memory
            pl, ql = FP[s][r:r + 256].cuda().float(), q[r:r + 256]; m = torch.logaddexp(pl, ql) - torch.log(torch.tensor(2., device=ql.device))
            js.append(0.5 * ((pl.exp() * (pl - m)).sum(-1) + (ql.exp() * (ql - m)).sum(-1)))
        j = torch.cat(js); per.append(float(j.mean())); tot += float(j.sum()); n += j.numel()
    return tot / n, per


u4 = {i: 4 for i in att}; res = dict(base=None, single=[], att=att, nseq=a.nseq, seqlen=a.seqlen, chunk=C, data='wikitext-2-raw-v1 train, first 20000 lines concatenated',
                                    weights=winfo, pace=pinfo)
J0, per0 = jsd(u4, u4); res['base'] = dict(J=J0, per_seq=per0); print(f'[c90] base all-KV4 J {J0:.5f} {time.time() - t0:.0f}s', flush=True)
todo = [(l, h, b) for l in att for h in ('k', 'v') for b in (3, 2)]
for l, h, b in (todo[:a.limit] if a.limit else todo):
    k, v = dict(u4), dict(u4); (k if h == 'k' else v)[l] = b
    J, per = jsd(k, v); res['single'].append(dict(layer=l, half=h, bits=b, J=J, dJ=J - J0, per_seq=per)); print(f'[c90] L{l} {h} {b}b J {J:.5f} dJ {J - J0:+.5f} {time.time() - t0:.0f}s', flush=True)
for b in (3, 2):
    u = {i: b for i in att}; J, per = jsd(u, u); res[f'uniform{b}'] = dict(J=J, per_seq=per); print(f'[c90] uniform KV{b} J {J:.5f}', flush=True)
res['wall_s'] = time.time() - t0; json.dump(res, open(a.out, 'w'), indent=1, default=str); print('[c90] done', res['wall_s'])
