"""E-0094 step 2 production scorer (arms 4 / 5): per-component dNLL on the fp16 calibration traces, every option of the space
(prereg revision: E-0089 space incl. ThinK pruning and KIVI groups; K / V widths 2 / 3 / 4 / 8):
  W: (layer, linear, bits in {2, 3, 4});  K / V: (layer, (bits, group) in KV_BITS_GS + (8, 128), prune in {0, 16, 32, 48, 64}).
Per (option, trace): dNLL_long = mean over all generated targets of (log p_fp16 - log p_q); dNLL_short = the same over the first
1,024 targets; plus the same mean per position bin (for the breakdown). Both from ONE parallel forward (causal: the first 1,024
targets of the full forward are those of the prefix). sim94 = the decode-exact simulation (check94 validates it).
Layer-major: the fp16 input of layer l is kept per trace; an option of layer l runs layers l..35 from it (identical to a full
forward, layers < l are unchanged). A ThinK option on a trace whose prompt has n <= 128 tokens has no mask in the fake rule (all
ones) and is bit-identical to prune 0: its row is copied (copied = true), not recomputed.
  python score94.py --traces <calib>/traces.jsonl --layers a:b --out <dir> [--ntr k] [--parts wkv]   (cwd search_tf5)
Writes <out>/L<l>.jsonl (one row per option and trace) and <out>/L<l>.done."""
import argparse, json, os, sys, time
sys.path.insert(0, os.getcwd())
import torch
import engine85 as E85
from sim94 import Sim, R
ap = argparse.ArgumentParser(); ap.add_argument('--traces', required=True); ap.add_argument('--layers', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--ntr', type=int, default=0); ap.add_argument('--parts', default='wkv'); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
L = 36; SHORT = 1024; BINS = [(0, 1024), (1024, 4096), (4096, 8192), (8192, 10 ** 9)]
KV_OPTS = [(2, 32), (2, 64), (2, 128), (3, 32), (3, 64), (3, 128), (4, 128), (8, 128)]; PRUNE = [0, 16, 32, 48, 64]
l0, l1 = map(int, a.layers.split(':'))
TR = [json.loads(x) for x in open(a.traces)]; TR = TR[:a.ntr] if a.ntr else TR
ev, cfg = E85.build_ev(); LIN = cfg['linear']
def arch(w=None):
    A = dict(q=dict(w={l: [16] * L for l in LIN}, k=[[2, 128]] * L, v=[[2, 128]] * L), p=dict(k=[0] * L, v=[0] * L))
    if w: A['q']['w'][w[1]] = [w[2] if i == w[0] else 16 for i in range(L)]
    return A
model = ev.sample(arch())
import model.KIVICache as KC
sim = Sim(model, KC, KC.fake_quant); dev = 'cuda'
print(f'[score] layers {l0}:{l1} traces {len(TR)} fake_quant {KC.fake_quant.__name__}', flush=True)
t00 = time.time()
S = []
with torch.no_grad():
    for t in TR:
        ids = torch.tensor(t['prompt_ids'] + t['gen_ids'], device=dev); n = len(t['prompt_ids']); x, cs = sim.embed(ids)
        for i in range(l0): x = sim.layer_fp(i, x, cs)
        lp = sim.run_from(l0, x, cs, ids, n)
        S.append(dict(idx=t['idx'], n=n, m=len(t['gen_ids']), ids=ids, cs=cs, x=x, lp=lp))
print(f'[score] fp16 pass {time.time() - t00:.0f}s  peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB', flush=True)


def stats(s, lp):
    d = (s['lp'] - lp).double(); m = d.shape[0]
    r = dict(dnll_long=float(d.mean()), dnll_short=float(d[:SHORT].mean()), m=m)
    r['bins'] = [float(d[a_:min(b_, m)].mean()) if a_ < m else None for a_, b_ in BINS]
    return r


for l in range(l0, l1):
    f = f'{a.out}/L{l:02d}.jsonl'
    mine = not os.path.exists(f'{a.out}/L{l:02d}.done')
    if mine:
        try:
            fd = os.open(f'{a.out}/L{l:02d}.claim', os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, f'{os.uname()[1]} pid {os.getpid()} gpu {os.environ.get("CUDA_VISIBLE_DEVICES")} t {time.time():.0f}\n'.encode()); os.close(fd)
        except FileExistsError:
            mine = False
    if not mine:
        print(f'[score] layer {l} done or claimed by another worker, advancing', flush=True)
        with torch.no_grad():
            for s in S: s['x'] = sim.layer_fp(l, s['x'], s['cs'])
        continue
    out = open(f, 'w'); tl = time.time(); nrow = 0
    with torch.no_grad():
        nxt = []
        for s in S:
            x, cs, ids, n = s['x'], s['cs'], s['ids'], s['n']
            if 'k' in a.parts or 'v' in a.parts:
                q, k, v = sim.qkv(l, x, cs); M = {}
                for part in 'kv':
                    if part not in a.parts: continue
                    for p in PRUNE:
                        if p > 0 and n <= R: continue
                        M[part, p] = sim.masks(q, k, v, n, p if part == 'k' else 0, p if part == 'v' else 0)
                    for b, g in KV_OPTS:
                        base = None
                        for p in PRUNE:
                            t0 = time.time()
                            if p > 0 and n <= R:
                                r = dict(base, copied=True, sec=0.0)
                            else:
                                first = sim.kv_first(l, cs, (q, k, v), M[part, p], n, part, b, g, True)
                                r = dict(stats(s, sim.run_from(l, x, cs, ids, n, first)), copied=False)
                                msk = M[part, p][0 if part == 'k' else 1]; r['n_pruned_ch'] = int((msk == 0).sum()); torch.cuda.synchronize(); r['sec'] = time.time() - t0
                                if p == 0: base = {kk: vv for kk, vv in r.items() if kk not in ('copied', 'sec')}
                            out.write(json.dumps(dict(layer=l, part=part, bits=b, group=g, prune=p, idx=s['idx'], n=n, **r)) + '\n'); nrow += 1
                del q, k, v, M
            nxt.append(sim.layer_fp(l, x, cs) if l + 1 < l1 else None)
        out.flush()
        if 'w' in a.parts:
            for lin in LIN:
                for b in (2, 3, 4):
                    torch.cuda.synchronize(); tb = time.time(); ev.sample(arch((l, lin, b))); torch.cuda.synchronize(); tb = time.time() - tb
                    for s in S:
                        t0 = time.time(); r = stats(s, sim.run_from(l, s['x'], s['cs'], s['ids'], s['n'])); torch.cuda.synchronize()
                        out.write(json.dumps(dict(layer=l, part='w', linear=lin, bits=b, idx=s['idx'], n=s['n'], copied=False, sec=time.time() - t0, build_s=tb, **r)) + '\n'); nrow += 1
            ev.sample(arch())
        for s, xn in zip(S, nxt): s['x'] = xn
    out.close(); open(f'{a.out}/L{l:02d}.done', 'w').write(f'{nrow} rows {time.time() - tl:.0f}s\n')
    print(f'[score] layer {l}: {nrow} rows {time.time() - tl:.0f}s (total {time.time() - t00:.0f}s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB)', flush=True)
print(f'[score] done {time.time() - t00:.0f}s', flush=True)
