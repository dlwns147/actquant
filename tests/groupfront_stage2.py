"""Group-front stage 2 (findings 187-199): choose, per memory budget, the attention-W / MLP-W split with a benchmark,
using the module-GROUP stage-1 fronts. The proxy is used only where it is reliable -- to order configs of about the
same group cost -- and never across splits (it misprices attention vs MLP, finding 188/192).

Inputs (per model):
  --picks      CSV with columns budget, arch_json: the W x KV stage-2 pick per budget (KV setting + total W memory;
               finding 195: the K/V and W/KV balance of that pick is right)
  --attn_stats / --mlp_stats   re-scored (stage-2 objective) archives of the attention-only / MLP-only stage-1
               searches (search.py --pass_linear_prefix mlp / self_attn)
  --protocol_stats             any stats file carrying the stage-2 objective's protocol (for the proxy pass)

  curve     per budget the v2 curve: per attention-bit bin (--bin) the lowest-loss attention member, completed by the
            lowest-loss MLP member using the remaining W memory (within --tol); writes <out>/cand.stats + index.csv with
            --n_curve evenly spaced points + the pick, for `tests/rescore_archive.py --axis joint --eps_rel 1e9`
  kpoints   after the proxy pass (<out>/proxy/*_shard*.jsonl): K points per budget, evenly spaced in attention bits
            from the proxy's minimum on the curve to the curve's top; writes <out>/archs.csv (kind = pick / gk0..)
            for the benchmark (RULER seed s, correlation_eval.sh array)
  select    per budget the argmax of the benchmark (per-example files under <out>/<measure_dir>) -> <out>/choice.json
            (finding 193: one seed over a few structured candidates has ~zero regret)

    python tests/groupfront_stage2.py curve   --model M --config C --picks P --attn_stats A --mlp_stats B --protocol_stats T --out D
    python tests/groupfront_stage2.py kpoints --model M --config C --picks P --attn_stats A --mlp_stats B --out D [--k 3]
    python tests/groupfront_stage2.py select  --out D --measure_dir m_rot_s1_a100 --seed 1
"""
import argparse
import csv
import glob
import json
import os
import sys
import types

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.modules.setdefault('torch', types.ModuleType('torch'))      # get_net_info is pure python
from utils.func import get_net_info                             # noqa: E402

key = lambda a: json.dumps(a, sort_keys=True)                   # noqa: E731


class Groups:
    def __init__(self, a):
        self.cfg = json.load(open(a.config))[a.model]
        SH = self.cfg['linear_shape']; self.numel = {k: v[0] * v[1] for k, v in SH.items()}
        self.ATT = [k for k in SH if k.startswith('self_attn')]; self.MLP = [k for k in SH if k.startswith('mlp')]
        self.a = a

    def cost(self, w, G): return sum(self.numel[k] * b for k in G for b in w[k])
    def abits(self, w): return self.cost(w, self.ATT) / (sum(self.numel[k] for k in self.ATT) * len(w[self.ATT[0]]))
    def mem(self, arch):
        return get_net_info(arch, self.cfg, {'w': 128, 'k': 128, 'v': 128}, n_token=self.a.n_token,
                            residual_length=self.a.residual_length, attn_sink=self.a.attn_sink)['memory'] / 2 ** 30

    def curve(self, pick):
        """The v2 curve for one pick: [(attention bits, arch)] sorted by attention bits."""
        if not hasattr(self, 'FA'):
            bins = {}
            for e in json.load(open(self.a.attn_stats))['archive']:
                w, y = e[0]['q']['w'], e[1]; b = int(self.abits(w) / self.a.bin)
                if b not in bins or y < bins[b][1]: bins[b] = (w, y)
            self.FA = [(self.cost(w, self.ATT), w) for _, (w, _) in sorted(bins.items())]
            self.EM = [(self.cost(e[0]['q']['w'], self.MLP), e[1], e[0]['q']['w']) for e in json.load(open(self.a.mlp_stats))['archive']]
        Wb = self.cost(pick['q']['w'], self.ATT) + self.cost(pick['q']['w'], self.MLP)
        out = []
        for ca, wa in self.FA:
            R = Wb - ca
            near = [x for x in self.EM if R * (1 - self.a.tol) <= x[0] <= R] or [x for x in self.EM if x[0] <= R]
            if not near: continue
            wm = min(near, key=lambda x: x[1])[2]
            w = {k: (wa[k] if k in self.ATT else wm[k]) for k in pick['q']['w']}
            out.append((self.abits(w), {'q': {'w': w, 'k': pick['q']['k'], 'v': pick['q']['v']}, 'p': pick['p']}))
        return out


def picks(a):
    return [(r['budget'], json.loads(r['arch_json'])) for r in csv.DictReader(open(a.picks))]


def cmd_curve(a):
    G = Groups(a); A, idx, seen = [], [], {}
    for b, pick in picks(a):
        cur = G.curve(pick)
        if not cur: print(f'  {b}: no curve point fits'); continue
        lo, hi = cur[0][0], cur[-1][0]
        keep = {min(range(len(cur)), key=lambda i: abs(cur[i][0] - t)) for t in np.linspace(lo, hi, a.n_curve)}
        for kind, att, ar in [('pick', G.abits(pick['q']['w']), pick)] + [('curve', cur[i][0], cur[i][1]) for i in sorted(keep)]:
            if key(ar) not in seen: seen[key(ar)] = len(A); A.append([ar, 1.0, G.mem(ar)])
            idx.append(dict(u=seen[key(ar)], budget=b, kind=kind, w_attn=round(att, 3)))
        print(f'  {b}: {len(cur)} curve points, attention {lo:.2f}-{hi:.2f} bits (pick {G.abits(pick["q"]["w"]):.2f})')
    os.makedirs(a.out, exist_ok=True)
    json.dump(dict(archive=A, candidates=[], protocol=json.load(open(a.protocol_stats))['protocol'], iteration=0),
              open(os.path.join(a.out, 'cand.stats'), 'w'))
    with open(os.path.join(a.out, 'index.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(idx[0])); w.writeheader(); w.writerows(idx)
    print(f'{len(A)} configs for the proxy pass -> {a.out}/cand.stats')


def cmd_kpoints(a):
    G = Groups(a); idx = list(csv.DictReader(open(os.path.join(a.out, 'index.csv'))))
    y = {r['u']: r['new'] for f in glob.glob(os.path.join(a.out, 'proxy', '*_shard*.jsonl')) for r in map(json.loads, open(f))}
    out, seen = [], set()
    for b, pick in picks(a):
        R = [r for r in idx if r['budget'] == b and r['kind'] == 'curve' and int(r['u']) in y]
        cur = G.curve(pick)
        if not R or not cur: continue
        pmin = float(min(R, key=lambda r: y[int(r['u'])])['w_attn'])
        cand = [('pick', G.abits(pick['q']['w']), pick)]
        for j, t in enumerate(np.linspace(pmin, cur[-1][0], a.k)):
            att, ar = min(cur, key=lambda x: abs(x[0] - t)); cand.append((f'gk{j}', att, ar))
        for kind, att, ar in cand:
            if (b, key(ar)) in seen: continue
            seen.add((b, key(ar))); out.append(dict(idx=len(out), arch_json=key(ar), budget=b, kind=kind, w_attn=round(att, 3),
                                                    memory_gib=round(G.mem(ar), 4)))
        print(f'  {b}: proxy-min {pmin:.2f} -> top {cur[-1][0]:.2f}: ' + ' '.join(f"{r['kind']}:{r['w_attn']}" for r in out if r['budget'] == b))
    with open(os.path.join(a.out, 'archs.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    print(f'{len(out)} benchmark candidates -> {a.out}/archs.csv')


def cmd_select(a):
    rows = list(csv.DictReader(open(os.path.join(a.out, 'archs.csv')))); ch = {}
    for r in rows:
        f = glob.glob(os.path.join(a.out, a.measure_dir, f"ruler_{r['idx']}_len*_s*", '**', f'per_example_s{a.seed}.jsonl'), recursive=True)
        if not f: continue
        s = 100 * np.mean([x['score'] for x in map(json.loads, open(f[0]))])
        if r['budget'] not in ch or s > ch[r['budget']]['score']:
            ch[r['budget']] = dict(score=s, kind=r['kind'], idx=r['idx'], w_attn=r['w_attn'])
    json.dump(ch, open(os.path.join(a.out, 'choice.json'), 'w'), indent=1)
    for b, c in sorted(ch.items()): print(f"  {b}: {c['kind']} ({c['w_attn']} attention bits) RULER {c['score']:.1f}")


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['curve', 'kpoints', 'select'])
    p.add_argument('--model'); p.add_argument('--config'); p.add_argument('--picks')
    p.add_argument('--attn_stats'); p.add_argument('--mlp_stats'); p.add_argument('--protocol_stats')
    p.add_argument('--out', required=True)
    p.add_argument('--bin', type=float, default=0.05, help='attention-bit bin width (v2: proxy compared only inside a bin)')
    p.add_argument('--tol', type=float, default=0.01, help='MLP member must use [R*(1-tol), R] of the remaining W memory')
    p.add_argument('--n_curve', type=int, default=12, help='curve points measured on the proxy')
    p.add_argument('--k', type=int, default=3, help='benchmark candidates per budget (besides the pick)')
    p.add_argument('--n_token', type=int, default=16384); p.add_argument('--residual_length', type=int, default=128)
    p.add_argument('--attn_sink', type=int, default=8)
    p.add_argument('--measure_dir', default='m_rot_s1_a100'); p.add_argument('--seed', type=int, default=1)
    a = p.parse_args()
    {'curve': cmd_curve, 'kpoints': cmd_kpoints, 'select': cmd_select}[a.cmd](a)
