"""DOES THE KV STAGE-1 SEARCH MATTER? (user 11-01: "does kv search really matter? visualize them").
Absolute values only, every budget shown separately. Two figures:
  kv_search_front.png  -- the KV stage-1 search on its own loss: archive + front of the log-target JSD KV search (latest saved
                          iteration) and of the raw-target arm, vs MCKP-FP16's KV parts (kvjsd_gap.json), JSD vs eff_kvbits.
  kv_does_it_matter.png -- (a) how much of the stage-2 objective each part carries (objective with that part's quantization
                          error removed, median over configs: wshare_judge / kshare_judge); (b) the KV cache's share of total
                          memory in our finals per length and budget; (c) RULER@16K seed 0 of the final (base) and its
                          equal-memory KV re-allocations (K <-> V bits, K <-> V channels, bits <-> channels; kvsplit pools);
                          (d) the same at 64K (K <-> V bits, K <-> V channels; kvshare pools).
    python visualize/viz_kv_matters.py   (login node, from the search repo)"""
import os, sys, json, csv, glob, types, numpy as np
TW = '/home1/leesangjun/cpu_jobs/actquant_twin'
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, TW); os.environ['MODE'] = 'none'
src = open(f'{TW}/placement_twin.py').read(); exec(src[:src.index("if MODE == 'mk':")])
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
VZ = '/home1/leesangjun/SJ/actquant/search/visualize'; SH = {'Llama-3.1-8B-Instruct': 'Llama-3.1-8B', 'Qwen2.5-7B-Instruct': 'Qwen2.5-7B'}
G = json.load(open(f'{TW}/kvjsd_gap.json'))

# ---------- figure 1: the KV search on its own loss ----------
fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
for a, m in zip(ax, CF):
    for tag, pat, col, ls in (('JSD KV search, log target (adopted)', f'save/search/think/2611010955_{m}_eff_kvbits_*_plogy_rbf', '#2b6cb0', '-'),
                              ('JSD KV search, raw target (cancelled)', f'save/search/think/2611010604_{m}_eff_kvbits_*_bg16', '#9aa5b1', '--')):
        d = sorted(glob.glob(pat))[-1]; its = sorted(int(f.split('_')[-1].split('.')[0]) for f in glob.glob(f'{d}/iter_*.stats')); it = its[-1]
        A = np.array([[e[2], e[1]] for e in json.load(open(f'{d}/iter_{it}.stats'))['archive']])
        if ls == '-': a.scatter(A[:, 0], A[:, 1], s=3, c='#c9d6e8', zorder=1, label=f'log-target archive (n {len(A)})')
        o = np.argsort(A[:, 0]); fr = np.minimum.accumulate(A[o, 1])
        a.step(A[o, 0], fr, where='post', color=col, ls=ls, lw=1.8, zorder=3, label=f'{tag}: front, iteration {it}')
    P = G[m]; a.scatter([p['c'] for p in P], [p['J_mckp'] for p in P], s=28, c='#d4682a', marker='s', zorder=4, label='MCKP-FP16 KV parts (knapsack baseline)')
    a.set_yscale('log'); a.set_xlabel('effective KV bits'); a.set_ylabel('KV stage-1 loss (JSD, FP16 weights)'); a.set_title(SH[m]); a.grid(alpha=.3)
    a.legend(fontsize=7.5, loc='upper right')
fig.suptitle('KV stage-1 search vs the knapsack baseline on the search\'s own loss (lower is better)', fontsize=11)
fig.tight_layout(); fig.savefig(f'{VZ}/kv_search_front.png', dpi=150); print('->', f'{VZ}/kv_search_front.png')

# ---------- figure 2: does it matter downstream ----------
fig, ax = plt.subplots(2, 2, figsize=(14, 9.5)); a1, a2, a3, a4 = ax.ravel()
W, K = json.load(open(f'{TW}/wshare_judge.json')), json.load(open(f'{TW}/kshare_judge.json'))
parts = [('MLP weights', lambda m: W[m]['mlp16']['median_abs']), ('attention weights', lambda m: W[m]['attn16']['median_abs']),
         ('K cache', lambda m: K[m]['k0']['median_abs']), ('V cache', lambda m: K[m]['v0']['median_abs'])]
x = np.arange(len(parts))
for j, (m, col) in enumerate(zip(CF, ('#2b6cb0', '#c05621'))):
    v = [f(m) for _, f in parts]; b = a1.bar(x + (j - .5) * .38, v, .36, color=col, label=SH[m])
    for xi, vi in zip(x + (j - .5) * .38, v): a1.text(xi, vi + .8, f'{vi:.1f}', ha='center', fontsize=8)
a1.set_xticks(x); a1.set_xticklabels([p for p, _ in parts]); a1.set_ylabel('% of the stage-2 objective removed\nwhen that part is made exact (median)')
a1.set_title('(a) what the deployed objective is made of'); a1.legend(fontsize=8); a1.grid(alpha=.3, axis='y')
LS = (16384, 32768, 65536, 131072); cl = dict(zip(LS, ('#9ecae1', '#4292c6', '#08519c', '#08306b')))
for m, mk in zip(CF, ('o', 's')):
    cfg = json.load(open(CF[m]))[m]
    for L in LS:
        P = picks(m, L, OURS)
        if not P: continue
        xs, ys = [], []
        for b in sorted(P, key=float):
            y = json.loads(P[b]) if isinstance(P[b], str) else P[b]
            tot = get_net_info(y, cfg, {'w': 128, 'k': 128, 'v': 128}, n_token=L, residual_length=128, attn_sink=8)['memory']
            w0 = get_net_info(y, cfg, {'w': 128, 'k': 128, 'v': 128}, n_token=0, residual_length=128, attn_sink=8)['memory']
            xs.append(tot / 2 ** 30); ys.append(100 * (tot - w0) / tot)
        a2.plot(xs, ys, marker=mk, ms=4, color=cl[L], ls='-' if m.startswith('Llama') else ':', label=f'{SH[m]} {L // 1024}K')
a2.set_xlabel('budget (total memory, GiB)'); a2.set_ylabel('KV cache share of total memory (%)'); a2.set_title('(b) how much of the memory is KV cache (our finals)')
a2.legend(fontsize=7, ncol=2); a2.grid(alpha=.3)
MV = {'v->k': ('V bits -> K bits', '#2b6cb0'), 'k->v': ('K bits -> V bits', '#63b3ed'), 'vdim->kdim': ('V channels -> K channels', '#c05621'),
      'kdim->vdim': ('K channels -> V channels', '#f6ad55'), 'kbits->kdim': ('K bits -> K channels', '#276749'), 'kdim->kbits': ('K channels -> K bits', '#68d391'),
      'vbits->vdim': ('V bits -> V channels', '#6b46c1'), 'vdim->vbits': ('V channels -> V bits', '#b794f4')}
for a, L, pfx, sub in ((a3, 16384, '2610220100', 'kvsplit'), (a4, 65536, '2610090900', 'kvshare')):
    off = 0; ticks = []; seen = set()
    for m in CF:
        D = glob.glob(f'{AT}/{pfx}_{m}_{TAG}_t{L}_{sub}')[0]; R = list(csv.DictReader(open(f'{D}/archs.csv')))
        P = picks(m, L, 'moo4_sm' if m.startswith('Llama') else 'moo4_reg')   # the bases were the then-current finals
        bud = sorted({r['budget'] for r in R}, key=float)
        for i, b in enumerate(bud):
            rows = [r for r in R if r['budget'] == b]; base = None
            br = [r for r in rows if r['move'] == 'base']
            if br: base = s0(m, json.loads(br[0]['arch_json']), L)
            if base is None and b in P: base = s0(m, json.loads(P[b]) if isinstance(P[b], str) else P[b], L)
            xc = off + i
            if base: a.scatter([xc], [acc(base)], marker='_', s=420, c='k', zorder=4, label=None if 'base' in seen else 'base (the final then)'); seen.add('base')
            for r in rows:
                if r['move'] == 'base': continue
                v = ruler_per_ex(D, 'm_rot_a100', r['idx'], L, 0)
                if not v: continue
                nm, col = MV[r['move']]; a.scatter([xc + .18], [acc(v)], s=22, c=col, zorder=3, label=None if r['move'] in seen else nm); seen.add(r['move'])
            ticks.append((xc, f'{SH[m][:5]}\n{b}'))
        off += len(bud) + 1
    a.set_xticks([t for t, _ in ticks]); a.set_xticklabels([l for _, l in ticks], fontsize=7); a.set_ylabel(f'RULER@{L // 1024}K seed 0 (%)'); a.grid(alpha=.3)
    a.set_title(f'({"c" if L == 16384 else "d"}) {L // 1024}K: the final vs its equal-memory KV re-allocations'); a.legend(fontsize=7, ncol=2, loc='lower right')
fig.tight_layout(); fig.savefig(f'{VZ}/kv_does_it_matter.png', dpi=150); print('->', f'{VZ}/kv_does_it_matter.png')
