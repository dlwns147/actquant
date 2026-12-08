"""Stage-1 search results per weight group (2026-11-01, PROJECT.md section 6 item (68)): every measured config of the stage-1
search (FP16 background) by its group's size-weighted mean bits and stage-1 loss; the members kept in the stage-1 set that
stage 2 composes from; the measured-but-dropped ones; the front (lowest loss at <= cost); MCKP-FP16's part at the 30 budget
cells (smargin panels: its stage-1 loss measured in item (59)(B); JSD panels: its cost only). Absolute values, no deltas.
    python visualize/stage1_coverage.py   (from the search repo) -> visualize/stage1_coverage_{attn,mlp}.png"""
import json, glob, csv, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
AT = 'save/awq_table'; TAG = 'awq_kivi_think_w234k234v234_g128r128_sk8'
CF = {'Llama-3.1-8B-Instruct': 'config/llama.json', 'Qwen2.5-7B-Instruct': 'config/qwen2.json'}
LN = {'attn': ('self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj'), 'mlp': ('mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj')}
key = lambda x: json.dumps(x, sort_keys=True)
for g in ('attn', 'mlp'):
    fig, ax = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    for r, (m, cf) in enumerate(CF.items()):
        cfg = json.load(open(cf))[m]; nu = {n: int(np.prod(cfg['linear_shape'][n])) for n in LN[g]}; tot = sum(nu.values()) * cfg['n_block']
        cost = lambda x: sum(nu[n] * sum(x['q']['w'][n]) for n in LN[g]) / tot
        MK = {}
        for L in (16384, 32768, 65536):
            for row in csv.DictReader(open(glob.glob(f'{AT}/2610150100_{m}_{TAG}_t{L}_mckpfp16/archs.csv')[0])): MK[(L, row['budget'])] = json.loads(row['arch_json'])
        # MCKP's stage-1 (smargin) loss from item (59)(B)
        pg = f'{AT}/2610312250_{m}_profgap'; Mp = json.load(open(f'{pg}/map.json'))
        Q = {x['u']: x['new'] for f in glob.glob(f'{pg}/s1/proxy/smargin_shard*.jsonl') for x in map(json.loads, open(f))}
        mk_pts = [(cost(MK[(e['L'], e['budget'])]), Q.get(e['s1_mckp'])) for e in Mp if e['part'] == g]
        for c_, (setf, lab) in enumerate(((f'{AT}/rescored/2610230100_{m}_{g}_gbg16abs/iter_0.stats', 'smargin search -> current set (gbg16abs)'),
                                          (f'{AT}/rescored/2610310000_{m}_{g}_gjsd/iter_0.stats', 'JSD search -> JSD set (gjsd)'))):
            S = json.load(open(setf)); A = json.load(open(S['rescored_from'])); a = ax[r, c_]
            U = {}
            for e in A['archive']: U.setdefault(key(e[0]), e)
            U = list(U.values()); kept = {key(e[0]) for e in S['archive']}
            cu = np.array([cost(e[0]) for e in U]); ju = np.array([e[1] for e in U]); ku = np.array([key(e[0]) in kept for e in U])
            o = np.argsort(cu); fr = np.minimum.accumulate(ju[o])
            a.scatter(cu[~ku], ju[~ku], s=6, c='#d95f02', alpha=0.5, lw=0, label=f'measured, dropped ({int((~ku).sum())})')
            a.scatter(cu[ku], ju[ku], s=6, c='#1f77b4', alpha=0.5, lw=0, label=f'kept in the set ({int(ku.sum())})')
            a.step(cu[o], fr, where='post', c='k', lw=1.2, label='front (lowest loss at <= cost)')
            cs = np.sort(np.unique(np.round(cu[ku], 4))); gp = np.diff(cs); big = np.flatnonzero(gp > 0.1)
            for i in big: a.axvspan(cs[i], cs[i + 1], color='0.85', zorder=0, label='no set member (gap > 0.1 bit)' if i == big[0] else None)
            if c_ == 0:
                xs = [p[0] for p in mk_pts if p[1] is not None]; ys = [p[1] for p in mk_pts if p[1] is not None]
                a.scatter(xs, ys, marker='x', s=40, c='#d62728', lw=1.5, label="MCKP-FP16's part (its stage-1 loss)", zorder=5)
            else:
                yl = np.percentile(ju, 0.5) if len(ju) else 0
                a.plot([p[0] for p in mk_pts], [ju.min() * 0.92] * len(mk_pts), '|', c='#d62728', ms=12, mew=1.5, label="MCKP-FP16's part cost (not measured here)")
            a.set_yscale('log'); a.set_xlabel(f'{g} mean bits (size-weighted)'); a.set_ylabel(f"stage-1 loss ({A['protocol']['loss_func']}, FP16 background)")
            a.set_title(f'{m.split("-Instruct")[0]} {g}: {lab}', fontsize=10); a.grid(alpha=0.25); a.legend(fontsize=7, loc='upper right')
    out = f'visualize/stage1_coverage_{g}.png'; fig.savefig(out, dpi=130); print('->', out)
