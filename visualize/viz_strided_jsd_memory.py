"""Strided JSD loss projected onto the post_search MEMORY-budget axis, per n_token
(the actual deployment cost). Compares the 1st-stage representative product (DOE of
the 2nd-stage archive = per-axis Pareto-front product) vs the 2nd-stage joint search,
both with REAL measured joint JSD. Memory is recomputed per arch per n_token with the
same formula as utils.func.compute_memory (matches post_search logs to ~0.2%).

Outputs (into this dir):
  strided_jsd_vs_memory.png       2x2 (one per n_token): JSD-vs-memory envelopes + deployed pts
  strided_jsd_vs_memory_delta.png the (1st_env - 2nd_env) gap curve over the deploy range
"""
import os, json
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
SS = os.path.join(ROOT, 'save/second_search/2607050141_Llama-3.1-8B-Instruct_joint_hqq_kivi_think_rbf_doe500_it200n50p200_moo3gs-gfu_eps0.3_dk200_st128_pp512_sk8_s0/iter_200.stats')
DEPLOYED = json.load(open('/tmp/claude-9112/-home1-leesangjun/90299fe9-1b8f-411b-896b-ea405dbe14ec/scratchpad/deployed_pts.json'))
CFG = json.load(open(os.path.join(ROOT, 'config/llama.json')))['Llama-3.1-8B-Instruct']
N_DOE = 500; THINK_RESIDUAL = 32; W_GS = 128; RES_LEN = 128; SINK = 8
NTOKENS = [16384, 32768, 65536, 131072]
rng = np.random.default_rng(0)

def compute_memory(arch, config, n_token, w_group_size=W_GS, residual_length=RES_LEN, think_residual=THINK_RESIDUAL, sink=SINK):
    wm = 0
    for linear in config['linear']:
        out_dim, in_dim = map(int, config['linear_shape'][linear])
        lgs = in_dim if w_group_size == -1 else w_group_size
        for bits in arch['q']['w'][linear]:
            wm += out_dim*in_dim*bits//8
            if bits < 16: wm += (in_dim//lgs)*out_dim*4
    wm += int(config['vocab_size'])*int(config['hidden_size'])*4
    wm += int(config['n_norm'])*int(config['hidden_size'])*2
    wm += int(config['max_position_embeddings'])*int(config['head_dim'])*2
    head_dim = int(config['head_dim']); p_arch = arch.get('p', {})
    R = max(int(residual_length), 0) if residual_length else 0; S = max(int(sink), 0); cm = 0
    for target in ['k', 'v']:
        kv_dim = int(config['linear_shape'][config[f'{target}_linear']][0]); n_kv_heads = kv_dim//head_dim
        prune_list = p_arch.get(target, [0]*len(arch['q'][target]))
        for (bits, gs), prune_dim in zip(arch['q'][target], prune_list):
            n = int(n_token); r = min(R, n); s = min(S, n); t = min(int(think_residual), n) if prune_dim > 0 else n
            c = {('fp','full'):0,('fp','pru'):0,('q','full'):0,('q','pru'):0}
            bps = sorted({0, s, n-r, n-t, n})
            for a, b in zip(bps, bps[1:]):
                if b <= a: continue
                is_fp = (a < s) or (a >= n-r); is_full = (a < s) or (a >= n-t)
                c[('fp' if is_fp else 'q', 'full' if is_full else 'pru')] += b-a
            full_dim = n_kv_heads*head_dim; pruned_dim = n_kv_heads*(head_dim-prune_dim)
            def qm(dim):
                m = dim*bits/8
                if bits < 16: m += (dim/gs)*4
                return m
            cm += c[('fp','full')]*full_dim*16/8 + c[('fp','pru')]*pruned_dim*16/8 + c[('q','full')]*qm(full_dim) + c[('q','pru')]*qm(pruned_dim)
    return wm + cm

arc = json.load(open(SS))['archive']
J = np.array([x[1] for x in arc])
doe = np.arange(len(arc)) < N_DOE
archs = [x[0] for x in arc]
MEM = {nt: np.array([compute_memory(a, CFG, nt) for a in archs]) for nt in NTOKENS}
print('memory computed for', len(archs), 'archs x', len(NTOKENS), 'n_tokens')

def lower_env(mem, jsd, grid):
    """best (min) JSD achievable at memory <= g for each g in grid."""
    order = np.argsort(mem); ms = mem[order]; js = jsd[order]
    cummin = np.minimum.accumulate(js)
    out = np.full(len(grid), np.nan)
    for i, g in enumerate(grid):
        k = np.searchsorted(ms, g, side='right') - 1
        if k >= 0: out[i] = cummin[k]
    return out

# ---------- Figure 1: JSD vs memory per n_token ----------
fig, axes = plt.subplots(2, 2, figsize=(15, 11)); axes = axes.ravel()
for ax, nt in zip(axes, NTOKENS):
    mem = MEM[nt]
    dep = np.array(DEPLOYED[str(nt)]); dep = dep[dep[:,0].argsort()]
    lo, hi = dep[:,0].min(), dep[:,0].max()
    grid = np.linspace(lo, hi, 60)
    md, me = doe, ~doe
    ax.scatter(mem[md]/1e9, J[md], s=9, alpha=.30, color='tab:blue')
    ax.scatter(mem[me]/1e9, J[me], s=6, alpha=.15, color='tab:orange')
    ed = lower_env(mem[md], J[md], grid); ee = lower_env(mem[me], J[me], grid)
    ax.plot(grid/1e9, ed, '-', color='tab:blue', lw=2.4, label='1st-stage product (representative) — best JSD')
    ax.plot(grid/1e9, ee, '-', color='tab:orange', lw=2.4, label='2nd-stage joint search — best JSD')
    ax.scatter(dep[:,0]/1e9, dep[:,1], marker='*', s=150, color='red', zorder=5,
               edgecolor='k', lw=.5, label='2nd-stage DEPLOYED (post_search pick)')
    ax.axvspan(lo/1e9, hi/1e9, color='green', alpha=.05)
    ax.set_title(f'n_token = {nt}  (deploy memory {lo/1e9:.2f}–{hi/1e9:.2f} GB)')
    ax.set_xlabel('total memory (GB)'); ax.set_ylabel('measured strided JSD')
    ax.set_yscale('log'); ax.set_xlim((lo-0.15e9)/1e9, (hi+0.15e9)/1e9)
    ax.set_ylim(0.015, 0.7); ax.grid(alpha=.3)
    if nt == NTOKENS[0]: ax.legend(fontsize=8, loc='upper right')
fig.suptitle('Strided JSD vs post_search memory budget: 1st-stage representative product vs 2nd-stage joint search '
             '(Llama-3.1-8B-Instruct)', fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.98])
o1 = os.path.join(HERE, 'strided_jsd_vs_memory.png'); fig.savefig(o1, dpi=130); print('wrote', o1)

# ---------- Figure 2: the gap curve (1st - 2nd) over deploy range ----------
fig2, (axg, axr) = plt.subplots(1, 2, figsize=(15, 5.5))
print('\n=== best-achievable strided JSD over deploy memory range (median over grid) ===')
print(' n_token | 1st(repr) med | 2nd(joint) med | median gap | max gap ')
for nt, col in zip(NTOKENS, ['tab:blue','tab:green','tab:orange','tab:red']):
    mem = MEM[nt]; dep = np.array(DEPLOYED[str(nt)])
    lo, hi = dep[:,0].min(), dep[:,0].max(); grid = np.linspace(lo, hi, 60)
    ed = lower_env(mem[doe], J[doe], grid); ee = lower_env(mem[~doe], J[~doe], grid)
    gap = ed - ee
    axg.plot(grid/1e9, gap, '-', color=col, lw=2, label=f'n_token={nt}')
    # relative
    axr.plot(grid/1e9, 100*gap/np.maximum(ee,1e-6), '-', color=col, lw=2, label=f'n_token={nt}')
    m = ~np.isnan(gap)
    print(f'  {nt:6d} | {np.nanmedian(ed):.4f}        | {np.nanmedian(ee):.4f}        | {np.nanmedian(gap):+.4f}    | {np.nanmax(gap[m]):+.4f}')
for a in (axg, axr):
    a.axhline(0, color='k', lw=.8); a.set_xlabel('total memory (GB)'); a.legend(fontsize=9); a.grid(alpha=.3)
axg.set_ylabel('strided JSD gap  (1st_repr − 2nd_joint)'); axg.set_title('Absolute strided-JSD advantage of 2nd over 1st\n(>0 = joint better; near 0 = no difference)')
axr.set_ylabel('relative gap (%)'); axr.set_title('Relative advantage (%)')
fig2.suptitle('How much does strided JSD differ (1st representative vs 2nd joint) over the post_search memory ranges?', fontsize=12)
fig2.tight_layout(rect=[0, 0, 1, 0.95])
o2 = os.path.join(HERE, 'strided_jsd_vs_memory_delta.png'); fig2.savefig(o2, dpi=130); print('wrote', o2)
