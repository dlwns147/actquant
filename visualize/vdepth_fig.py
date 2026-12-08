"""11-09 figures: why the routing search metric misprices value-cache pruning (analysis inside the FP16 model, no accuracy).
Data: save/vdrift/<m>.jsonl (read energy), save/vattr/<m>.jsonl (removal damage, direct path), save/vattr/<m>_path.jsonl (path tracing),
save/awq_table/2611090200_route/<m>_fisher/fisher.json (head weights). Out: visualize/fig/261109/."""
import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
OUT = 'visualize/fig/261109'; MS = ['Llama-3.1-8B-Instruct', 'Qwen2.5-7B-Instruct']
C1, C2, C3 = '#2a6fdb', '#e07b00', '#5b5b5b'
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.alpha': 0.25, 'lines.linewidth': 2})
rng = np.random.default_rng(0)
def load(p): return [json.loads(l) for l in open(p)] if os.path.exists(p) else []
def split(R): return [r for r in R if r['label'].startswith('gov')], [r for r in R if r['label'].startswith('ruler')]
def band(ax, x, M, c, lab, logy=False):
    m = M.mean(0); b = M[rng.integers(0, len(M), (2000, len(M)))].mean(1); lo, hi = np.quantile(b, [0.025, 0.975], axis=0)
    ax.plot(x, m, color=c, label=lab, marker='o', ms=3); ax.fill_between(x, lo, hi, color=c, alpha=0.18, lw=0)
def A(rs, k): return np.array([r[k] for r in rs], float)

# Figure 1: real damage is flat over depth, the metric's charge is not
fig, ax = plt.subplots(2, 3, figsize=(15, 8.2))
for i, m in enumerate(MS):
    G, U = split(load(f'save/vattr/{m}_path.jsonl'))
    if not G:
        continue
    x = np.arange(len(G[0]['TV']))
    band(ax[i, 0], x, A(G, 'TV'), C1, 'value channels removed'); band(ax[i, 0], x, A(G, 'TK'), C2, 'key channels removed')
    xv = x[:-1]                                    # last layer: no later routing, so the charge for value removal is exactly 0 (not drawable on a log axis)
    band(ax[i, 1], xv, A(G, 'SV')[:, :-1], C1, 'value channels removed'); band(ax[i, 1], x, A(G, 'SK'), C2, 'key channels removed'); ax[i, 1].set_yscale('log')
    cv = A(G, 'SV').mean(0) / A(G, 'TV').mean(0); ck = A(G, 'SK').mean(0) / A(G, 'TK').mean(0); cv[-1] = 0
    for a_ in (ax[i, 1], ax[i, 2]):
        a_.text(0.99, 0.98, 'value removal at the last layer: charge 0', transform=a_.transAxes, ha='right', va='top', fontsize=8, color=C1)
    ax[i, 2].plot(x, np.where(cv > 0, cv, np.nan), color=C1, marker='o', ms=3, label='value channels removed')
    ax[i, 2].plot(x, ck, color=C2, marker='o', ms=3, label='key channels removed'); ax[i, 2].set_yscale('log')
    for l in (0, 16, 27):
        if cv[l] > 0:
            ax[i, 2].annotate(f'{cv[l]:.0f}', (l, cv[l]), textcoords='offset points', xytext=(0, -13), ha='center', fontsize=8, color=C1)
        ax[i, 2].annotate(f'{ck[l]:.0f}', (l, ck[l]), textcoords='offset points', xytext=(0, 6), ha='center', fontsize=8, color=C2)
    ax[i, 0].set_ylabel(f'{m}\n\nreal damage: answer KL to FP16\n(nats per answer token)')
    ax[i, 1].set_ylabel('search metric charge\n(head-weighted routing change)'); ax[i, 2].set_ylabel('charge per nat of real damage')
    for a in ax[i]:
        a.set_xlabel('layer whose dropped channels are removed')
    ax[i, 0].set_ylim(bottom=0)
ax[0, 0].set_title('Real damage to the answers'); ax[0, 1].set_title('What the search metric charges for it'); ax[0, 2].set_title('Charge per unit of real damage')
ax[0, 0].legend(loc='upper left', frameon=False)
fig.suptitle('The search metric charges little for deep-layer damage: real damage stays level across depth, the charge falls about 30-fold\n'
             f'(one layer at a time; 16 search documents x 512 answer tokens, FP16 model, ThinK channel choice at 32 of 128; shaded = 95% bootstrap interval over documents)', fontsize=11)
fig.tight_layout(); fig.savefig(f'{OUT}/1_metric_charge_by_depth.png', dpi=150); plt.close(fig)

# Figure 2: where value-removal damage travels (Llama; documents and RULER answers)
m = MS[0]; P = load(f'save/vattr/{m}_path.jsonl'); Q = load(f'save/vattr/{m}.jsonl')
fig, ax = plt.subplots(1, 2, figsize=(14, 5.6), sharey=False)
for j, (name, sel) in enumerate((('search documents', 'gov'), ('RULER 16K answers', 'ruler'))):
    rs = [r for r in P if r['label'].startswith(sel)]; qs = [r for r in Q if r['label'].startswith(sel)]
    if not rs:
        continue
    x = np.arange(len(rs[0]['TV']))
    band(ax[j], x, A(rs, 'TV'), C1, 'total damage')
    band(ax[j], x, A(rs, 'TVq'), C2, 'with every later layer\'s attention routing held at FP16')
    band(ax[j], x, A(qs, 'D'), C3, 'direct path only (removed output straight to the logits)')
    ax[j].set_title(f'{name} (n = {len(rs)})'); ax[j].set_xlabel('layer where the dropped value channels are removed'); ax[j].set_ylim(bottom=0)
    ax[j].axvspan(15.5, 20.5, color='#999999', alpha=0.12, lw=0); ax[j].text(18, ax[j].get_ylim()[1] * 0.98, 'layers 16-20:\nmost of the\nRULER gap', ha='center', va='top', fontsize=8)
ax[0].set_ylabel('answer KL to FP16 (nats per token)')
h_, l_ = ax[0].get_legend_handles_labels(); fig.legend(h_, l_, loc='lower center', ncol=3, frameon=False, fontsize=9)
fig.suptitle(f'{m}: holding attention routing fixed removes little of the value-removal damage, so it travels through the hidden states, which a routing metric cannot see\n'
             '(direct path alone can exceed the total at late layers: later layers partly repair the removed output)', fontsize=11)
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(f'{OUT}/2_where_value_damage_travels.png', dpi=150); plt.close(fig)

# Figure 3: the search documents are not blind to the dropped value channels
fig, ax = plt.subplots(2, 2, figsize=(14, 8))
for i, m in enumerate(MS):
    G, U = split(load(f'save/vdrift/{m}.jsonl'))
    x = np.arange(len(G[0]['V32']))
    band(ax[i, 0], x, A(G, 'V32'), C1, f'search documents (n = {len(G)})'); band(ax[i, 0], x, A(U, 'V32'), C2, f'RULER 16K answers (n = {len(U)})')
    ax[i, 0].set_ylabel(f'{m}\n\nshare of answer read energy\nin the 32 dropped value channels'); ax[i, 0].set_ylim(bottom=0)
    G, U = split(load(f'save/vattr/{m}.jsonl'))
    band(ax[i, 1], x, A(G, 'T'), C1, 'search documents'); band(ax[i, 1], x, A(U, 'T'), C2, 'RULER 16K answers')
    ax[i, 1].set_ylabel('damage when they are removed\n(answer KL to FP16, nats per token)'); ax[i, 1].set_ylim(bottom=0)
    for a in ax[i]:
        a.set_xlabel('layer')
ax[0, 0].set_title('How much the answers read the dropped channels'); ax[0, 1].set_title('How much the answers pay when they are removed')
ax[0, 0].legend(loc='lower right', frameon=False)
fig.suptitle('The search documents read the dropped value channels as much as RULER answers do, and pay as much or more for their removal at most layers\n'
             '(RULER pays more only at a few late Qwen2.5 layers: 19, 22, 26): the mispricing is not a blind spot of the documents', fontsize=11)
fig.tight_layout(); fig.savefig(f'{OUT}/3_documents_not_blind.png', dpi=150); plt.close(fig)

# Figure 4: the metric's head weights
fig, ax = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={'width_ratios': [3, 1]})
for m in MS[:1]:
    F = np.array(json.load(open(f'save/awq_table/2611090200_route/{m}_fisher/fisher.json'))['F'])
    im = ax[0].imshow(np.log10(F.T), aspect='auto', origin='lower', cmap='Blues')
    cb = fig.colorbar(im, ax=ax[0]); cb.set_label('head sensitivity weight (log10)')
    ax[0].set_xlabel('layer'); ax[0].set_ylabel('query head'); ax[0].set_title(f'{m}: sensitivity weight of each attention head')
    s = F.sum(1); ax[1].barh(np.arange(len(s)), s, color=C1, height=0.8); ax[1].set_ylabel('layer'); ax[1].set_xlabel('sum over heads')
    ax[1].set_title('per layer'); ax[1].grid(axis='y', alpha=0)
    for l in np.argsort(s)[-3:]:
        ax[1].text(s[l], l, f' {s[l]:.0f}', va='center', fontsize=8)
fig.suptitle('The metric is head-wise: a few heads in layers 8-16 and 31 carry most of the weight (the search itself sets precision per layer, not per head)', fontsize=11)
fig.tight_layout(); fig.savefig(f'{OUT}/4_head_weights.png', dpi=150); plt.close(fig)
print('ok')
