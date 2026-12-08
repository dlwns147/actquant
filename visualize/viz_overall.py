"""Overall results as of the run date (user 11-05: 'visualize the overall results'). Every number is read from the saved artefacts; absolute
values per arm side by side, per budget, no plotted differences. Run from the search repo on the login node:
    python visualize/viz_overall.py
  fig/<YYMMDD>/overall_1_standing.png        RULER per budget (ours vs knapsack vs previous final) + the 6 Llama losses by task family
  fig/<YYMMDD>/overall_2_axes_over_memory.png  each axis of good and bad configs per context length and model (best_worst.py law, lenbudget first)
  fig/<YYMMDD>/overall_3_axis_impact.png     table: each compression axis alone on the search loss and every benchmark measured so far
  fig/<YYMMDD>/overall_4_search_metric.png   why the search loss misses them: order, prices, family agreement, candidate metrics
    python visualize/viz_overall.py s1  -> overall_5_qwen3_first_search.png, overall_6_qwen3_allocation.png
    python visualize/viz_overall.py why -> overall_7_decode_metric.png, overall_8_why_winners_win.png"""
import csv, glob, json, os, sys, time, types
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(REPO)
TW = '/home1/leesangjun/SJ/actquant/twin'; FIG = os.path.join(REPO, 'visualize', 'fig', time.strftime('%y%m%d')); os.makedirs(FIG, exist_ok=True)   # figures are kept by date
sys.path.insert(0, TW); sys.modules.setdefault('torch', types.ModuleType('torch'))
ns = {}; os.environ['MODE'] = 'none'; ps = open(f'{TW}/placement_twin.py').read(); exec(ps[:ps.index("if MODE == 'mk':")], ns)
from labset import ruler_per_ex
AT, TAG, ARM = ns['AT'], ns['TAG'], 'moo4_jsdlog'
OURS, KNAP, PREV_C, INK, MUTE, GRID = '#2a78d6', '#eb6834', '#4d4b46', '#0b0b0b', '#6b6b66', '#e4e3df'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': '#9a9994', 'axes.labelcolor': INK, 'xtick.color': MUTE, 'ytick.color': MUTE, 'axes.spines.top': False, 'axes.spines.right': False})
FAM = {**{t: 'retrieval' for t in ('niah_single_1', 'niah_single_2', 'niah_single_3', 'niah_multikey_1', 'niah_multikey_2', 'niah_multikey_3', 'niah_multivalue', 'niah_multiquery')},
       'ruler_vt': 'tracing', 'ruler_cwe': 'aggregation', 'ruler_fwe': 'aggregation', 'ruler_qa_squad': 'QA', 'ruler_qa_hotpot': 'QA'}
LM, QW = 'Llama-3.1-8B-Instruct', 'Qwen2.5-7B-Instruct'; Q3 = 'Qwen3-8B'
if len(sys.argv) > 1 and sys.argv[1] == 'tokens':
    # python visualize/viz_overall.py tokens -> fig/<YYMMDD>/overall_9_why_the_loss_misses.png, from twin/ruler_loss_box.json, ruler_loss_why.json, inbox_sign.json
    B = json.load(open(f'{TW}/ruler_loss_box.json')); W = json.load(open(f'{TW}/ruler_loss_why.json')); S = json.load(open(f'{TW}/inbox_sign.json'))
    fig = plt.figure(figsize=(14.5, 6.6)); gs = fig.add_gridspec(2, 2, width_ratios=[1.35, 1], height_ratios=[1, 1], left=.015, right=.985, top=.84, bottom=.09, hspace=.42, wspace=.1)
    fig.text(.015, .95, 'The search loss prices the K cache far above what answer tokens do, so memory goes to K instead of attention', fontsize=14, weight='bold', color=INK)
    fig.text(.015, .905, 'Same loss on different tokens. Running prose (what the search scores) against the tokens of RULER answers, Llama.', fontsize=10, color=MUTE)
    ax = fig.add_subplot(gs[:, 0]); ax.axis('off'); ax.set_title('Each axis alone: loss on prose, loss on answer tokens, RULER points lost', loc='left', fontsize=10.5, color=INK, pad=4)
    ROW = [('attnW 3', 'Attention weights, 3 bits'), ('q_proj2b 2', 'Query weights, 2 bits'), ('o_proj2b 2', 'Output weights, 2 bits'), ('mlpW 3', 'MLP weights, 3 bits'), ('Kbits 2', 'K cache, 2 bits'), ('Kprune 32', 'K cache, 32 channels pruned'), ('Kgroup2b 32', 'K cache, group size 32'), ('Vbits 2', 'V cache, 2 bits'), ('Vprune 32', 'V cache, 32 channels pruned'), ('Vgroup2b 32', 'V cache, group size 32')]
    r16, r32 = W['rows 16384'], W['rows 32768']; cells = [[n, f"{1e3 * r16[k]['J']:.1f}", f"{1e3 * r16[k]['rl']:.1f}", f"{1e3 * r32[k]['rl']:.1f}", f"{r16[k]['drop']:.2f}", f"{r32[k]['drop']:.2f}"] for k, n in ROW]
    t = ax.table(cellText=cells, colLabels=['Compressed axis', 'Prose\nloss ×10⁻³', 'Answer-token\nloss ×10⁻³, 16K', 'Answer-token\nloss ×10⁻³, 32K', 'RULER points\nlost, 16K', 'RULER points\nlost, 32K'], cellLoc='center', loc='upper center', colWidths=[.32, .13, .15, .15, .125, .125])
    t.auto_set_font_size(False); t.set_fontsize(9.5); t.scale(1, 1.95)
    for (i, j), c in t.get_celld().items():
        c.set_edgecolor(GRID); c.set_linewidth(.6)
        if i == 0: c.set_facecolor('#f3f2ee'); c.set_height(.105); c.set_text_props(weight='bold', fontsize=8.8)
        elif ROW[i - 1][0][0] == 'K': c.set_facecolor('#fdeee6')
        if j == 0 and i > 0: c.get_text().set_ha('left'); c._loc = 'left'
    a_ = r16['attnW 3']; k_ = r16['Kbits 2']; kp, vp = r16['Kprune 32'], r16['Vprune 32']
    ax.text(.01, .085, f"K 2 bits against attention 3 bits: {k_['J'] / a_['J']:.2f} on prose, {k_['rl'] / a_['rl']:.2f} on answer tokens, {k_['drop'] / a_['drop']:.2f} on RULER points.\nK pruned against V pruned: {kp['J'] / vp['J']:.2f} on prose, {kp['rl'] / vp['rl']:.2f} on answer tokens, {kp['drop'] / vp['drop']:.2f} on RULER points (16K).\nThe other prose corpora and the decode path price K the same way, so this is running text, not one corpus.", transform=ax.transAxes, fontsize=9.3, color=INK, va='top', linespacing=1.5)
    ax = fig.add_subplot(gs[0, 1]); cl = [('Llama-3.1-8B-Instruct 16384', 'Llama 16K'), ('Llama-3.1-8B-Instruct 32768', 'Llama 32K')]; x = np.arange(2); wd = .25
    for n_, (lab, f_, c_) in enumerate((('Search loss', lambda v: v['J'], OURS), ('Loss on answer tokens', lambda v: v['share']['rl'][0], '#0f8a6a'), ('RULER score, other items', lambda v: v['share']['score'][0], PREV_C))):
        v_ = [100 * f_(B[k]) for k, _ in cl]; bb = ax.bar(x + (n_ - 1) * wd, v_, wd - .02, color=c_, label=lab)
        for r_, q_ in zip(bb, v_): ax.text(r_.get_x() + r_.get_width() / 2, q_ + 1, f'{q_:.0f}', ha='center', fontsize=9, color=INK)
    ax.set_xticks(x); ax.set_xticklabels([n for _, n in cl]); ax.set_ylim(40, 108); ax.set_ylabel('Clear pairs won (%)'); ax.legend(frameon=False, fontsize=8.5, ncol=3, loc='upper left', columnspacing=1, handlelength=1.2); ax.spines[['top', 'right']].set_visible(False)
    ax.set_title('Inside a budget: which metric picks the better of two configs', loc='left', fontsize=10.5, color=INK)
    ax = fig.add_subplot(gs[1, 1]); ax.axis('off'); ax.set_title('At equal memory: rank correlation with RULER and with lower loss', loc='left', fontsize=10.5, color=INK, pad=4)
    cells = [[c.replace('Qwen2', 'Qwen2.5'), f"{S[c]['attn']['ruler']:+.2f}", f"{S[c]['attn']['loss']:+.2f}", f"{S[c]['keff']['ruler']:+.2f}", f"{S[c]['keff']['loss']:+.2f}"] for c in S]
    t = ax.table(cellText=cells, colLabels=['', 'Attention bits\nvs RULER', 'Attention bits\nvs lower loss', 'K effective bits\nvs RULER', 'K effective bits\nvs lower loss'], cellLoc='center', loc='upper center', colWidths=[.2, .2, .2, .2, .2]); t.auto_set_font_size(False); t.set_fontsize(9.5); t.scale(1, 1.8)
    for (i, j), c in t.get_celld().items():
        c.set_edgecolor(GRID); c.set_linewidth(.6)
        if i == 0: c.set_facecolor('#f3f2ee'); c.set_height(.26); c.set_text_props(weight='bold', fontsize=8.8)
        elif j in (3, 4): c.set_facecolor('#fdeee6')
    fig.text(.015, .025, 'Loss on answer tokens is cross-fitted: measured on half the items, judged on the other half. It is a diagnosis; RULER stays out of the search. 15 lowest-loss configs per budget, clear = paired 95 % CI excludes 0.', fontsize=8.6, color=MUTE)
    fig.savefig(f'{FIG}/overall_9_why_the_loss_misses.png', dpi=170, facecolor='white'); print(FIG); sys.exit()
if len(sys.argv) > 1 and sys.argv[1] == 'why':
    # python visualize/viz_overall.py why -> fig/<YYMMDD>/overall_7_decode_metric.png (decode-path metric against the search loss, per budget; from twin/metric_select.py box),
    # overall_8_why_winners_win.png (tables: failure types in the answers, explanations tested, attention's price per aggregator; from twin/matched_judge.py tokens, place, align and twin/axis_impact.py rateagg). User 11-06: 'visualize the results'.
    DEC = '#0f8a6a'; DB = json.load(open(f'{TW}/decode_box.json'))[f'{LM} 16384']; pk = [p for p in DB['picks'] if p[8]]; bud = [float(p[0]) for p in pk]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(14, 5.4), gridspec_kw=dict(width_ratios=[1.35, 1, 1]))
    a.errorbar(bud, [p[2] for p in pk], yerr=[p[7] for p in pk], color=OURS, marker='o', ms=6, lw=2, capsize=2, label='Lowest search loss'); a.errorbar(bud, [p[1] for p in pk], yerr=[p[6] for p in pk], color=DEC, marker='s', ms=6, lw=2, capsize=2, label='Lowest decode-path metric')
    for p in pk:
        if abs(p[3]) > p[4]: a.annotate('clearly different', (float(p[0]) + (.06 if float(p[0]) < 4.3 else 0), max(p[1], p[2]) + (0 if float(p[0]) < 4.3 else 5)), ha='left' if float(p[0]) < 4.3 else 'center', fontsize=8.5, color=INK)
    a.set_xlabel('Memory budget (GiB)'); a.set_ylabel('RULER score'); a.set_title('Score of each pick, per budget', loc='left', fontsize=10.5, color=INK); a.grid(axis='y', color=GRID, lw=.7)
    F_ = [('All tasks', dict(decode=DB['decode'], J=DB['J'], n=DB['n']))] + [(n, DB['family'][k]) for n, k in (('Retrieval', 'retrieval'), ('Tracing', 'tracing'), ('Aggregation', 'aggregation'), ('Question answering', 'qa'))]; ys = np.arange(len(F_))[::-1]
    b.barh(ys + .19, [100 * f['J'] for _, f in F_], height=.34, color=OURS); b.barh(ys - .19, [100 * f['decode'] for _, f in F_], height=.34, color=DEC)
    for y, (_, f) in zip(ys, F_): b.text(100 * f['J'] + 1, y + .19, f"{100 * f['J']:.0f}", va='center', fontsize=8.5, color=INK); b.text(100 * f['decode'] + 1, y - .19, f"{100 * f['decode']:.0f}", va='center', fontsize=8.5, color=INK)
    b.set_yticks(ys); b.set_yticklabels([f"{n}\n{f['n']} pairs" for n, f in F_]); b.axvline(50, color=MUTE, lw=1, ls=':'); b.text(51, -.62, 'coin toss', ha='left', fontsize=8, color=MUTE); b.set_ylim(-.75, len(F_) - .5); b.set_xlim(0, 100); b.set_xlabel('Share of clearly different pairs won (%)'); b.set_title('Which metric orders clear pairs correctly', loc='left', fontsize=10.5, color=INK); b.tick_params(length=0)
    bm = min(DB['box'], key=float); X_ = np.array(DB['box'][bm]); c.scatter(X_[:, 0], X_[:, 2], s=38, color='#b9b8b2', zorder=2); i0, i1 = X_[:, 0].argmin(), X_[:, 1].argmin(); c.scatter(*X_[i0, [0, 2]], s=90, color=OURS, zorder=3); c.scatter(*X_[i1, [0, 2]], s=90, color=DEC, marker='s', zorder=3)
    c.set_xlabel('Search loss'); c.set_ylabel('RULER score'); c.set_title(f'The 15 lowest-loss configs at {bm} GiB', loc='left', fontsize=10.5, color=INK); c.grid(color=GRID, lw=.7)
    fig.suptitle('Llama 16K: the decode-path metric picks no better than the search loss overall; it wins clearly only at the smallest budget', x=0.01, ha='left', fontsize=13, fontweight='bold')
    fig.legend(handles=[plt.Line2D([], [], color=OURS, marker='o', lw=2, ms=7, label='Search loss: lowest loss, or the lower of a pair'), plt.Line2D([], [], color=DEC, marker='s', lw=2, ms=7, label='Decode-path metric: lowest value, or the lower of a pair')], frameon=False, loc='upper left', bbox_to_anchor=(0.005, 0.945), ncol=2, fontsize=9.5)
    fig.text(0.01, 0.012, f"The 15 lowest-loss configs of each budget, knapsack-derived excluded, RULER seed 0; error bars show the 95 % item interval. The metric needs a clear gain at 3 of 4 cells (Llama and Qwen2.5, 16K and 32K).\nThis is one cell: gain {100 * (DB['decode'] - DB['J']):+.1f} points of share, interval [{100 * DB['ci'][0]:+.0f}, {100 * DB['ci'][1]:+.0f}]. The other three are still running.", fontsize=8.5, color=MUTE)
    fig.tight_layout(rect=(0, 0.075, 1, 0.885), w_pad=2.5); fig.savefig(f'{FIG}/overall_7_decode_metric.png', dpi=150); plt.close(fig)
    TK = json.load(open(f'{TW}/matched_tokens.json')); PL = json.load(open(f'{TW}/matched_place.json')); AL = json.load(open(f'{TW}/matched_align.json')); RA = json.load(open(f'{TW}/axis_rateagg.json'))
    def table(a, title, cols, rows, widths, header=None, pad=0):
        # plain table of values: first column left-aligned row names, the rest centred; optional group header above the column names
        a.axis('off'); a.set_xlim(0, sum(widths)); n = len(rows); top = n + 1 + (1 if header else 0); a.set_ylim(-.15 - pad, top + 1.05); a.text(0, top + .55, title, fontsize=11, fontweight='bold', color=INK, va='center'); x = np.r_[0, np.cumsum(widths)]; yh = n + .5
        if header:
            for lab, c0, c1 in header:
                a.text((x[c0] + x[c1]) / 2, n + 1.14, lab, ha='center', va='bottom', fontsize=9.5, fontweight='bold', color=INK); a.plot([x[c0] + .1, x[c1] - .1], [n + 1.05, n + 1.05], color='#9a9994', lw=.8)
        for j, t in enumerate(cols): a.text(0 if j == 0 else (x[j] + x[j + 1]) / 2, yh, t, ha='left' if j == 0 else 'center', va='center', fontsize=9, color=MUTE)
        a.plot([0, x[-1]], [n, n], color='#9a9994', lw=.9)
        for r, row in enumerate(rows):
            y = n - r - .5
            for j, t in enumerate(row): a.text(0 if j == 0 else (x[j] + x[j + 1]) / 2, y, t, ha='left' if j == 0 else 'center', va='center', fontsize=9.5, color=INK)
            if r < n - 1: a.plot([0, x[-1]], [n - r - 1, n - r - 1], color=GRID, lw=.7)
    fig = plt.figure(figsize=(14, 8.3)); gs = fig.add_gridspec(2, 2, height_ratios=[1.12, 1], width_ratios=[1.12, 1], hspace=.14, wspace=.08); a = fig.add_subplot(gs[0, :]); b = fig.add_subplot(gs[1, 0]); c = fig.add_subplot(gs[1, 1])
    WHO = dict(K='knapsack', P='previous final'); M_ = (('RULER', '.1f'), ('vt n vars', '.2f'), ('cwe dupl', '.0f'), ('cwe abandon', '.0f')); rows = []
    for k, v in TK.items():
        L_, b_ = k.split(); rows.append([f"{int(L_) // 1024}K, {b_} GiB, winner {WHO[v['who']]}"] + [format(v[w][m], f) for m, f in M_ for w in ('winner', 'ours', 'matched')])
    table(a, 'What the answers look like at the budgets we can match', ['Budget'] + ['Winner', 'Ours', 'Matched'] * 4, rows, [3.4] + [.8] * 12, header=[('RULER score', 1, 4), ('Tracing: variables listed\n(of 5)', 4, 7), ('Aggregation: answers\nrepeating a word (of 50)', 7, 10), ('Aggregation: answers\nignoring the context (of 50)', 10, 13)])
    r0 = PL['rho']; r2 = AL['rho']; rows = [['Part totals only', f"{PL['sign0']}", f"{PL['sum0']:+.2f}", f"{r0['16384'][0]:.2f}", f"{r0['32768'][0]:.2f}"], ['+ placement by depth and linear', f"{PL['sign']}", f"{PL['sum']:+.2f}", f"{r0['16384'][1]:.2f}", f"{r0['32768'][1]:.2f}"], ['+ lining up parts by layer', f"{AL['sign']}", f"{AL['sum']:+.2f}", f"{r2['16384'][1]:.2f}", f"{r2['32768'][1]:.2f}"]]
    table(b, f"Explanations of the gap, on our searched configs (actual total {PL['obs']:+.2f} over 6 losses)", ['Model', 'Right sign, of 6', 'Predicted total', 'Rank corr., 16K', 'Rank corr., 32K'], rows, [3.1, 1.2, 1.2, 1.2, 1.2], pad=1)
    AG = (('Mean JSD (current)', 'mean JSD'), ('Square root of JSD', 'mean sqrt JSD'), ('Top-5 total variation', 'top-5 total variation'), ('Flip rate', 'flip rate')); fm = lambda v: f"{v:.1f}" if v < 20 else f'{v:.0f}'
    rows = [[n] + [f"{fm(RA[f'{e} {k}']['R'])} [{fm(RA[f'{e} {k}']['lo'])}, {fm(RA[f'{e} {k}']['hi'])}]" for e in ('RULER', 'HELMET', 'LongBench')] for n, k in AG]
    table(c, "Attention's price against other parts, by metric (1 = priced right)", ['Metric', 'RULER', 'HELMET', 'LongBench'], rows, [2.2, 1.45, 1.55, 1.55])
    fig.suptitle('The losses show up in the answers, but placement, layer alignment and token weighting do not explain them', x=0.012, ha='left', fontsize=13, fontweight='bold')
    fig.text(0.012, 0.012, 'Llama. Matched = mean of the 5 searched configs nearest the winner in memory per part. Rank correlation = held-out order within a budget, fitted on the other length.\nPrice = points lost per unit of metric, attention rows over the other parts, from single-axis runs, with 95 % intervals in brackets.', fontsize=8.5, color=MUTE)
    fig.subplots_adjust(left=.012, right=.988, top=.93, bottom=.065); fig.savefig(f'{FIG}/overall_8_why_winners_win.png', dpi=150); plt.close(fig)
    print('figures in', FIG); sys.exit()
if len(sys.argv) > 1 and sys.argv[1] == 's1':
    # python visualize/viz_overall.py s1 -> fig/<YYMMDD>/overall_5_qwen3_first_search.png (loss against bits per part + configs measured per round, three models),
    # overall_6_qwen3_allocation.png (table: where the best configs put their bits, by part, depth and budget). User 11-06: 'visualize the qwen3 1st search results'.
    import pickle
    from utils.func import get_net_info
    Q3C, LC, QC = '#0f8a6a', OURS, KNAP; MS = ((Q3, 'Qwen3-8B', Q3C, 'config/qwen3.json'), (LM, 'Llama-3.1-8B', LC, 'config/llama.json'), (QW, 'Qwen2.5-7B', QC, 'config/qwen2.json')); GS = dict(w=128, k=[[32, 64, 128], [32, 64, 128], [128]], v=[[32, 64, 128], [32, 64, 128], [128]])
    PARTS = (('attn', 'Attention weights', 'attn_wbits', 'gattn_bg16_plogy_rbf'), ('mlp', 'MLP weights', 'mlp_wbits', 'gmlp_bg16_plogy_rbf'), ('kv', 'KV cache', None, None))
    def s1dir(m, g, pat):
        if g == 'kv': return glob.glob(f"save/search/think/{'26110*' if m == Q3 else '2611010955'}_{m}_eff_kvbits_*_plogy_rbf")[0]
        return glob.glob(f"save/search/think/{'26110*' if m == Q3 else '261101153*'}_{m}_wbits_*_{pat}")[0]
    CACHE = os.environ.get('S1VIZ_CACHE', f'{TW}/s1viz.pkl')
    if os.path.exists(CACHE): D = pickle.load(open(CACHE, 'rb'))
    else:
        D = {}
        for m, _, _, cf in MS:
            cfg = json.load(open(cf))[m]
            for g, _, bk, pat in PARTS:
                d = s1dir(m, g, pat); U = {}
                for e in json.load(open(f'{d}/iter_200.stats'))['archive']: U.setdefault(json.dumps(e[0], sort_keys=True), e)
                U = list(U.values()); b = np.array([get_net_info(e[0], cfg, GS, n_token=0, residual_length=128, attn_sink=8)[bk] for e in U]) if bk else np.array([e[2] for e in U]); j = np.array([e[1] for e in U]); pr = []
                for it in (30, 60, 90, 120, 150, 180):
                    f = f'{d}/iter_{it}.stats'
                    if os.path.exists(f): pr.append((it, len({json.dumps(e[0], sort_keys=True) for e in json.load(open(f))['archive']})))
                pr.append((200, len(U))); D[m, g] = dict(b=b, j=j, pr=pr, arch=[e[0] for e in U] if m == Q3 else None); print(m, g, len(U), flush=True)
        pickle.dump(D, open(CACHE, 'wb'))
    A_ = list(csv.DictReader(open(f'{AT}/2611050500_{Q3}_axis_impact/archs.csv'))); J2 = {str(x['u']): x['new'] for f in glob.glob(f'{AT}/2611050500_{Q3}_axis_impact/proxy_r16/*.jsonl') for x in map(json.loads, open(f))}; IX = {(r['axis'], r['level']): r['idx'] for r in A_}; CQ = json.load(open('config/qwen3.json'))[Q3]
    def envelope(b, j):
        o = np.argsort(b); return b[o], np.minimum.accumulate(j[o])
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.4), gridspec_kw={'height_ratios': [1.7, 1]})
    for c, (g, name, bk, _) in enumerate(PARTS):
        a = ax[0, c]; q = D[Q3, g]; a.scatter(q['b'], q['j'], s=3, color=Q3C, alpha=0.10, linewidths=0, rasterized=True, label='Qwen3-8B, every config measured')
        x, y = envelope(q['b'], q['j']); a.step(x, y, where='post', color=Q3C, lw=2.4, label='Qwen3-8B, best at each size', zorder=3)   # one model only: each model's loss is to its own teacher (user 11-06)
        if bk:
            ax_ = 'attnW' if g == 'attn' else 'mlpW'; ux = [get_net_info(json.loads(next(r for r in A_ if r['idx'] == IX[ax_, l])['arch_json']), CQ, GS, n_token=0, residual_length=128, attn_sink=8)[bk] for l in ('2', '3', '4')]; uy = [J2[IX[ax_, l]] for l in ('2', '3', '4')]
            a.scatter(ux, uy, s=46, facecolors='white', edgecolors=INK, linewidths=1.3, zorder=5, label='Qwen3-8B, uniform 2 / 3 / 4 bits (4K-window loss)')
        a.set_yscale('log'); a.set_xlabel('bits per weight in this part, with overhead' if bk else 'effective bits per KV entry'); a.grid(alpha=.5, color=GRID, lw=.7); a.set_title(name, loc='left', fontsize=11, fontweight='bold')
        if c == 0: a.set_ylabel('search loss to the uncompressed model (JSD, log scale)')
        if c == 0: H_, L_ = a.get_legend_handles_labels()
        a = ax[1, c]; end = []
        for m, lab, col, _ in MS:
            it, n = zip(*D[m, g]['pr']); a.plot(it, n, '-o', ms=3.5, color=col, lw=2.2 if m == Q3 else 1.4); end.append((n[-1], lab, col))
        end.sort(); ymax = max(e[0] for e in end); lastn = -1e9
        for n_, lab, col in end:
            y_ = max(n_, lastn + 0.075 * ymax); lastn = y_; a.annotate(f'{lab} {n_:,}', (200, n_), xytext=(204, y_), color=col, fontsize=8.5, va='center', annotation_clip=False)
        a.set_xlim(0, 200); a.set_ylim(0, ymax * 1.1); a.set_xlabel('search round'); a.grid(alpha=.5, color=GRID, lw=.7); a.spines['right'].set_visible(False); a.set_title(f'{name}: distinct configs measured', loc='left', fontsize=10)
        if c == 0: a.set_ylabel('configs measured so far')
    fig.suptitle("Qwen3's MLP search nearly stopped adding configs, but its own best loss had stopped improving by round 60", x=0.01, ha='left', fontsize=13, fontweight='bold')
    leg = fig.legend(H_, L_, loc='upper left', bbox_to_anchor=(0.005, 0.962), ncol=3, frameon=False, fontsize=8.5, markerscale=1.0)
    for h_ in leg.legend_handles[:1]: h_.set_alpha(0.6); h_.set_sizes([24])
    PG = json.load(open(f'{TW}/s1_progress.json')); rt = lambda m, g: max(v[1][1] / v[1][-1] for v in PG[f'{m} {g}'])
    fig.text(0.01, 0.006, f"Losses are shown for Qwen3 only, because each model's loss is to its own uncompressed teacher, so levels are not comparable between models. Open circles use the 4K-window loss, the others 8K.\nBest loss at round 60 over round 200, each model on its own, worst of five sizes, MLP: Qwen3 {rt(Q3, 'mlp'):.3f}, Llama {rt(LM, 'mlp'):.3f}, Qwen2.5 {rt(QW, 'mlp'):.3f}. Qwen2.5 and Llama started their weight searches from 400 configs; Qwen3 from 200.", fontsize=8, color=MUTE)
    fig.tight_layout(rect=(0, 0.045, 0.985, 0.925), w_pad=4.5); fig.savefig(f'{FIG}/overall_5_qwen3_first_search.png', dpi=150); plt.close(fig)
    # table: where the 20 lowest-loss configs near three sizes put their bits
    TH = np.array_split(range(CQ['n_block']), 3); LV = {'attn': (2.75, 3.25, 3.75), 'mlp': (2.75, 3.25, 3.75), 'kv': (1.75, 2.5, 3.25)}; NM = dict(q_proj='attention q', k_proj='attention k', v_proj='attention v', o_proj='attention o', gate_proj='MLP gate', up_proj='MLP up', down_proj='MLP down')
    def lvl(g, t):
        q = D[Q3, g]; s = np.where(np.abs(q['b'] - t) <= 0.05)[0]; return [q['arch'][i] for i in s[np.argsort(q['j'][s])[:20]]]
    ROW = []
    for g, lins in (('attn', ('q_proj', 'k_proj', 'v_proj', 'o_proj')), ('mlp', ('gate_proj', 'up_proj', 'down_proj'))):
        for l in lins:
            full = ('self_attn.' if g == 'attn' else 'mlp.') + l; ROW.append((NM[l] + ', bits', 'bits', g, lambda x, full=full: np.array(x['q']['w'][full], float)))
    for p, P_ in (('k', 'K'), ('v', 'V')):
        ROW += [(f'{P_} cache, bits', 'bits', 'kv', lambda x, p=p: np.array([t[0] for t in x['q'][p]], float)), (f'{P_} cache, channels kept of 128', 'keep', 'kv', lambda x, p=p: 128. - np.array(x['p'][p], float)), (f'{P_} cache, group size', 'group', 'kv', lambda x, p=p: np.array([t[1] for t in x['q'][p]], float))]
    V = np.full((len(ROW), 9), np.nan); RNG = dict(bits=(2, 4), keep=(64, 128), group=(32, 128))
    for r, (_, kind, g, fn) in enumerate(ROW):
        for li, t in enumerate(LV[g]):
            Ar = lvl(g, t)
            if Ar:
                M = np.mean([fn(x) for x in Ar], 0); V[r, li * 3:li * 3 + 3] = [M[th].mean() for th in TH]
    N_ = np.array([[(V[r, c] - RNG[ROW[r][1]][0]) / (RNG[ROW[r][1]][1] - RNG[ROW[r][1]][0]) for c in range(9)] for r in range(len(ROW))])
    fig, a = plt.subplots(figsize=(12.5, 7.4)); cm = matplotlib.colormaps['Blues'].copy(); cm.set_bad('#ecebe7'); a.imshow(N_, cmap=cm, vmin=-0.1, vmax=1.5, aspect='auto')
    for r in range(len(ROW)):
        for c in range(9):
            if np.isfinite(V[r, c]): a.text(c, r, f"{V[r, c]:.0f}" if ROW[r][1] != 'bits' else f'{V[r, c]:.2f}', ha='center', va='center', fontsize=9.5, color='white' if N_[r, c] > 0.95 else INK)
    a.set_xticks(range(9)); a.set_xticklabels(['first third', 'middle', 'last third'] * 3, fontsize=8.5); a.set_yticks(range(len(ROW))); a.set_yticklabels([x[0] for x in ROW]); a.tick_params(length=0); [s.set_visible(False) for s in a.spines.values()]
    for x in (2.5, 5.5): a.axvline(x, color='white', lw=5)
    for y in (3.5, 6.5, 9.5): a.axhline(y, color='white', lw=5)
    for i, t in enumerate(('Small size: weights 2.75 bits, KV 1.75', 'Middle size: weights 3.25 bits, KV 2.5', 'Large size: weights 3.75 bits, KV 3.25')): a.text(1 + 3 * i, -0.78, t, ha='center', fontsize=10, fontweight='bold', color=INK)
    fig.suptitle("Qwen3's best first-search configs: V cache stays near 2 bits and attention's middle layers get the most bits", x=0.01, ha='left', fontsize=13, fontweight='bold')
    fig.text(0.01, 0.008, 'Mean over the 20 lowest-loss configs within 0.05 bits of each size. Each part was searched alone, so the rows of one size are not one config. Darker = less compressed. Weight sizes include 0.25 bits of overhead; cell values do not.', fontsize=8, color=MUTE)
    fig.tight_layout(rect=(0, 0.03, 1, 0.94)); fig.savefig(f'{FIG}/overall_6_qwen3_allocation.png', dpi=150); plt.close(fig)
    print('figures in', FIG); sys.exit()


# ---------- 1. per-budget standing ----------
def cells(f):
    p = f'{TW}/{f}'
    return json.load(open(p))['cells'] if os.path.exists(p) else {}
J = {**cells('p2sel_moo4_jsdlog_Llama_judge.json'), **cells('p2sel_moo4_jsdlog_Qwen2_judge.json'), **cells('p2sel_moo4_jsdlog_t65536_Qwen2_judge.json'), **cells('p2sel_moo4_jsdlog_t65536_Llama_judge.json')}
SCORE_TICKS = [10, 20, 30, 40, 50, 60, 70, 75, 80, 82, 84, 85, 86, 88, 90, 91, 92, 93, 94, 95, 96, 97, 98]
fig = plt.figure(figsize=(13, 10.2)); gs_ = fig.add_gridspec(3, 3, height_ratios=[1, 1, 0.82]); axes = np.array([[fig.add_subplot(gs_[r_, c_]) for c_ in range(3)] for r_ in range(2)]); ax_tab = fig.add_subplot(gs_[2, :])
for r, (mshort, title) in enumerate((('Llama', 'Llama-3.1-8B'), ('Qwen2', 'Qwen2.5-7B'))):
    for c, Lk in enumerate(('16K', '32K', '64K')):
        ax = axes[r, c]; d = J.get(f'{mshort} {Lk}')
        ax.set_title(f'{title}, {Lk} context', fontsize=10, color=INK, loc='left')
        ax.set_yscale('log'); ax.grid(axis='y', color=GRID, lw=0.7)
        if not d:
            ax.text(0.5, 0.5, 'choice runs still being measured', transform=ax.transAxes, ha='center', color=MUTE); ax.set_xticks([]); ax.set_yticks([]); ax.minorticks_off(); continue
        bs = sorted(d, key=float); x = np.array([float(b) for b in bs]); a = np.array([d[b]['acc'] for b in bs])
        base = lambda k: np.array([a[i] - d[b][k]['d'] if d[b].get(k) else np.nan for i, b in enumerate(bs)])
        ax.plot(x, 100 - base('prev'), '-', color=PREV_C, lw=1.5, marker='s', ms=4, label='previous final')
        ax.plot(x, 100 - base('mckp'), '-', color=KNAP, lw=1.5, marker='D', ms=4, label='knapsack (MCKP-FP16)')
        ax.plot(x, 100 - a, '-', color=OURS, lw=2, marker='o', ms=5, label='ours')
        for i, b in enumerate(bs):
            w = [lab for k, lab in (('mckp', 'K'), ('prev', 'P')) if d[b].get(k) and d[b][k]['sig'] and d[b][k]['d'] < 0]
            if w:
                ax.plot(x[i], 100 - a[i], 'o', ms=11, mfc='none', mec='#c0392b', mew=1.6)
                ax.annotate('+'.join(w), (x[i], 100 - a[i]), textcoords='offset points', xytext=(0, -17) if a[i] > 50 else (11, -3), ha='center', fontsize=8, color='#c0392b', fontweight='bold')
        # each panel's own vertical range, from its own values (log-spaced in the error)
        err = np.concatenate([100 - a, 100 - base('prev'), 100 - base('mckp')]); err = err[np.isfinite(err)]; lo, hi = np.log(err.min()), np.log(err.max()); pad = hi - lo
        ymin, ymax = np.exp(hi + 0.14 * pad), np.exp(lo - 0.07 * pad); gap = 0.08 * (np.log(ymin) - np.log(ymax)); ticks = []
        for sc in sorted(SCORE_TICKS, reverse=True):
            e = 100 - sc
            if ymax <= e <= ymin and (not ticks or np.log(e) - np.log(100 - ticks[-1]) >= gap): ticks.append(sc)
        ax.set_yticks([100 - t for t in ticks]); ax.set_yticklabels([str(t) for t in ticks]); ax.minorticks_off(); ax.set_ylim(ymin, ymax)
        if r == 1 or Lk: ax.set_xlabel('memory budget (GiB)')
        if c == 0: ax.set_ylabel('RULER seed 0, 13 tasks (%)')
        if r == 0 and c == 0: ax.legend(frameon=False, loc='lower right', fontsize=8.5)
def nsig(mshort, sign):
    return sum(1 for c, v in J.items() if c.startswith(mshort) for r in v.values() for k in ('mckp', 'prev') if r.get(k) and r[k]['sig'] and sign * r[k]['d'] > 0)
fig.suptitle(f'Standing per budget, significantly worse / better baseline comparisons: Llama {nsig("Llama", -1)} / {nsig("Llama", 1)}, Qwen2.5 {nsig("Qwen2", -1)} / {nsig("Qwen2", 1)} (10 budgets x 2 baselines per panel)', fontsize=11, color=INK, x=0.01, ha='left')
fig.text(0.01, 0.005, 'Red ring = ours significantly worse (paired 95 % CI): K vs knapsack, P vs previous final. Each panel has its own vertical range, log-spaced in the error,\nso compare heights only within a panel. Qwen3-8B has no standing yet (per-part searches running).', fontsize=8, color=MUTE)


# ---------- 2. the 6 Llama losing pairs: table strip under the standing ----------
CH = json.load(open(f'{TW}/p2sel_moo4_jsdlog_Llama_choice.json'))
GB = f'{AT}/2611030002_{LM}_p2base_{ARM}'; BM = json.load(open(f'{GB}/map.json')); yb = {x['u']: x['new'] for f in glob.glob(f'{GB}/proxy_hoj/*.jsonl') for x in map(json.loads, open(f))}
FAMS = ['all 13 tasks', 'retrieval', 'tracing', 'aggregation', 'QA']; LR = []
LAW = json.load(open(f'{TW}/best_worst_law.json')); _sh = json.load(open('config/llama.json'))[LM]['linear_shape']; _at = ['self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj']
def attn_bits(x):
    w = x['q']['w']; return sum(_sh[k][0] * _sh[k][1] * np.mean(w[k]) for k in _at) / sum(_sh[k][0] * _sh[k][1] for k in _at)
def law_at(L, b):
    t_ = next(p['t'] for p in LAW['points'] if p['m'] == LM and p['L'] == L and p['b'] == b); return float(np.interp(t_, LAW['curve']['attn']['t'], LAW['curve']['attn']['y']))
for L, cs in ((16384, [('4.168', 'prev'), ('5.603', 'mckp')]), (32768, [('5.278', 'prev'), ('5.442', 'prev'), ('5.934', 'mckp'), ('6.098', 'mckp')])):
    SL = f'{AT}/2610051830_{LM}_gf3{"" if L == 16384 else f"_t{L}"}_bo3_{ARM}'; ho = {x['u']: x['new'] for f in glob.glob(f'{SL}/proxy_hoj/*.jsonl') for x in map(json.loads, open(f))}
    SD = f'{AT}/2611030000_{LM}_{TAG}_t{L}_p2sel_{ARM}'; R = {r['idx']: r for r in csv.DictReader(open(f'{SD}/archs.csv'))}
    MK = {r['budget']: json.loads(r['arch_json']) for r in csv.DictReader(open(glob.glob(f'{AT}/2610150100_{LM}_{TAG}_t{L}_mckpfp16/archs.csv')[0]))}
    PV = {b: (json.loads(v) if isinstance(v, str) else v) for b, v in ns['picks'](LM, L, ns['PREV'][LM]).items() if v}
    for b, who in cs:
        i_ = CH[f'Llama {L // 1024}K'][b]['idx']; p = ruler_per_ex(SD, 'm_rot_a100', i_, L, 0); q = ns['s0'](LM, (MK if who == 'mckp' else PV)[b], L)
        sc = lambda v, f: 100 * np.mean([s_ for (t, _), s_ in v.items() if f == 'all 13 tasks' or FAM[t] == f])
        jb = next((yb.get(x['u']) for x in BM if x['L'] == L and x['budget'] == b and x['who'] == who), None)
        LR.append((f"{L // 1024}K, {float(b):.2f} GiB, vs {'knapsack' if who == 'mckp' else 'previous final'}", [(sc(p, f), sc(q, f)) for f in FAMS], (ho.get(int(R[str(i_)]['u'])), jb), (attn_bits(json.loads(R[str(i_)]['arch_json'])), attn_bits((MK if who == 'mckp' else PV)[b]), law_at(L, b))))
ax = ax_tab; ax.set_xlim(-0.5, len(FAMS) + 1.5); ax.set_ylim(len(LR) - 0.5, -0.5); ax.spines[:].set_visible(False); ax.tick_params(length=0)
for i, (nm, sv, (jo, jb), (ao, ab, al)) in enumerate(LR):
    for j, (a_, b_) in enumerate(sv):
        if round(b_) > round(a_): ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, color='#fbe3da', lw=0))
        ax.text(j, i, f'{a_:.0f} / {b_:.0f}', ha='center', va='center', fontsize=9, color=INK)
    if jo < jb: ax.add_patch(plt.Rectangle((len(FAMS) - 0.5, i - 0.5), 1, 1, color='#dbe9f8', lw=0))
    ax.text(len(FAMS), i, f'{jo:.4f} / {jb:.4f}', ha='center', va='center', fontsize=9, color=INK); ax.text(len(FAMS) + 1, i, f'{ao:.2f} / {ab:.2f} / {al:.2f}', ha='center', va='center', fontsize=9, color=INK)
ax.set_xticks(range(len(FAMS) + 2)); ax.set_xticklabels(FAMS + ['held-out\nsearch loss', 'attention bits\n(ours / baseline / curve)'], fontsize=9); ax.xaxis.tick_top(); ax.set_yticks(range(len(LR))); ax.set_yticklabels([x[0] for x in LR], fontsize=9)
ax.set_title("Llama's 6 losses at 16K and 32K, ours / baseline: the baseline scores higher (red) mostly on tracing, aggregation and QA, while our search loss is lower in all 6 (blue)", fontsize=10, color=INK, loc='left', pad=12)
fig.tight_layout(rect=(0, 0.025, 1, 0.965)); fig.savefig(f'{FIG}/overall_1_standing.png', dpi=150); plt.close(fig)


# ---------- each axis of good and bad configs over the memory range (best_worst.py law) ----------
AXS = [('attn', 'Attention weight bits'), ('mlp', 'MLP weight bits'), ('kbits', 'K cache bits'), ('vbits', 'V cache bits'), ('kkeep', 'K channels kept (of 128)'), ('vkeep', 'V channels kept (of 128)')]; TE = LAW['test']
LB_ = json.load(open(f'{TW}/best_worst_lenbudget.json')); LENS_ = (16384, 32768, 65536); MS_ = ((LM, 'Llama', 'Llama', OURS), ('Qwen2.5-7B-Instruct', 'Qwen2.5', 'Qwen2', '#eb6834'))
fig, axes = plt.subplots(3, 6, figsize=(17, 9.2), sharey='col')
for r_, L_ in enumerate(LENS_):
    for c_, (a_, nm) in enumerate(AXS):
        ax = axes[r_, c_]; sc_ = 128 if a_.endswith('keep') else 1; ax.grid(color=GRID, lw=0.7); ax.set_axisbelow(True); txt = []
        for ms, lab, sh, col in MS_:
            P_ = sorted([p for p in LAW['points'] if p['m'] == ms and p['L'] == L_], key=lambda p: p['t']); x_ = [p['t'] for p in P_]
            ax.plot(x_, [sc_ * p['bad'][a_] for p in P_], color=col, lw=1.1, ls='--', alpha=0.75, label=f'{lab}, bad third'); ax.plot(x_, [sc_ * p['good'][a_] for p in P_], color=col, lw=1.9, marker='o', ms=3.2, label=f'{lab}, good third')
            txt.append(f"{lab} {100 * LB_['A'][f'{sh} {L_ // 1024}K'][a_]:.0f}%")
        ax.text(0.03, 0.97, '\n'.join(txt), transform=ax.transAxes, va='top', fontsize=7.5, color=INK)
        ax.tick_params(labelsize=8)
        if r_ == 0: ax.set_title(nm, fontsize=10, loc='left', color=INK)
        if c_ == 0: ax.set_ylabel(f'{L_ // 1024}K context', fontsize=11, color=INK)
        if r_ == 2: ax.set_xlabel('memory position', fontsize=8.5)
axes[0, 5].legend(frameon=False, fontsize=7.5, loc='lower right')
PASS_ = {a_: sum(LB_['A'][c][a_] >= 0.75 for c in LB_['A']) for a_, _ in AXS}; USE_ = sum(v['useful'] for v in LB_['C'].values())
fig.suptitle(f"Each axis of good and bad configs, split by context length and model: only attention bits separate good from bad at every length and model ({PASS_['attn']} of {len(LB_['A'])}).\nV bits {PASS_['vbits']}, MLP bits {PASS_['mlp']}, K bits {PASS_['kbits']}, V channels {PASS_['vkeep']}, K channels {PASS_['kkeep']} of {len(LB_['A'])}. The two models hold different K and V bits", fontsize=12, color=INK, x=0.01, ha='left')
fig.text(0.01, 0.006, 'One point = one budget: mean of the top (solid) or bottom (dashed) third on RULER at that budget, knapsack configs excluded. Each column shares one vertical scale.\nMemory position: 0 = all at the minimum, 1 = all 4 bits and no pruning at that length, so model sizes compare fairly. A % is how often a curve fitted on that model and length\'s other budgets lands closer to the good mean than the bad one (75 % needed).', fontsize=8.5, color=MUTE)
fig.tight_layout(rect=(0, 0.04, 1, 0.93)); fig.savefig(f'{FIG}/overall_2_axes_over_memory.png', dpi=150); plt.close(fig)


# ---------- 3. each axis alone ----------
GROUPS = [('attention W', '#2a78d6', [('attnW', '4', '4b'), ('attnW', '3', '3b'), ('attnW', '2', '2b'), ('q_proj2b', '2', 'q 2b'), ('k_proj2b', '2', 'k 2b'), ('v_proj2b', '2', 'v 2b'), ('o_proj2b', '2', 'o 2b')]),
          ('MLP W', '#4d4b46', [('mlpW', '4', '4b'), ('mlpW', '3', '3b'), ('mlpW', '2', '2b')]),
          ('K cache', '#eb6834', [('Kbits', '4', '4b'), ('Kbits', '3', '3b'), ('Kbits', '2', '2b'), ('Kprune', '16', '-16'), ('Kprune', '32', '-32'), ('Kprune', '64', '-64'), ('Kgroup2b', '64', '2b g64'), ('Kgroup2b', '32', '2b g32')]),
          ('V cache', '#1b9e77', [('Vbits', '4', '4b'), ('Vbits', '3', '3b'), ('Vbits', '2', '2b'), ('Vprune', '16', '-16'), ('Vprune', '32', '-32'), ('Vprune', '64', '-64'), ('Vgroup2b', '64', '2b g64'), ('Vgroup2b', '32', '2b g32')])]
ORDER = [(a, l, lab, g, c) for g, c, it in GROUPS for a, l, lab in it]
def res(D, sub, i, key):
    f = f'{D}/{sub}/result_{i}.json'
    return json.load(open(f)).get(key) if os.path.exists(f) else None
def axis_data(m):
    D = f'{AT}/2611050500_{m}_axis_impact'; R = list(csv.DictReader(open(f'{D}/archs.csv'))); ix = {(r['axis'], r['level']): r['idx'] for r in R}
    J2 = {str(x['u']): x['new'] for f in glob.glob(f'{D}/proxy_r16/*.jsonl') for x in map(json.loads, open(f))}
    S = {'search loss\n(x1e-3)': lambda i: 1e3 * J2[i] if i in J2 else None}
    r16 = {r['idx']: ruler_per_ex(D, 'm_rot_a100', r['idx'], 16384, 0) for r in R}; r32 = {r['idx']: ruler_per_ex(D, 'm_rot_a100_32k', r['idx'], 32768, 0) for r in R}
    def fam(v, f): return None if not v else 100 * np.mean([s for (t, _), s in v.items() if f is None or FAM[t] == f])
    S['RULER 16K\nall tasks'] = lambda i: fam(r16[i], None); S['RULER 16K\naggregation'] = lambda i: fam(r16[i], 'aggregation'); S['RULER 16K\nQA'] = lambda i: fam(r16[i], 'QA')
    S['RULER 32K\nall tasks'] = lambda i: fam(r32[i], None)
    def lg(i):
        v = res(D, 'm_lg_a5000', i, 'longgen') or {}
        return next((x for k, x in v.items() if k.endswith('_partial')), None)
    S['long generation\n(LongProc)'] = lg
    def hm(i):
        v = res(D, 'm_helmet16k_a5000', i, 'helmet') or {}
        return v.get('avg')
    S['HELMET 16K\ncategories'] = hm
    def lb(i):
        v = res(D, 'm_lb16k_a5000', i, 'longbench') or {}
        x = [a for k, a in v.items() if not k.startswith('_') and isinstance(a, (int, float))]
        return float(np.mean(x)) if x else None
    S['LongBench\n16K cap'] = lb
    return ix, S
DATA = {m: axis_data(m) for m in (LM, Q3)}; ROWS = list(DATA[LM][1]); MODELS = ((LM, 'Llama-3.1-8B'), (Q3, 'Qwen3-8B'))
def v(m, row, a, l): return DATA[m][1][row](DATA[m][0][(a, l)])
SL, AG, GEN = ROWS[0], ROWS[2], ROWS[5]

# 3. every axis: one table per model, absolute values in the cells
NAME = {'attnW': 'attention weights', 'mlpW': 'MLP weights', 'Kbits': 'K cache', 'Vbits': 'V cache'}
def rowname(a, l):
    if a in NAME: return f'{NAME[a]}, {l} bits'
    if a.endswith('_proj2b'): return f'attention weights, only {a[:6]} at 2 bits'
    if a in ('Kprune', 'Vprune'): return f'{a[0]} cache, prune {l} of 128 channels'
    return f'{a[0]} cache, 2 bits, group size {l}'
TAB = [('fp16', 'ref', 'no compression')] + [(o[0], o[1], rowname(o[0], o[1])) for o in ORDER]; SEP = np.cumsum([1] + [len(it) for _, _, it in GROUPS])
cmap = matplotlib.colormaps['Oranges'].copy(); cmap.set_bad('#ecebe7')
fig, axes = plt.subplots(1, 2, figsize=(16, 9.6), gridspec_kw={'width_ratios': [1, 1]})
for ax, (m, title) in zip(axes, MODELS):
    X = np.array([[v(m, row, a, l) if v(m, row, a, l) is not None else np.nan for row in ROWS] for a, l, _ in TAB], float); C = np.full(X.shape, np.nan)
    DMAX = np.nanmax(X[0, 1:] - X[:, 1:])
    for j in range(X.shape[1]):
        col = X[:, j]
        if j == 0:
            C[:, j] = (np.log(np.maximum(col, 0.3)) - np.log(0.3)) / (np.log(np.nanmax(col)) - np.log(0.3))
        else:
            drop = np.maximum(col[0] - col, 0) if np.isfinite(col[0]) else np.zeros_like(col)
            C[:, j] = np.sqrt(drop / DMAX)
        C[np.isnan(col), j] = np.nan
    ax.imshow(np.ma.masked_invalid(C), cmap=cmap, vmin=0, vmax=1.15, aspect='auto')
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            if np.isfinite(X[i, j]):
                t = f'{max(X[i, j], 0):.1f}' if (j == 0 and X[i, j] < 10) else (f'{X[i, j]:.0f}' if j == 0 else f'{X[i, j]:.1f}')
                ax.text(j, i, t, ha='center', va='center', fontsize=8, color='white' if C[i, j] > 0.72 else INK, fontweight='bold' if i == 0 else 'normal')
    for y_ in SEP: ax.axhline(y_ - 0.5, color=INK, lw=1)
    ax.axvline(0.5, color=INK, lw=1)
    ax.set_xticks(range(len(ROWS))); ax.set_xticklabels([x.replace('long generation\n(LongProc)', 'LongProc\ngeneration') for x in ROWS], fontsize=8.5); ax.xaxis.tick_top(); ax.tick_params(length=0)
    ax.set_yticks(range(len(TAB))); ax.set_yticklabels([t[2] for t in TAB] if m == LM else [], fontsize=8.5); ax.spines[:].set_visible(False)
    ax.set_title(title, fontsize=11, loc='left', color=INK, fontweight='bold', pad=8)
rat = [v(m, SL, 'Kprune', '64') / v(m, SL, 'Vprune', '64') for m in (LM, Q3)]
fig.suptitle(f'Each row compresses one thing, the rest at full precision. Pruning 64 K or V channels saves the same memory: the search loss calls V {min(rat):.0f}-{max(rat):.0f}x cheaper,\nbut V scores lower on aggregation (Llama {v(LM, AG, "Vprune", "64"):.0f} vs {v(LM, AG, "Kprune", "64"):.0f}, Qwen3 {v(Q3, AG, "Vprune", "64"):.0f} vs {v(Q3, AG, "Kprune", "64"):.0f}) and long generation ({v(LM, GEN, "Vprune", "64"):.0f} vs {v(LM, GEN, "Kprune", "64"):.0f}, {v(Q3, GEN, "Vprune", "64"):.0f} vs {v(Q3, GEN, "Kprune", "64"):.0f})', fontsize=11, color=INK, x=0.01, ha='left')
fig.text(0.01, 0.006, 'Darker = further below the "no compression" row, on one scale for all score columns. Search loss: lower is better. Other columns: score in %, higher is better. Grey = not measured yet.\nLong generation has 50 items (countdown 2K for Llama, tom_tracking 2K for Qwen3), so it is noisy: treat values above the first row as noise.', fontsize=8.5, color=MUTE)
fig.tight_layout(rect=(0, 0.035, 1, 0.945)); fig.savefig(f'{FIG}/overall_3_axis_impact.png', dpi=150); plt.close(fig)


# ---------- 4. the search metric, one figure ----------
O_ = json.load(open(f'{TW}/best_worst.json')); PL = json.load(open(f'{TW}/best_worst_pools.json')); I = json.load(open(f'{TW}/metric_select_interim.json'))
fig = plt.figure(figsize=(16, 9.4)); gs_ = fig.add_gridspec(2, 16, height_ratios=[1, 0.82], hspace=0.42, wspace=1.6)
# (a) does the loss order the configs?
CE = json.load(open(f'{TW}/best_worst_ceil.json')); MP = json.load(open(f'{TW}/best_worst_map.json'))
ax = fig.add_subplot(gs_[0, 0:6]); C = [c for c in O_ if O_[c]['order']['all']['n_all'] > 0]; xx = np.arange(len(C))
SER = (('all configs in the budget', '#c9d6e6', lambda c: 100 * O_[c]['order']['all']['all']), ('competitive half', OURS, lambda c: 100 * O_[c]['order']['all']['comp']), ('single-axis impact map, competitive half', '#eb6834', lambda c: 100 * MP[c]['all']['map'] if c in MP else None), ('the other half of the same items', '#555555', lambda c: 100 * CE[c]['half_share'] if c in CE else None))
for k, (nm, col, fn) in enumerate(SER):
    v_ = [fn(c) for c in C]; x_ = [xx[i] - 0.3 + 0.2 * k for i in range(len(C)) if v_[i] is not None]; y_ = [q for q in v_ if q is not None]; ax.bar(x_, y_, 0.19, color=col, label=nm)
    for p, q in zip(x_, y_): ax.text(p, q + 1.5, f'{q:.0f}', ha='center', fontsize=7.5, color=INK)
ax.axhline(50, color=INK, lw=1, ls='--'); ax.set_ylim(0, 128); ax.set_yticks(range(0, 101, 25)); ax.set_xticks(xx); ax.set_xticklabels([c.replace('Qwen2', 'Qwen2.5').replace(' ', '\n') for c in C], fontsize=8.5); ax.grid(axis='y', color=GRID, lw=0.7); ax.set_axisbelow(True); ax.legend(frameon=False, loc='upper left', ncol=2, fontsize=8)
ax.set_ylabel('pairs won (%)'); ax.set_title(f"Among good configs the loss wins only {min(100 * O_[c]['order']['all']['comp'] for c in C):.0f}-{max(100 * O_[c]['order']['all']['comp'] for c in C):.0f} % of clear pairs\n(clear RULER pairs; dashed = coin flip; map: Llama 16K and 32K only)", fontsize=10, loc='left', color=INK)
# (b) do the families agree?
FF = ['retrieval', 'tracing', 'aggregation']; cm6 = matplotlib.colormaps['RdBu'].copy(); cm6.set_bad('#ecebe7')
for k, (c, sl) in enumerate((('Llama 32K', gs_[0, 7:9]), ('Qwen2 32K', gs_[0, 9:11]))):
    ax = fig.add_subplot(sl); D_ = CE[c]['disattenuated']; M = np.full((3, 3), np.nan)
    for i, f in enumerate(FF):
        for j, g in enumerate(FF):
            if i < j and D_.get(f'{f}|{g}') is not None: M[i, j] = M[j, i] = D_[f'{f}|{g}']
    ax.imshow(np.ma.masked_invalid(M), cmap=cm6, vmin=-1, vmax=1, aspect='auto')
    for i in range(3):
        for j in range(3):
            if np.isfinite(M[i, j]): ax.text(j, i, f'{M[i, j]:+.1f}', ha='center', va='center', fontsize=8, color='white' if abs(M[i, j]) > 0.6 else INK)
    ax.set_xticks(range(3)); ax.set_xticklabels(['retr.', 'trace', 'aggr.'], fontsize=8); ax.set_yticks(range(3)); ax.set_yticklabels(['retr.', 'trace', 'aggr.'] if k == 0 else [], fontsize=8); ax.tick_params(length=0); ax.spines[:].set_visible(False); ax.set_title(('Task families disagree at equal\nmemory, item noise removed\n' if k == 0 else '\n\n') + c.replace('Qwen2', 'Qwen2.5'), fontsize=10 if k == 0 else 10, loc='left', color=INK)
# (c) candidate metrics
NAMES = {'stage-2 JSD (current)': 'current loss (gov JSD, 4K)', 'gov_jsd_pp512_s128_chat': 'gov JSD, 8K', 'gov_smargin_pp512_s128_chat': 'gov soft margin', 'gov_margin_pp512_s128_chat': 'gov margin', 'gov_ce_pp128_s128_chat': 'gov cross-entropy', 'wt2_jsd_pp512_s128_chat': 'wikitext JSD', 'nqa_jsd_pp512_s128_chat': 'NarrativeQA JSD', 'pg_smargin_pp512_s128_chat_sl4096': 'PG-19 soft margin, 4K', 'gsm8k_jsd': 'GSM8K JSD', 'nqa_ppl': 'NarrativeQA perplexity', 'gov_ppl': 'gov perplexity', 'decode dCE (fid)': 'decode cross-entropy', 'decode 1-FDP (fid)': 'decode first divergence', 'far read F': 'far-read fidelity'}
def cand(m):
    P, nF = I[m]['P'], I[m]['n_family']; fm = [f for f in nF if nF[f] >= 15]
    return {k: float(np.mean([P[k][f] for f in fm])) for k in NAMES if k in P and all(f in P[k] for f in fm)}
cl, cq = cand(LM), cand(Q3); ord_ = sorted(NAMES, key=lambda k: -cl.get(k, -9)); M = np.array([[cl.get(k, np.nan), cq.get(k, np.nan)] for k in ord_])
ax = fig.add_subplot(gs_[0, 13:16]); ax.imshow(np.ma.masked_invalid(M), cmap=cm6, vmin=-1, vmax=1, aspect='auto')
for i in range(M.shape[0]):
    for j in range(2):
        if np.isfinite(M[i, j]): ax.text(j, i, f'{M[i, j]:+.2f}', ha='center', va='center', fontsize=8, color='white' if abs(M[i, j]) > 0.6 else INK)
ax.set_xticks([0, 1]); ax.set_xticklabels(['Llama', 'Qwen3'], fontsize=8.5); ax.xaxis.tick_top(); ax.set_yticks(range(len(ord_))); ax.set_yticklabels([NAMES[k] for k in ord_], fontsize=8); ax.tick_params(length=0); ax.spines[:].set_visible(False); ax.set_title('No candidate clearly beats the current\nloss (agreement with benchmarks on\nprice per byte, each axis alone)', fontsize=10, loc='left', color=INK, pad=20)
# (d) what each pays for
P = O_['Llama 32K']['prices']; pn = ['attention', 'K bits', 'K channels', 'V bits', 'V channels']
def buys(key_):
    t_ = max(pn, key=lambda n: P[key_][n][0]); sell = [n for n in pn if P[key_][n][2] < 0]
    return f"buys {t_} most" + (f",\nsells {' and '.join(sell)}" if sell else '')
for k, (key_, tt, sl) in enumerate((('search metric', f"Search loss:\n{buys('search metric')}\n(fall in ln loss per GiB)", gs_[1, 0:4]), ('all', f"RULER, all tasks:\n{buys('all')}\n(points per GiB)", gs_[1, 4:8]), ('aggregation', f"Aggregation:\n{buys('aggregation')}\n(points per GiB)", gs_[1, 8:12]), ('tracing', f"Tracing:\n{buys('tracing')}\n(points per GiB)", gs_[1, 12:16]))):
    ax = fig.add_subplot(sl); y_ = np.arange(5)[::-1]; v_ = [P[key_][n] for n in pn]; ax.barh(y_, [q[0] for q in v_], 0.62, color=[('#2a78d6' if n == 'attention' else '#eb6834' if n[0] == 'K' else '#1b9e77') for n in pn]); ax.errorbar([q[0] for q in v_], y_, xerr=[[q[0] - q[1] for q in v_], [q[2] - q[0] for q in v_]], fmt='none', ecolor=INK, lw=1, capsize=2)
    ax.axvline(0, color=INK, lw=1); ax.set_title(tt, fontsize=10, loc='left', color=INK); ax.grid(axis='x', color=GRID, lw=0.7); ax.set_axisbelow(True); ax.set_yticks(y_); ax.set_yticklabels(pn if k == 0 else [], fontsize=9)
fig.suptitle('Why the search loss misses the best configs. Llama 32K below: gain per GiB moved into each part and out of MLP weights, at equal memory (95 % intervals, right of zero = worth buying)', fontsize=11, color=INK, x=0.01, ha='left')
pl = PL[LM]['ruler_vs_lbe'], PL['Qwen2.5-7B-Instruct']['ruler_vs_lbe']
fig.text(0.01, 0.006, f'Every config in a budget measured. QA is left out of the agreement tables: too noisy to read. Older 16K runs, RULER vs LongBench-E at equal memory: Llama {pl[0]:+.2f}, Qwen2.5 {pl[1]:+.2f}. Candidates: only families on 15+ configs.', fontsize=8.5, color=MUTE)
fig.savefig(f'{FIG}/overall_4_search_metric.png', dpi=140, bbox_inches='tight'); plt.close(fig)
print('wrote', *[f for f in sorted(os.listdir(FIG)) if f.startswith('overall_')])
