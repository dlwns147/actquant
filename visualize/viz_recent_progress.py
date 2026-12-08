"""viz_recent_progress.py -- figures for findings 154-174 (2026-09-30 .. 10-02), current stack only (AWQ table,
rotated KIVI/ThinK KV, sink 8; RULER@16K on Ada; search proxies on A100). Every number is recomputed from the saved
artefacts (post_search logs, correlation dirs, archives); nothing is pasted in except the objective-screening table
(finding 171, bench_calib --recommend output). Run on a CPU node (no GPU / torch needed):

    python visualize/viz_recent_progress.py

  fig/recent_0_main_results.png      MAIN RESULT, ALL METHODS: RULER vs memory (uniform / grid / framework, others in grey) +
                                     per-band levels of every method with its evaluation count (held-out seed 0)
  fig/recent_1_ruler_vs_memory.png   RULER@16K (seed 0) per budget: uniform precision vs coarse anchor grid vs the
                                     framework's pick (50 x 200 stage 2 + automatically calibrated tie margin)
  fig/recent_2_band_levels.png       per band, the absolute RULER@16K of every stage-2 arm's picks (seed 0, 95% CI),
                                     coarse-grid level marked; paired significance vs the grid as a symbol only
                                     (finding 156/161/168/174) -- no figure plots a difference (user rule)
  fig/recent_3_proxy_pricing.png     what RULER and each proxy reward inside a budget (finding 169, + hard recall)
  fig/recent_4_headroom.png          per band: RULER of the proxy pick vs the best of the top-5 (honest and in-sample)
  fig/recent_4b_lowband_tasks.png    low-band per-task accuracy (headroom.py)
  fig/recent_5_objective_selection.png  optimisation check per candidate objective and band: RULER of its own stage-2
                                     picks (raw and with its calibrated tie margin) next to the gov objective's final picks
                                     on the same seed (findings 168/171/173/175-179; obj_eval200.py json)
  fig/recent_6_gp_vs_rbf.png         GP vs RBF as the stage-2 surrogate: in-box tau, RMSE, cost (finding 176)
  fig/recent_7_search_throughput.png  seconds per BO round over the three objective runs (restart with the multi-node
                                     pool, stalls and their fixes) + host RAM per worker before/after pinned packing
  fig/recent_8_seed_check.png        calibration seed 1 vs held-out seed 0 for gov 16K's own picks (finding 178) and
                                     the seed-to-seed reliability of in-box differences (finding 158, pasted)
  fig/recent_9_selection_rules.png   held-out level of each benchmark selection rule over the pick + its attention-share
                                     shifts (finding 193; cpu_jobs/actquant_twin/select_regret.py -> select_regret.json)
  fig/recent_10_stage2_final.png     final stage 2: candidate sets for the one-seed benchmark choice, all on A100 (199;
                                     cpu_jobs/actquant_twin/gf2_s0_eval.py -> stage2_candidates_*.json)
  fig/recent_11_attention_share.png  attention / MLP share at equal memory: RULER (held-out) and the objective (187-190)
  fig/recent_12_kv_moves.png         K/V and W/KV moves on top of the chosen share (195)
  fig/recent_13_front_composition.png  split (group) stage-1 fronts composed at the pick's split vs the BO pick (199)
  fig/recent_14_transfer.png         transfer to RULER@32K / LongBench / HELMET (196-198; transfer_*.json)
  fig/recent_15_calibration_size.png  calibrated proxy vs number of labels (202; calib_size.json)
  fig/recent_16_design.png           the stage-2 design diagram
  fig/recent_17_design_labels.png    calibration label efficiency, design vs random labels (206; calib_design_sim.json)
  fig/recent_18_ruler64k.png         the same stage 2 at RULER@64K and @128K: grid / objective / calibrated per budget (207-210)
  fig/recent_19_any_budget.png       never-benchmarked budgets (16K midpoints): grid / objective / calibrated (208)
  fig/recent_20_gate.png             the gate: LOO within-budget ranking accuracy, objective only vs correction (209)
  fig/recent_21_lengths.png          summary: final stage 2 vs the grid per band at 16K / unlabelled budgets / 64K / 128K
  fig/recent_22_split_vs_combined.png  end to end: combined W front vs split attention-W / MLP-W fronts (16K; 212)
  fig/recent_22b_split_key.png  slide version of 22: one W front vs split fronts at every budget, final rule only
  fig/recent_36_awq_vs_hqq_scoring.png  why the AWQ table: HQQ- vs AWQ-scored objective ranking same-memory configs (69)
  fig/recent_37_awq_table_cost.png  AWQ table: seconds to build one config vs running AWQ / HQQ bank swap (71)
  fig/recent_38_split_allocation.png  why split wins: attention / MLP / KV bits of the chosen configs per budget
  fig/recent_39_split_generations.png  why split wins: hard-retrieval accuracy and wrong / corrupted values per budget
  fig/recent_40_same_memory.png  why split wins, one budget per model: memory of the two picks by part (attention / MLP / KV / rest)
  fig/recent_41_awq_table.png  what the AWQ table is, one layer: its 108 entries keyed by bits (scales / clips with their
                                     values) and the 8 a real config reads (Llama layer 15)
  fig/recent_42_any_length_heldout.png  any length on held-out documents: every budget at 7 lengths, BO / BO-span / random targets
  fig/recent_23_all_budgets.png      every budget: grid / objective / calibrated / final at 16K, unlabelled 16K, 64K, 128K
  fig/recent_24_split_vs_combined_budgets.png  every 16K budget: split vs combined fronts
  fig/recent_25_coverage.png         why split wins: (attention bits, MLP bits) reached by the combined search vs the split product
  fig/recent_26_full_budget_fronts.png  16K: final rule and split grid from early-stopped vs full-budget (200 it.) fronts
  fig/recent_27_kv_share_64k.png     64K: final choice vs K<->V bit / channel moves (is a K/V split needed?)
  fig/recent_28_time.png             where the time goes: GPU-hours per config / per length, work vs wall clock
  fig/recent_29_quantizer_tables.png third-model quantizer: AWQ / GPTQ / GPTQv2 tables, uniform and mixed archs (PPL)
  fig/recent_30_component_value.png  RULER points per 0.1 GiB on attention vs MLP weights, by task kind / model / length
  recent_0 also carries the benchmark-chosen attention share (findings 189/190, split_choice.json), the version where the
  proxy picks which linears move inside each level (194, wb_choice.json) and the one with K/V, W/KV moves on top (195).
"""
import ast, csv, glob, json, os, re, sys, types, itertools
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import kendalltau

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(REPO); sys.path.insert(0, REPO)
sys.modules.setdefault('torch', types.ModuleType('torch'))
LOG = '/home1/leesangjun/out/actquant/post_search'; FIG = os.path.join(REPO, 'visualize', 'fig'); os.makedirs(FIG, exist_ok=True)
AT = 'save/awq_table'
MODELS = {'Llama-3.1-8B-Instruct': dict(short='Llama-3.1-8B', edges=(4.6, 5.1), eps800=0.02, eps10k=0.04,
                                         bud=[4.168, 4.347, 4.527, 4.706, 4.886, 5.065, 5.245, 5.424, 5.603, 5.783]),
          'Qwen2.5-7B-Instruct': dict(short='Qwen2.5-7B', edges=(4.5, 5.0), eps800=0.06, eps10k=0.06,
                                      bud=[4.025, 4.207, 4.389, 4.570, 4.752, 4.933, 5.115, 5.297, 5.478, 5.660])}
BANDS = ('low', 'mid', 'high'); rng = np.random.default_rng(0)
def band_of(m, b): lo, mid = MODELS[m]['edges']; return 'low' if b < lo else ('mid' if b < mid else 'high')


# ---- figures 43-47 (2026-10-16; user: "visualize the results"): the current stage-2 design. VIZ_ONLY=oct16 renders only these.
#   recent_43_ruler_budgets.png   RULER (seed 0) per budget at every length that is judged: final pick of each stage-2 arm, split
#                                 grid, AWQ-table MCKP -- absolute values; paired significance vs the grid as a marker only
#   recent_43b_ruler_budgets_slide.png  the same, one row per model x one column per length (slide size, 2026-10-17)
#   recent_split_value.png / recent_split_reach.png / recent_split_benchmarks.png  deck 'why split' (2026-10-18/19)
#   recent_deck_choice.png        deck: final choice between the 3-D and 4-D picks, points lost per rule (VIZ_ONLY=deck)
#   recent_deck_pipeline / _why_attn / _one_front.png  deck: pipeline on real data, why attention bits (price, value, real
#                                 answers), one front for every length (VIZ_ONLY=deck, _figs_deck2)
#   recent_deck_attnshare_example / _mckp_example / _search_miss / _kv_background.png  deck 2026-10-22 (_figs_deck3)
#   recent_deck_move / _split_example / _search_cover / _choice_example / _result_example.png  deck: example-first
#                                 slides -- two configs bit by bit + RULER per task (VIZ_ONLY=deck, _figs_deck3): VIZ_ONLY=split, see _figs_split
#   recent_44_selection_rules.png search simulation (5 paired archives, fp64 GP): length-free regret 3-D / 4-D and IGD of every
#                                 batch-selection rule, each replicate a dot (findings 265 / 269 / 271)
#   recent_45_predictor.png       predictor: table time and error vs a float64 reference (270); fp32 vs fp64 fit in the search (271)
#   recent_46_seed_eps.png        seed archive and eps band at equal total evaluations (269)
#   recent_47_picks.png           where each rule puts its 50 picks (copy of cpu_jobs/actquant_twin/pool_picks/compare_picks_*_all.png)
def _figs_oct16():
    import shutil
    TW = '/home1/leesangjun/cpu_jobs/actquant_twin'; OUT = '/home1/leesangjun/out/actquant/cpu'
    INK_, MUT_ = '#222222', '#777777'
    # 2026-10-18 (user: "current mckp results are useless if it does not split attn mlp"; "split mckp = the attn / mlp / kv split
    # mckp? then run", "why do you again use grid in mckp?"): MCKP = the knapsack itself on attention / MLP / KV budget axes,
    # picked by its own predicted loss (split_grid_pick.py SOURCE=mckp3), drawn once its picks have RULER. No uniform baseline.
    COL = {'cov3_reg': '#2a78d6', 'moo4_reg': '#eb6834', 'grid': '#7a7974', 'mckp': '#b5b3ad'}
    LAB = {'cov3_reg': 'stage 2, 3-D (radius picks)', 'moo4_reg': 'stage 2, 4-D (MOO picks)', 'grid': 'grid', 'mckp': 'MCKP'}   # split is the default: no 'split' in labels
    COL.update(cov3_s128=COL['cov3_reg'], moo4_s128=COL['moo4_reg']); LAB.update(cov3_s128=LAB['cov3_reg'], moo4_s128=LAB['moo4_reg'])   # Llama arms (stride-128 KV set)
    ARMS = ('cov3_reg', 'moo4_reg', 'cov3_s128', 'moo4_s128')
    # ---- 43: RULER per budget
    sys.argv = ['x']; sys.path.insert(0, TW)
    from labset import ruler_per_ex                                      # noqa: E402
    os.chdir(REPO)
    TAG = 'awq_kivi_think_w234k234v234_g128r128_sk8'; key = lambda a: json.dumps(json.loads(a) if isinstance(a, str) else a, sort_keys=True)
    def per_ex(m, L, a):
        if a is None: return None
        best = None                                                       # the most complete run (task-split dirs can be partial)
        for Dd in glob.glob(f'save/awq_table/*_{m}_*_t{L}*'):
            if not os.path.exists(f'{Dd}/archs.csv'): continue
            for r in csv.DictReader(open(f'{Dd}/archs.csv')):
                if key(r['arch_json']) == a:
                    v = ruler_per_ex(Dd, 'm_rot_a100', r['idx'], L, 0)
                    if v and (best is None or len(v) > len(best)): best = v
        return best
    LENS = [(16384, '', '16K'), (16384, '_mid', '16K midpoints'), (32768, '', '32K'), (65536, '', '64K'), (131072, '', '128K')]
    rows = []
    for m in MODELS:
        for L, suf, nm in LENS:
            J = {a: (json.load(open(f'{TW}/eval_t{L}{suf}_bo3_{a}_sgrid.json')).get(m) if os.path.exists(f'{TW}/eval_t{L}{suf}_bo3_{a}_sgrid.json') else None) for a in ARMS}
            J = {a: d for a, d in J.items() if d}
            if not J: continue
            rows.append((m, L, suf, nm, J))
    data43 = []                                                           # per panel: (m, L, nm, xs, series, sig)
    for (m, L, suf, nm, J) in rows:
        G = glob.glob(f'save/awq_table/2610072200_{m}_{TAG}_t{L}{suf}_sgridpicks_full')
        MK = glob.glob(f'save/awq_table/2610150100_{m}_{TAG}_t{L}{suf}_mckpfp16')   # the knapsack optimum itself (converged DP, marginals from FP16), attention / MLP / KV axes
        mk = {r['budget']: key(r['arch_json']) for r in csv.DictReader(open(f'{MK[0]}/archs.csv'))} if MK else {}
        gk = {r['budget']: key(r['arch_json']) for r in csv.DictReader(open(f'{G[0]}/archs.csv'))} if G else {}
        budgets = sorted({b for d in J.values() if d for b in d['budgets']}, key=float); xs = [float(b) for b in budgets]
        series = {'grid': [per_ex(m, L, gk.get(b)) for b in budgets], 'mckp': [per_ex(m, L, mk.get(b)) for b in budgets]}
        series = {k_: v_ for k_, v_ in series.items() if any(v_)}
        sig = {}
        for a, d in J.items():
            if not d: continue
            vals, sg = [], []
            for b in budgets:
                x = d['budgets'].get(b, {}); fa = x.get('one seed+grid arch') or x.get('one seed arch')
                vals.append(per_ex(m, L, key(fa)) if fa else per_ex(m, L, gk.get(b)))
                ci = x.get('one seed+grid ci') or {}; sg.append((ci.get('plo', 0) > 0) - (ci.get('phi', 0) < 0) if ci else 0)
            series[a] = vals; sig[a] = sg
        data43.append((m, L, nm, xs, series, sig))

    def draw43(ax, m, L, nm, xs, series, sig, slide=False):
        for k in ('mckp', 'grid') + ARMS:
            if k not in series: continue
            y = [100 * np.mean(list(p.values())) if p else np.nan for p in series[k]]
            ax.plot(xs, y, '-o', color=COL[k], ms=3.5 if slide else 4, lw=1.4 if k in ARMS else 1.1, label=LAB[k], zorder=3 if k in sig else 2)
            if k in sig:
                for x_, y_, s_ in zip(xs, y, sig[k]):
                    if s_: ax.plot(x_, y_, marker='*' if s_ > 0 else 'v', ms=11, color=COL[k], mec='white', zorder=4)
        if slide:                                                         # slide version: short title, counts underneath
            cnt = '\n'.join(f"{'3-D' if a_.startswith('cov3') else '4-D'}: {sum(v_ > 0 for v_ in sg_)} better, {sum(v_ < 0 for v_ in sg_)} worse"
                             for a_, sg_ in sig.items())
            ax.set_title(f'RULER@{nm}', fontsize=10.5, color=INK_)
            ax.text(0.97, 0.04, cnt, transform=ax.transAxes, ha='right', va='bottom', fontsize=8.5, color=INK_)
            ax.set_xlabel(f'GiB at {L // 1024}K', fontsize=9); ax.grid(alpha=0.3); ax.tick_params(labelsize=8)
            return
        cnt = '; '.join(f"{'3-D' if a_.startswith('cov3') else '4-D'} {sum(v_ > 0 for v_ in sg_)} better / {sum(v_ < 0 for v_ in sg_)} worse"
                        for a_, sg_ in sig.items())
        ax.set_title(f"{MODELS[m]['short']}, RULER@{nm}\nvs grid: {cnt}", fontsize=9.5, color=INK_); ax.set_xlabel(f'memory budget (GiB at {L // 1024}K)', fontsize=9)
        ax.set_ylabel('RULER (13 tasks, seed 0)', fontsize=9); ax.grid(alpha=0.3); ax.tick_params(labelsize=8)

    def legend43(fig, axes, y):
        hl = {}
        for ax_ in axes.ravel():
            for h_, l_ in zip(*ax_.get_legend_handles_labels()): hl.setdefault(l_, h_)
        fig.legend(list(hl.values()), list(hl.keys()), fontsize=8.5, frameon=False, loc='upper center', bbox_to_anchor=(0.5, y), ncol=len(hl))
    if data43:
        nc = min(3, len(data43)); nr = -(-len(data43) // nc)
        fig, axes = plt.subplots(nr, nc, figsize=(max(5.4 * nc, 9.5), 4.3 * nr + 0.9), squeeze=False)
        for ax in axes.ravel()[len(data43):]: ax.axis('off')
        for ax, d_ in zip(axes.ravel(), data43): draw43(ax, *d_)
        legend43(fig, axes, 1 - 0.75 / (4.3 * nr + 0.9))
        fig.suptitle('Final pick per budget: stage-2 arms vs grid and MCKP\n(star = significantly better than the grid, triangle = worse; paired over RULER examples)', fontsize=10.5)
        fig.tight_layout(rect=(0, 0, 1, 1 - 1.0 / (4.3 * nr + 0.9))); fig.savefig(f'{FIG}/recent_43_ruler_budgets.png', dpi=150); plt.close(fig)
        # 43b (2026-10-17, deck: "compact, intuitive"): the same panels as one row per model x one column per length, slide-sized
        mods = [m for m in MODELS if any(d_[0] == m for d_ in data43)]; LN = [nm for _, _, nm in LENS]
        fig, axes = plt.subplots(len(mods), len(LN), figsize=(13.3, 2.75 * len(mods) + 0.55), squeeze=False)
        for r_, m in enumerate(mods):
            for c_, nm in enumerate(LN):
                ax = axes[r_, c_]; d_ = [x for x in data43 if x[0] == m and x[2] == nm]
                if d_: draw43(ax, *d_[0], slide=True)
                else: ax.axis('off'); ax.text(0.5, 0.5, f'RULER@{nm}\nrunning', ha='center', va='center', fontsize=10, color=MUT_, transform=ax.transAxes)
            axes[r_, 0].set_ylabel(f"{MODELS[m]['short']}\nRULER (seed 0)", fontsize=10)
        legend43(fig, axes, 1.0)
        fig.tight_layout(rect=(0, 0, 1, 1 - 0.45 / (2.75 * len(mods) + 0.55)), w_pad=0.6, h_pad=0.8)
        fig.savefig(f'{FIG}/recent_43b_ruler_budgets_slide.png', dpi=150); plt.close(fig)
    # ---- simulation results parsed from the job logs
    def simres(jobfile, pick=None):
        ids = open(f'{TW}/{jobfile}').read().split()
        if pick is not None: ids = ids[pick[0]::pick[1]]
        R = {}
        for j in ids:
            try: t = open(f'{OUT}/{j}.out').read()
            except FileNotFoundError: continue
            rep = re.search(r'SIM_REP=(\d)', t)
            for mm in ('Llama', 'Qwen'):
                if '=== ' + mm not in t: continue
                sec = t.split('=== ' + mm)[1].split('=== ')[0]
                g = re.findall(r'\+ *(\d+) evals.*?LENGTH-FREE ([\d.]+) \| 4-D FREE ([\d.]+) \| IGD ([\d.]+) \| front recall ([\d.]+)', sec)
                if g: R[(mm, int(rep.group(1)) if rep else 0)] = [float(v) for v in g[-1][1:]]
        return R
    # ---- 44: selection rules (fp64)
    RULES44 = [('MOO (gap std + radius, rank Chebyshev)', 'sel_compare_all_jobs.txt', (0, 4), '#eb6834'), ('radius only (farthest point)', 'sel_compare_all_jobs.txt', (1, 4), '#2a78d6'),
               ('facility location, exact', 'sel_fl_jobs.txt', (0, 2), '#1b8a5a'), ('facility location, sampled 2,000', 'sel_fld64_jobs.txt', (0, 2), '#8fc7a8'),
               ('facility location, sampled 500', 'sel_fld64_jobs.txt', (1, 2), '#c3e2cf')]
    RULES44_3 = [('MOO', 'sel_compare_all_jobs.txt', (2, 4), '#eb6834'), ('radius only', 'sel_compare_all_jobs.txt', (3, 4), '#2a78d6'), ('facility location, exact', 'sel_fl_jobs.txt', (1, 2), '#1b8a5a')]
    fig, axes = plt.subplots(2, 4, figsize=(18, 7.5))
    for r_, (space, rules) in enumerate((('4-D (attention, MLP, KV costs)', RULES44), ('3-D (wbits, KV costs)', RULES44_3))):
        RS = [(nm, simres(f, p), c) for nm, f, p, c in rules]
        for c_, (mm, met, mi) in enumerate([('Llama', '3-D length-free regret (%)', 0), ('Llama', '4-D length-free regret (%)', 1), ('Qwen', '3-D length-free regret (%)', 0), ('Qwen', '4-D length-free regret (%)', 1)]):
            ax = axes[r_, c_]
            for i, (nm, R, col) in enumerate(RS):
                v = [R[(mm, rep)][mi] for rep in range(5) if (mm, rep) in R]
                if not v: continue
                ax.scatter(np.full(len(v), i) + np.linspace(-0.12, 0.12, len(v)), v, s=18, color=col, zorder=3)
                ax.plot([i - 0.25, i + 0.25], [np.mean(v)] * 2, color=col, lw=2.2)
            ax.set_xticks(range(len(RS))); ax.set_xticklabels([nm for nm, *_ in RS], rotation=28, ha='right', fontsize=7.5)
            ax.set_title(f'{mm}, {space}\n{met}', fontsize=9); ax.grid(alpha=0.3, axis='y')
    fig.suptitle('Batch selection in the stage-2 search (simulation on measured configs, 5 paired starting archives of 500, +6.2k / 6.9k evaluations; '
                 'lower = better; bar = mean)', fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(f'{FIG}/recent_44_selection_rules.png', dpi=150); plt.close(fig)
    # ---- 45: predictor
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    ax = axes[0]; ax.bar([0, 1], [37.2, 5.0], color=['#b5b3ad', '#2a78d6']); ax.set_xticks([0, 1]); ax.set_xticklabels(['old: n-term sum', 'new: distinct members'])
    ax.set_ylabel('seconds, all 2,898 KV tables'); ax.set_title('whole-product scoring time (Qwen, n = 10,493)', fontsize=9)
    ax = axes[1]; ax.bar([0, 1], [8.27e-3, 4.51e-4], color=['#b5b3ad', '#2a78d6']); ax.axhline(0.0060, color='#eb6834', ls='--', lw=1.2, label='GP noise sd')
    ax.set_xticks([0, 1]); ax.set_xticklabels(['old', 'new']); ax.set_ylabel('max |error| vs float64 (log loss)'); ax.legend(fontsize=8, frameon=False)
    ax.set_title('table accuracy (finding 270)', fontsize=9)
    ax = axes[2]; R64 = simres('sel_fl_jobs.txt', (0, 2)); R32 = simres('sel_fl32_jobs.txt')
    for i, (mm, col) in enumerate((('Llama', '#555555'), ('Qwen', '#2a78d6'))):
        for j, (R, lab) in enumerate(((R64, 'fp64 fit'), (R32, 'fp32 fit'))):
            v = [R[(mm, rep)][0] for rep in range(5) if (mm, rep) in R]
            if v: ax.scatter(np.full(len(v), 2 * i + j) + np.linspace(-0.1, 0.1, len(v)), v, s=18, color=col, alpha=1 if j == 0 else 0.5); ax.plot([2 * i + j - 0.25, 2 * i + j + 0.25], [np.mean(v)] * 2, color=col, lw=2)
    ax.set_xticks(range(4)); ax.set_xticklabels(['Llama fp64', 'Llama fp32', 'Qwen fp64', 'Qwen fp32'], fontsize=8)
    ax.set_ylabel('3-D length-free regret (%)'); ax.set_title('GP hyper-parameter fit precision in the search (exact FL; 271)', fontsize=9)
    for a_ in axes: a_.grid(alpha=0.3, axis='y')
    fig.tight_layout(); fig.savefig(f'{FIG}/recent_45_predictor.png', dpi=150); plt.close(fig)
    # ---- 46: seed and eps band
    def one(jobid):
        R = {}
        try: t = open(f'{OUT}/{jobid}.out').read()
        except FileNotFoundError: return R
        for mm in ('Llama', 'Qwen'):
            if '=== ' + mm not in t: continue
            g = re.findall(r'\+ *(\d+) evals.*?LENGTH-FREE ([\d.]+)', t.split('=== ' + mm)[1].split('=== ')[0])
            if g: R[mm] = float(g[-1][1])
        return R
    SE = [('inherited (3.7k / 4.4k)', 1153243), ('grid 512 + 8 end points', 1153244), ('random 492 + 8 end points', 1153245)]
    EB = [('5%', 1153246), ('7.5%', 1153247), ('10% (current)', 1153248)]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.2))
    for ax, (items, tt) in zip(axes, ((SE, 'seed archive, equal TOTAL evaluations (~6.7k)'), (EB, 'eps band of the stage-1 sets (candidates)'))):
        for i, (lab, j) in enumerate(items):
            R = one(j)
            for k, (mm, col) in enumerate((('Llama', '#555555'), ('Qwen', '#2a78d6'))):
                if mm in R: ax.bar(i + (k - 0.5) * 0.35, R[mm], width=0.33, color=col, label=mm if i == 0 else None)
        ax.set_xticks(range(len(items))); ax.set_xticklabels([l for l, _ in items], fontsize=8.5); ax.set_ylabel('3-D length-free regret (%)')
        ax.set_title(tt, fontsize=9.5); ax.grid(alpha=0.3, axis='y'); ax.legend(fontsize=8, frameon=False)
    # widening probe (finding 272; stage2_pal V): measured predicted-front configs of the WIDENED product, 150 per group
    ax = axes[2]; W2 = {'Llama': {'in-band': (129, 150), 'out-of-band': (78, 150)}, 'Qwen': {'in-band': (134, 150), 'out-of-band': (75, 150)}}
    for i, g in enumerate(('in-band', 'out-of-band')):
        for k, (mm, col) in enumerate((('Llama', '#555555'), ('Qwen', '#2a78d6'))):
            k_, n_ = W2[mm][g]; ph = k_ / n_; z = 1.96; den = 1 + z * z / n_; c_ = (ph + z * z / (2 * n_)) / den
            hw = z * np.sqrt(ph * (1 - ph) / n_ + z * z / (4 * n_ * n_)) / den
            ax.bar(i + (k - 0.5) * 0.35, 100 * ph, width=0.33, color=col, label=mm if i == 0 else None,
                   yerr=[[100 * (ph - c_ + hw)], [100 * (c_ + hw - ph)]], capsize=3, ecolor='#222222')
    ax.set_xticks([0, 1]); ax.set_xticklabels(['in-band members only (control)', 'uses an out-of-band member'], fontsize=8.5)
    ax.set_ylabel('% of probes on the measured front'); ax.set_ylim(0, 100); ax.grid(alpha=0.3, axis='y'); ax.legend(fontsize=8, frameon=False)
    ax.set_title('widening probe: predicted-front configs, measured (higher = better)', fontsize=9.5)
    fig.suptitle('Search simulation (MOO 4-D selection, one replicate each; regret: lower = better) and the widening probe (95% Wilson CI)', fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig(f'{FIG}/recent_46_seed_eps.png', dpi=150); plt.close(fig)
    # ---- 48: stage-2 search progress from each arm's final archive (rows are stored in measurement order: the 520-config seed,
    # then 50 per round). Length-free regret at every evaluation count: per budget orthant (3-D: wbits x eff_kv, 4-D: attention x
    # MLP x eff_kv cost, 12 quantile levels per axis) the best measured loss vs the best loss either arm ever found there.
    ARMDIR = {'Llama-3.1-8B-Instruct': ('cov3_s128', 'moo4_s128'), 'Qwen2.5-7B-Instruct': ('cov3_reg', 'moo4_reg')}
    CF_ = {'Llama-3.1-8B-Instruct': 'config/llama.json', 'Qwen2.5-7B-Instruct': 'config/qwen2.json'}
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.4), squeeze=False)
    for c, m in enumerate(MODELS):
        cfg = json.load(open(CF_[m]))[m]; nb = int(cfg['n_block']); numel = {k: v[0] * v[1] for k, v in cfg['linear_shape'].items()}
        tot = sum(numel.values()) * nb; D = {}
        for a in ARMDIR[m]:
            fs = glob.glob(f'save/awq_table/bo3/{m}_eps_{a}/iter_*.stats')
            if not fs: continue
            S_ = json.load(open(max(fs, key=lambda q: int(q.rsplit('_', 1)[1].split('.')[0])))); R = S_['archive']
            part = lambda key_: np.array([sum(numel[n] * b for n in r[0]['q']['w'] if key_ in n for b in r[0]['q']['w'][n]) for r in R]) / tot
            D[a] = dict(y=np.log([r[1] for r in R]), w=np.array([r[2] for r in R]), k=np.array([r[3] for r in R]),
                        att=part('self_attn'), mlp=part('mlp'), rounds=S_['iteration'])
        if not D: continue
        U = {q: np.concatenate([d[q] for d in D.values()]) for q in ('y', 'w', 'k', 'att', 'mlp')}
        for row, axes_q in enumerate((('w', 'k'), ('att', 'mlp', 'k'))):
            G = [np.quantile(U[q], np.linspace(0.02, 0.98, 12)) for q in axes_q]
            def best(d, n):
                M = [d[q][:n][None, :] <= g[:, None] for q, g in zip(axes_q, G)]; y = d['y'][:n]; out = []
                for i in range(12):
                    if len(M) == 2: mk = M[0][i][None, :] & M[1]
                    else: mk = (M[0][i][None, None, :] & M[1][:, None, :] & M[2][None, :, :]).reshape(-1, len(y))
                    out.append(np.where(mk, y[None, :], np.inf).min(1))
                return np.concatenate(out)
            ref = np.minimum.reduce([best(d, len(d['y'])) for d in D.values()]); ok = np.isfinite(ref); ax = axes[row, c]
            for a, d in D.items():
                ns = list(range(520, len(d['y']) + 1, 250)) + [len(d['y'])]
                rg = [100 * np.mean(np.expm1(np.where(np.isfinite(b_), b_, U['y'].max())[ok] - ref[ok])) for b_ in (best(d, n) for n in ns)]
                k_ = 'cov3_reg' if a.startswith('cov3') else 'moo4_reg'
                ax.plot(ns, rg, '-', color=COL[k_], lw=1.6, label=LAB[k_])
                ax.annotate(f'{rg[-1]:.2f}%', (ns[-1], rg[-1]), textcoords='offset points', xytext=(4, 0), fontsize=8, color=COL[k_], va='center')
            ax.set_yscale('log'); ax.grid(alpha=0.3, which='both'); ax.tick_params(labelsize=8)
            ax.set_title(f"{MODELS[m]['short']}: {'3-D (wbits x eff_kv)' if row == 0 else '4-D (attention x MLP x eff_kv)'} budgets", fontsize=10, color=INK_)
            ax.set_xlabel('measured configs (seed 520, then 50 per round)', fontsize=9); ax.set_ylabel('length-free regret (%, log scale)', fontsize=9)
            if row == 0 and c == 0: ax.legend(fontsize=8.5, frameon=False)
    fig.suptitle('Stage-2 search progress (lower = better): best measured loss per memory budget vs the best either search found there\n'
                 'Llama: stride-128 KV set, fixed predictor; Qwen: older predictor', fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(f'{FIG}/recent_48_search_progress.png', dpi=150); plt.close(fig)
    # ---- 49: why the 3-D and 4-D final picks differ on RULER (why_grid_wins.py MODE=arms -> arms_diff.json): the two picks at every
    # budget where they differ, absolute values side by side (pairs joined by a thin line); pooled over the budgets where one is
    # significantly better: failure types of the flipped examples (read from the generations), tasks, and the logits at the
    # first generated token where the two answers diverge.
    AJ = f'{TW}/arms_diff.json'
    if os.path.exists(AJ):
        for m, rows_ in json.load(open(AJ)).items():
            if m.startswith('_'): continue
            dif = [r for r in rows_ if not r['same'] and not r.get('incomplete')]
            if not dif: continue
            sig = [r for r in dif if r['sig']]
            fig, axes = plt.subplots(2, 3, figsize=(17, 9.4))
            C3, C4 = COL['cov3_reg'], COL['moo4_reg']
            for ax, (xl, fx) in zip(axes[0], (('attention weight bits (size-weighted)', lambda r, i: r['alloc'][i]['attn']),
                                              ('held-out objective (search loss on held-out documents)', lambda r, i: r['heldout'][i]),
                                              ('RULER seed 1 (selection tasks)', lambda r, i: r['s1'][i] if r['s1'] else np.nan))):
                for r in dif:
                    x_ = [fx(r, 0), fx(r, 1)]; y_ = r['acc']
                    if not all(np.isfinite(x_)): continue
                    ax.plot(x_, y_, '-', color='#bbbbbb', lw=0.8, zorder=1)
                    for i, c_ in ((0, C3), (1, C4)):
                        ax.scatter(x_[i], y_[i], s=34 if r['sig'] else 14, color=c_, edgecolor='black' if r['sig'] else 'none', lw=0.6, zorder=2)
                ax.set_xlabel(xl, fontsize=9); ax.set_ylabel('RULER seed 0 (13 tasks)', fontsize=9); ax.grid(alpha=0.3); ax.tick_params(labelsize=8)
            axes[0, 0].scatter([], [], color=C3, label='3-D pick'); axes[0, 0].scatter([], [], color=C4, label='4-D pick')
            axes[0, 0].scatter([], [], s=34, color='white', edgecolor='black', label='significant budget'); axes[0, 0].legend(fontsize=8, frameon=False)
            from scipy.stats import spearmanr
            dd = lambda f: (np.array([f(r) for r in dif], float), np.array([r['diff'] for r in dif]))
            for ax, f, nm in ((axes[0, 0], lambda r: r['alloc'][0]['attn'] - r['alloc'][1]['attn'], 'attention bits'),
                              (axes[0, 1], lambda r: r['heldout'][0] - r['heldout'][1], 'held-out loss'),
                              (axes[0, 2], lambda r: (r['s1'][0] - r['s1'][1]) if r['s1'] else np.nan, 'seed-1 RULER')):
                x_, y_ = dd(f); ok = np.isfinite(x_); rho = spearmanr(x_[ok], y_[ok])[0]
                ax.set_title(f'{len(dif)} budgets where the picks differ; rank corr. of the\nRULER gap with the {nm} gap: {rho:+.2f}', fontsize=9.5, color=INK_)
            if sig:
                FT = ['partial', 'wrong value', 'loop', 'QA miss', 'near-miss', 'no answer']; W_, L_ = {}, {}
                for r in sig:
                    li = 1 if r['sig'] > 0 else 0
                    for k_, v in r['fail'][li].items(): L_[k_] = L_.get(k_, 0) + v
                    for k_, v in r['fail'][1 - li].items(): W_[k_] = W_.get(k_, 0) + v
                ax = axes[1, 0]; xs_ = np.arange(len(FT))
                ax.bar(xs_ - 0.2, [W_.get(f, 0) for f in FT], 0.38, color='#4a8f5a', label='better pick (winner)')
                ax.bar(xs_ + 0.2, [L_.get(f, 0) for f in FT], 0.38, color='#c0504d', label='worse pick (loser)')
                ax.set_xticks(xs_); ax.set_xticklabels(FT, fontsize=8, rotation=15); ax.legend(fontsize=8, frameon=False); ax.grid(alpha=0.3, axis='y')
                ax.set_ylabel('flipped examples (one pick right, other wrong)', fontsize=9)
                ax.set_title(f'failure type of the wrong answer, from the generations\n({len(sig)} significant budgets pooled)', fontsize=9.5, color=INK_)
                TS = sorted(sig[0]['task'], key=lambda t: -np.mean([r['task'][t][0 if r['sig'] > 0 else 1] - r['task'][t][1 if r['sig'] > 0 else 0] for r in sig]))
                ax = axes[1, 1]; xs_ = np.arange(len(TS))
                ax.bar(xs_ - 0.2, [np.mean([r['task'][t][0 if r['sig'] > 0 else 1] for r in sig]) for t in TS], 0.38, color='#4a8f5a', label='winner')
                ax.bar(xs_ + 0.2, [np.mean([r['task'][t][1 if r['sig'] > 0 else 0] for r in sig]) for t in TS], 0.38, color='#c0504d', label='loser')
                ax.set_xticks(xs_); ax.set_xticklabels([t.replace('niah_', '').replace('ruler_', '') for t in TS], fontsize=7.5, rotation=45, ha='right')
                ax.set_ylabel('RULER task accuracy (%)', fontsize=9); ax.legend(fontsize=8, frameon=False); ax.grid(alpha=0.3, axis='y')
                ax.set_title('per task, mean over the significant budgets', fontsize=9.5, color=INK_)
                dv = [x for r in sig for x in r['diverge'] if x['loser'] == (1 if r['sig'] > 0 else 0) and x['pos'] not in (None, 'None')]
                ax = axes[1, 2]
                if dv:
                    lp = np.array([float(x['lp_winner']) for x in dv]); top = np.mean([x['intop5'] in (True, 'True') for x in dv])
                    ax.hist(np.exp(lp), bins=np.linspace(0, 0.5, 26), color='#c0504d', alpha=0.85)
                    ax.set_xlabel("loser's probability of the winner's token", fontsize=9); ax.set_ylabel('flipped examples', fontsize=9); ax.grid(alpha=0.3)
                    ax.set_title(f"at the first generated token where the answers diverge\n(median position {np.median([float(x['pos']) for x in dv]):.0f}; winner's token in loser's top-5: {top:.0%})", fontsize=9.5, color=INK_)
            fig.suptitle(f"{MODELS[m]['short']}: why the 3-D and 4-D final picks score differently on RULER (same memory budget; all lengths)", fontsize=11)
            fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(f"{FIG}/recent_49_arms_why_{m.split('-')[0]}.png", dpi=150); plt.close(fig)
    # ---- 50: where each space wins and how to pick (arms_diff.json '_replay'): left, at every budget where one pick is significantly
    # better, how the winner and the loser spend the memory (absolute, side by side); right, the replayed choice rules (mean
    # seed-0 RULER over every budget where the picks differ, per model; oracle = the better pick by seed 0).
    if os.path.exists(AJ):
        J_ = json.load(open(AJ)); RP = J_.get('_replay')
        allr = [(m, r) for m, rows_ in J_.items() if not m.startswith('_') for r in rows_ if not r['same'] and not r.get('incomplete')]
        if RP and allr:
            fig, axes = plt.subplots(1, 3, figsize=(19, 5.4), gridspec_kw=dict(width_ratios=[1.5, 1, 1]))
            ax = axes[0]; sig_ = [(m, r) for m, r in allr if r['sig']]; FK_ = [('attn', 'attention W'), ('mlp', 'MLP W'), ('kb', 'K bits'), ('vb', 'V bits')]
            xs_ = np.arange(len(sig_))
            for j, (f, nm) in enumerate(FK_):
                w_ = [r['alloc'][0 if r['sig'] > 0 else 1][f] for _, r in sig_]; l_ = [r['alloc'][1 if r['sig'] > 0 else 0][f] for _, r in sig_]
                ax.scatter(xs_ + (j - 1.5) * 0.18, w_, marker='o', s=30, color=['#2a78d6', '#7a7974', '#4a8f5a', '#b5651d'][j], label=f'{nm}: winner (filled) / loser (open)')
                ax.scatter(xs_ + (j - 1.5) * 0.18, l_, marker='o', s=30, facecolor='white', edgecolor=['#2a78d6', '#7a7974', '#4a8f5a', '#b5651d'][j], lw=1.2)
                for x_, a_, b_ in zip(xs_ + (j - 1.5) * 0.18, w_, l_): ax.plot([x_, x_], [a_, b_], '-', color='#cccccc', lw=0.8, zorder=0)
            ax.set_xticks(xs_); ax.set_xticklabels([f"{m.split('-')[0][:5]}\n{r['L'] // 1024}K{r['suf']}\n{r['b']:.2f} GiB\n{'3-D' if r['sig'] > 0 else '4-D'} wins" for m, r in sig_], fontsize=7, rotation=0)
            ax.set_ylabel('bits (size-weighted mean)', fontsize=9); ax.grid(alpha=0.3, axis='y'); ax.legend(fontsize=7.5, frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2)
            ax.set_title('where one space wins significantly: how winner and loser spend the same memory', fontsize=10, color=INK_)
            names = list(RP); models_ = [mm for mm in J_ if not mm.startswith('_') and any(m_ == mm for m_, _ in allr)]
            for ax, mm in zip(axes[1:], models_):
                yv = [np.mean([r['acc'][c] for (m_, r), c in zip(allr, RP[nm]) if m_ == mm]) for nm in names]; xs_ = np.arange(len(names))
                cols = ['#2a78d6', '#eb6834', '#9a9a9a', '#9a9a9a', '#9a9a9a', '#4a8f5a', '#222222'][:len(names)]
                ax.bar(xs_, yv, 0.7, color=cols)
                for x_, v in zip(xs_, yv): ax.text(x_, v + 0.03, f'{v:.2f}', ha='center', fontsize=7.5)
                ax.set_ylim(min(yv) - 0.6, max(yv) + 0.35); ax.set_xticks(xs_); ax.set_xticklabels(names, fontsize=8, rotation=25, ha='right')
                ax.set_ylabel('mean RULER seed 0 (budgets where the picks differ)', fontsize=8.5); ax.grid(alpha=0.3, axis='y')
                ax.set_title(f"{MODELS[mm]['short']}: choosing between the two picks\n({sum(m_ == mm for m_, _ in allr)} budgets; seed 0 = truth)", fontsize=10, color=INK_)
            fig.suptitle('3-D vs 4-D stage 2: where each wins and how to pick the better config', fontsize=11)
            fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(f'{FIG}/recent_50_arms_pick.png', dpi=150); plt.close(fig)
    # ---- 51: the attention / MLP-aware objective panel (pricing_match.py MODE=panel -> attnmlp_panel.json, finding 279): same-budget
    # pair order of every objective variant vs RULER, per model x RULER length (absolute values; current objective outlined)
    PJ = f'{TW}/attnmlp_panel.json'
    if os.path.exists(PJ):
        Pn = json.load(open(PJ)); cells_ = [(m, L) for m in Pn for L in ('16384', '32768', '65536', '131072') if L in Pn[m]]
        VAR = ['base', 'jsd', 'ce', 'wt2', 'nqa', 'qmsum', 'len8k', 'len16k', 'full', 'damage attn', 'damage mlp', 'stream final']
        VLAB = {'base': 'current (gov 4K smargin)', 'jsd': 'JSD', 'ce': 'cross-entropy', 'wt2': 'wikitext2', 'nqa': 'narrativeqa', 'qmsum': 'qmsum',
                'len8k': 'gov 8K', 'len16k': 'gov 16K', 'full': 'whole document', 'damage attn': 'attention damage', 'damage mlp': 'MLP damage', 'stream final': 'final hidden-state error'}
        fig, axes = plt.subplots(1, 2, figsize=(16, 6.2))
        for ax, key_, ttl in ((axes[0], 'order', 'all same-budget pairs'), (axes[1], 'order_same', 'pairs with the SAME attention / MLP / K / V split')):
            M_ = np.array([[Pn[m][L]['res'].get(v, {}).get(key_, np.nan) for (m, L) in cells_] for v in VAR], float)
            im = ax.imshow(M_, cmap='viridis', vmin=0.4, vmax=1.0, aspect='auto')
            for i in range(M_.shape[0]):
                for j in range(M_.shape[1]):
                    if np.isfinite(M_[i, j]): ax.text(j, i, f'{M_[i, j]:.2f}', ha='center', va='center', fontsize=7.5, color='white' if M_[i, j] < 0.75 else 'black')
            ax.add_patch(plt.Rectangle((-0.5, -0.5), M_.shape[1], 1, fill=False, ec='#eb6834', lw=2))
            ax.set_xticks(range(len(cells_))); ax.set_xticklabels([f"{m.split('-')[0][:5]}\n{int(L) // 1024}K" for m, L in cells_], fontsize=8)
            ax.set_yticks(range(len(VAR))); ax.set_yticklabels([VLAB[v] for v in VAR], fontsize=8.5)
            ax.set_title(f'pair order vs RULER: {ttl}', fontsize=10, color=INK_); fig.colorbar(im, ax=ax, fraction=0.03)
        fig.suptitle('Objective variants on configs that vary the attention / MLP split (743 Llama, 642 Qwen; RULER gap > 2 pts): none beats the current loss everywhere', fontsize=10.5)
        fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(f'{FIG}/recent_51_objective_panel.png', dpi=150); plt.close(fig)
    # ---- 52 / 53: selection with per-layer bits (finding 282) and where the 4-D search measures vs where RULER wins (4-D bias)
    SJ_ = f'{TW}/attnmlp_selreplay.json'
    if os.path.exists(SJ_):
        Sr = json.load(open(SJ_)); RULES = ['lowest loss', 'loss + amount bits', 'loss + per-layer bits']; RC = ['#7a7974', '#b5b3ad', '#2a78d6']
        cells_ = [(m, L) for m in Sr for L in ('16384', '32768', '65536', '131072') if L in Sr[m]['selreplay']]
        # per budget (one panel per model x RULER length, one marker per rule at each budget's memory)
        fig, axes = plt.subplots(2, 4, figsize=(17, 7.2), sharey=True)
        for ax, (m, L) in zip(axes.ravel(), cells_):
            d_ = Sr[m]['selreplay'][L]; mx_ = np.array(d_.get('_mem', np.arange(len(d_[RULES[0]]))))
            for k, (rl, c_, mk_) in enumerate(zip(RULES, RC, ('s', 'D', 'o'))):
                ax.plot(mx_, d_[rl], marker=mk_, ms=6 if k == 2 else 5, lw=1.4 if k == 2 else 1, color=c_, label=rl, zorder=3 if k == 2 else 2)
            wins_ = sum(a_ < b_ - 1e-9 for a_, b_ in zip(d_[RULES[2]], d_[RULES[0]])); loss_ = sum(a_ > b_ + 1e-9 for a_, b_ in zip(d_[RULES[2]], d_[RULES[0]]))
            ax.set_title(f"{m.split('-')[0][:5]} {int(L) // 1024}K: per-layer better in {wins_}, worse in {loss_} of {len(mx_)}", fontsize=9, color=INK_)
            ax.grid(alpha=0.3); ax.set_xlabel('memory budget (GB)', fontsize=8.5)
        for ax in axes[:, 0]: ax.set_ylabel('RULER points below the best config in the box', fontsize=8.5)
        h_, l_ = axes[0, 0].get_legend_handles_labels(); fig.legend(h_, l_, loc='upper center', ncol=3, fontsize=9, frameon=False, bbox_to_anchor=(0.5, 0.955))
        fig.suptitle('Choosing one config per memory budget (each budget\'s window left out of the fit): 0 = picked the best measured config', fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(f'{FIG}/recent_52_selection_perlayer.png', dpi=150); plt.close(fig)
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
        for ax, m in zip(axes, Sr):
            bins_ = np.linspace(-2.2, 1.4, 37)
            ax.hist(Sr[m]['offsets_search'], bins=bins_, density=True, color='#eb6834', alpha=0.65, label=f"4-D search: every measured config ({len(Sr[m]['offsets_search'])})")
            ax.hist(Sr[m]['offsets_winners'], bins=bins_, density=True, color='#2a78d6', alpha=0.65, label=f"RULER's best config of each budget box ({len(Sr[m]['offsets_winners'])})")
            ax.axvline(0, color='#222222', lw=1, ls='--'); ax.text(0.02, ax.get_ylim()[1] * 0.92, 'lowest-loss split', fontsize=8)
            ax.set_xlabel('attention-minus-MLP bits relative to the lowest-loss split at the same weight bits', fontsize=8.5); ax.set_ylabel('density', fontsize=9)
            ax.set_title(f"{MODELS[m]['short']}: {np.mean(np.array(Sr[m]['offsets_search']) < -0.05):.0%} of the 4-D search's evaluations are attention-lighter", fontsize=9.5, color=INK_)
            ax.legend(fontsize=7.5, frameon=False, loc='upper left'); ax.grid(alpha=0.3)
        fig.suptitle('The 4-D search spends most of its budget where RULER never picks (finding 281)', fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(f'{FIG}/recent_53_4d_bias.png', dpi=150); plt.close(fig)
    # ---- 54: one-search designs in simulation (stage2_pal C; 5 paired random-500 archives): 3-D / 4-D / in-band regret at 1x and
    # 2x budget (absolute; dots = replicates)
    def simtab(jobfile):
        out = {}
        if not os.path.exists(f'{TW}/{jobfile}'): return out
        for j in open(f'{TW}/{jobfile}').read().split():
            f = f'{OUT}/{j}.out'
            if not os.path.exists(f): continue
            t = open(f).read(); mm_ = re.search(r'C ([a-z0-9]+) 1', t); x2 = 'SIM_ROUNDS=x2' in t
            if not mm_: continue
            for part in t.split('=== ')[1:]:
                mod = part.split('-')[0][:5]
                for ln in part.splitlines():
                    g = re.search(r'\+ *(\d+) evals, 1 seeds.*LENGTH-FREE ([\d.]+) \| 4-D FREE ([\d.]+)(?: \| BAND4 ([\d.]+))?', ln)
                    if g and ((x2 and int(g.group(1)) >= 12000) or (not x2 and 6000 <= int(g.group(1)) < 8000)):
                        out.setdefault((mm_.group(1).replace('cg3', ''), mod, '2x' if x2 else '1x'), []).append([float(g.group(2)), float(g.group(3)), float(g.group(4)) if g.group(4) else np.nan])
        return out
    ST = {}
    for jf in ('sel_mx_jobs.txt', 'sel_x2_jobs.txt', 'sel_bd_jobs.txt', 'sel_bdx2_jobs.txt'):
        for k_, v_ in simtab(jf).items(): ST.setdefault(k_, []).extend(v_)
    if ST:
        METH = [('cov3', '3-D search'), ('moo4', 'plain 4-D'), ('mx4', '4-D + 3-D radius'), ('hb4', '4-D + half 3-D batch'), ('bd4', '4-D in the RULER band')]
        fig, axes = plt.subplots(2, 3, figsize=(17, 8.4))
        for r_, mod in enumerate(('Llama', 'Qwen2')):
            for c_, (q, nm) in enumerate(((0, '3-D regret (wbits x eff_kv budgets)'), (1, '4-D regret (whole space)'), (2, '4-D regret inside the RULER band'))):
                ax = axes[r_, c_]; xs_ = np.arange(len(METH))
                for k, bud in enumerate(('1x', '2x')):
                    for i, (mk, _) in enumerate(METH):
                        v_ = np.array([row[q] for row in ST.get((mk, mod, bud), [])], float); v_ = v_[np.isfinite(v_)]
                        if not len(v_): continue
                        x_ = i + (k - 0.5) * 0.36
                        ax.bar(x_, v_.mean(), 0.34, color=['#9ec5ef', '#2a78d6'][k], label=(f'{bud} budget' if i == 0 or not ax.get_legend_handles_labels()[1].count(f'{bud} budget') else None))
                        ax.scatter(np.full(len(v_), x_), v_, s=8, color='#222222', zorder=3)
                ax.set_xticks(xs_); ax.set_xticklabels([n_ for _, n_ in METH], fontsize=7.5, rotation=15)
                ax.set_title(f'{mod}: {nm}', fontsize=9.5, color=INK_); ax.grid(alpha=0.3, axis='y'); ax.set_ylabel('length-free regret (%)', fontsize=8.5)
                if r_ == 0 and c_ == 0: ax.legend(fontsize=8, frameon=False)
        fig.suptitle('One stage-2 search: coverage of each view in simulation (lower = better; 1x = one search\'s budget, 2x = two searches\')', fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(f'{FIG}/recent_54_one_search.png', dpi=150); plt.close(fig)
    # ---- 47: where the picks go (copy)
    for mm in ('Llama', 'Qwen2'):
        src = f'{TW}/pool_picks/compare_picks_{mm}_all.png'
        if os.path.exists(src): shutil.copy(src, f'{FIG}/recent_47_picks_{mm}.png')
    print('wrote', *[f for f in sorted(os.listdir(FIG)) if f.startswith('recent_') and f[7:9] in ('43', '44', '45', '46', '47', '48', '49', '50', '51', '52', '53', '54')], flush=True)


if os.environ.get('VIZ_ONLY') == 'oct16':
    _figs_oct16(); sys.exit(0)


# ---- figures 55-59 (2026-10-21; user: "visualize the overall results", "why does knapsack show better? the previous results
# were not"). VIZ_ONLY=oct21 renders only these. Absolute values everywhere (no difference curves); paired counts in text.
#   recent_55_overall.png      RULER (13 tasks, seed 0) per budget, every length: our final (4-D search + selection), + the
#                              attention-share step (291), the matched grid (same stage-1 fronts / documents), MCKP from FP16
#                              (290) and the earlier MCKP (4-bit reference)
#   recent_55b_overall_slide.png  slide version of 55: ours vs MCKP (FP16 reference) only, grid dropped (2026-10-22)
#   recent_56_mckp_reference.png  why MCKP improved: per budget the attention and K bits of the 4-bit-reference MCKP (400 and
#                              20000 DP bins) vs the FP16-reference MCKP, with RULER of the two measured versions
#   recent_57_search_miss.png  4-D search objective (search documents): the best config the 4-D search measured in each
#                              budget's box, our final, and the MCKP pick (290 diagnosis)
#   recent_58_stage1_sets.png  the fix: stage-1 sets per axis (stage-1 loss vs bits), NSGA archive vs the added knapsack points
#   recent_59_longbench_e.png  LongBench-E (13 datasets) per 16K budget, Qwen: our final vs the matched grid
def _figs_oct21():
    TW = '/home1/leesangjun/cpu_jobs/actquant_twin'; INK_, MUT_ = '#222222', '#6b6a65'
    sys.argv = ['x']; sys.path.insert(0, TW)
    from labset import ruler_per_ex                                      # noqa: E402
    os.chdir(REPO)
    from utils.func import get_net_info                                  # noqa: E402
    TAG = 'awq_kivi_think_w234k234v234_g128r128_sk8'; key = lambda a: json.dumps(json.loads(a) if isinstance(a, str) else a, sort_keys=True)
    CUR = {'Llama-3.1-8B-Instruct': ('moo4_sm', '_full_reg_kvsm'), 'Qwen2.5-7B-Instruct': ('moo4_reg', '_full_reg')}
    # palette checked with the dataviz validator (light surface): all checks pass; line style is the second encoding
    C_F, C_A, C_M, C_G = '#e8692e', '#2a6fd6', '#1b8a5a', '#a05cc4'; C_M0 = '#9fd1b8'
    LENS = [(16384, '', '16K'), (16384, '_mid', '16K midpoints'), (32768, '', '32K'), (65536, '', '64K'), (131072, '', '128K')]
    IDX = {}
    def per_ex(m, L, a):                                                  # the most complete seed-0 run of this config at L
        if a is None: return None
        if (m, L) not in IDX:
            IDX[(m, L)] = {}
            for Dd in glob.glob(f'{AT}/*_{m}_*_t{L}*'):
                if os.path.exists(f'{Dd}/archs.csv'):
                    for r in csv.DictReader(open(f'{Dd}/archs.csv')): IDX[(m, L)].setdefault(key(r['arch_json']), []).append((Dd, r['idx']))
        best = None
        for Dd, i in IDX[(m, L)].get(key(a), []):
            v = ruler_per_ex(Dd, 'm_rot_a100', i, L, 0)
            if v and (best is None or len(v) > len(best)): best = v
        return best
    rb = np.random.default_rng(0)
    def sig(p, q):
        ks = sorted(set(p) & set(q)); d = np.array([p[x] - q[x] for x in ks], float)
        bs = d[rb.integers(len(d), size=(1000, len(d)))].mean(1); lo, hi = np.percentile(bs, [2.5, 97.5])
        return 1 if lo > 0 else (-1 if hi < 0 else 0)
    acc = lambda p: 100 * np.mean(list(p.values())) if p else np.nan
    def csvmap(pat):
        D = glob.glob(pat)
        return {r['budget']: r for r in csv.DictReader(open(f'{D[0]}/archs.csv'))} if D and os.path.exists(f'{D[0]}/archs.csv') else {}
    # ---- 55: overall RULER per budget
    P55 = {}
    for m, (arm, gfx) in CUR.items():
        for L, suf, nm in LENS:
            ef = f'{TW}/eval_t{L}{suf}_bo3_{arm}_sgrid.json'
            if not os.path.exists(ef) or m not in json.load(open(ef)): continue
            E = json.load(open(ef))[m]['budgets']; bs = sorted(E, key=float)
            G = csvmap(f'{AT}/2610072200_{m}_{TAG}_t{L}{suf}_sgridpicks{gfx}'); MK = csvmap(f'{AT}/2610150100_{m}_{TAG}_t{L}{suf}_mckpfp16')
            M0 = csvmap(f'{AT}/2610150100_{m}_{TAG}_t{L}{suf}_mckppicks'); CH = csvmap(f'{AT}/2610200000_{m}_{TAG}_t{L}{suf}_attnshare_{arm}_chosen')
            S = {k_: [] for k_ in ('final', 'attn', 'grid', 'mckp', 'mckp0')}
            for b in bs:
                fa = E[b].get('one seed+grid arch'); S['final'].append(per_ex(m, L, fa))
                S['attn'].append(per_ex(m, L, CH[b]['arch_json']) if b in CH else None)
                S['grid'].append(per_ex(m, L, G[b]['arch_json']) if b in G else None)
                S['mckp'].append(per_ex(m, L, MK[b]['arch_json']) if b in MK else None)
                S['mckp0'].append(per_ex(m, L, M0[b]['arch_json']) if b in M0 else None)
            P55[(m, nm)] = (L, [float(b) for b in bs], S, bool(CH))
    if P55:
        fig, axes = plt.subplots(2, len(LENS), figsize=(19, 8.2), squeeze=False)
        for r_, m in enumerate(CUR):
            for c_, (L, suf, nm) in enumerate(LENS):
                ax = axes[r_, c_]
                if (m, nm) not in P55: ax.axis('off'); continue
                L, xs, S, has_ch = P55[(m, nm)]
                ours = [a_ if (has_ch and a_) else f_ for a_, f_ in zip(S['attn'], S['final'])]   # adopted final (291: Qwen)
                for k_, col, ls, lw, lab in (('mckp0', C_M0, ':', 1.2, 'MCKP, earlier (4-bit reference)'), ('grid', C_G, '--', 1.3, 'grid (same stage-1 fronts)'),
                                             ('mckp', C_M, '-.', 1.5, 'MCKP (FP16 reference)'), ('final', C_F, '-', 1.8, 'ours: 4-D search + selection')):
                    y = [acc(p) for p in S[k_]]
                    if np.isfinite(y).any(): ax.plot(xs, y, ls, marker='o', ms=3.2, color=col, lw=lw, label=lab)
                if has_ch:
                    y = [acc(p) for p in ours]; ax.plot(xs, y, '-', marker='s', ms=3.6, color=C_A, lw=1.8, label='ours + attention-share step')
                txt = []
                for k_, nm_ in (('grid', 'grid'), ('mckp', 'MCKP')):
                    s_ = [sig(o, q) for o, q in zip(ours, S[k_]) if o and q]
                    if s_: txt.append(f'vs {nm_}: {sum(v > 0 for v in s_)} better, {sum(v < 0 for v in s_)} worse of {len(s_)}')
                ax.text(0.98, 0.03, '\n'.join(txt), transform=ax.transAxes, ha='right', va='bottom', fontsize=7.8, color=INK_)
                ax.set_title(f"{MODELS[m]['short']}, RULER@{nm}", fontsize=10, color=INK_)
                ax.set_xlabel(f'memory budget (GiB at {L // 1024}K)', fontsize=8.5); ax.grid(alpha=0.3); ax.tick_params(labelsize=8)
                if c_ == 0: ax.set_ylabel('RULER, 13 tasks (seed 0)', fontsize=9)
        hl = {}
        for ax_ in axes.ravel():
            for h_, l_ in zip(*ax_.get_legend_handles_labels()): hl.setdefault(l_, h_)
        fig.legend(list(hl.values()), list(hl.keys()), fontsize=9, frameon=False, loc='upper center', bbox_to_anchor=(0.5, 0.955), ncol=len(hl))
        fig.suptitle('Overall result per memory budget (absolute RULER; counts = paired 95% bootstrap over RULER examples, "ours" = the adopted final)', fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig(f'{FIG}/recent_55_overall.png', dpi=150); plt.close(fig)
        # 55b (2026-10-22, deck; user: "we don't need grid as baselines"): one row per model x one column per length, ours (the
        # adopted final, attention-share step where it exists) vs MCKP (FP16 reference) only; star / triangle = paired 95% vs MCKP
        fig, axes = plt.subplots(2, len(LENS), figsize=(13.3, 6.3), squeeze=False)
        for r_, m in enumerate(CUR):
            for c_, (L, suf, nm) in enumerate(LENS):
                ax = axes[r_, c_]
                if (m, nm) not in P55: ax.axis('off'); continue
                L, xs, S, has_ch = P55[(m, nm)]
                ours = [a_ if (has_ch and a_) else f_ for a_, f_ in zip(S['attn'], S['final'])]
                ym = [acc(p) for p in S['mckp']]; yo = [acc(p) for p in ours]
                # 2026-10-22 evening (finding 303): band = MCKP +- the smallest paired gap one RULER seed detects (80% power,
                # 2.8 sd(d) / sqrt(n) over the examples of that budget); the attention-share step is withdrawn, its Qwen picks
                # stay as the measured previous final
                md = [2.8 * np.std([100 * (o[x] - q[x]) for x in set(o) & set(q)], ddof=1) / np.sqrt(len(set(o) & set(q))) if o and q else np.nan
                      for o, q in zip(ours, S['mckp'])]
                ax.fill_between(xs, np.array(ym) - md, np.array(ym) + md, color=C_M, alpha=0.13, lw=0, label='MCKP +- gap one RULER seed detects')
                ax.plot(xs, ym, '-.', marker='o', ms=3.5, color=C_M, lw=1.5, label='MCKP (FP16 reference)')
                ax.plot(xs, yo, '-', marker='o', ms=3.5, color=C_A, lw=1.8, label='previous final (4-D search + selection)')
                nt = sum(abs(a_ - b_) < w_ for a_, b_, w_ in zip(yo, ym, md) if np.isfinite(w_)); nn = int(np.isfinite(md).sum())
                nb = nw = 0
                for x_, y_, o, q in zip(xs, yo, ours, S['mckp']):
                    if o and q:
                        s_ = sig(o, q)
                        if s_ > 0: ax.plot(x_, y_, marker='*', ms=12, color=C_A, mec='white', zorder=4); nb += 1
                        elif s_ < 0: ax.plot(x_, y_, marker='v', ms=9, color=C_A, mec='white', zorder=4); nw += 1
                ax.text(0.97, 0.04, f'{nb} better, {nw} worse\n{nt} of {nn} inside band', transform=ax.transAxes, ha='right', va='bottom', fontsize=9, color=INK_)
                ax.set_title(f'RULER@{nm}', fontsize=10.5); ax.grid(alpha=0.3); ax.tick_params(labelsize=8)
                ax.set_xlabel(f'GiB at {L // 1024}K', fontsize=9)
            axes[r_, 0].set_ylabel(f"{MODELS[m]['short']}\nRULER (seed 0)", fontsize=10)
        hl = {}
        for ax_ in axes.ravel():
            for h_, l_ in zip(*ax_.get_legend_handles_labels()): hl.setdefault(l_, h_)
        from matplotlib.lines import Line2D
        hl['better / worse (paired 95%)'] = Line2D([], [], ls='', marker='*', ms=11, color=C_A)
        fig.legend(list(hl.values()), list(hl.keys()), fontsize=9.5, frameon=False, loc='upper center', ncol=len(hl), bbox_to_anchor=(0.5, 1.0))
        fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=0.6); fig.savefig(f'{FIG}/recent_55b_overall_slide.png', dpi=150); plt.close(fig)
    # ---- 56: why the FP16-reference MCKP is better than the earlier one
    def feat(a):
        a = json.loads(a) if isinstance(a, str) else a; w = a['q']['w']
        return (np.mean([np.mean(w[x]) for x in w if 'self_attn' in x]), np.mean([x[0] * (1 - p / 128) for x, p in zip(a['q']['k'], a['p']['k'])]))
    V56 = [('mckppicks', 'earlier: 4-bit reference, 400 bins', C_M0, ':'), ('mckpopt_fine', '4-bit reference, converged (20000 bins)', '#5f9e7f', '--'),
           ('mckpfp16', 'FP16 reference, converged (now)', C_M, '-')]
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    for r_, m in enumerate(CUR):
        for c_, (L, suf, nm) in enumerate(((16384, '', '16K'), (131072, '', '128K'))):
            for v_, lab, col, ls in V56:
                R = csvmap(f'{AT}/2610150100_{m}_{TAG}_t{L}{suf}_{v_}')
                if not R: continue
                bs = sorted(R, key=float); F = np.array([feat(R[b]['arch_json']) for b in bs]); xs = [float(b) for b in bs]
                axes[r_, 0 if c_ == 0 else 1].plot(xs, F[:, 0], ls, marker='o', ms=3, color=col, label=f'{lab}: attention')
                axes[r_, 0 if c_ == 0 else 1].plot(xs, F[:, 1], ls, marker='^', ms=3.5, color=col, alpha=0.75, label=f'{lab}: K (bits x kept)')
                if c_ == 0:
                    y = [acc(per_ex(m, L, R[b]['arch_json'])) for b in bs]
                    if np.isfinite(y).sum() >= 3: axes[r_, 2].plot(xs, y, ls, marker='o', ms=3.5, color=col, label=lab)
            for j_ in (0, 1):
                axes[r_, j_].set_title(f"{MODELS[m]['short']}, MCKP picks at {('16K', '128K')[j_]}: attention bits (o) and K effective bits (^)", fontsize=9)
                axes[r_, j_].set_xlabel(f"memory budget (GiB at {('16K', '128K')[j_]})", fontsize=8.5); axes[r_, j_].grid(alpha=0.3)
            axes[r_, 2].set_title(f"{MODELS[m]['short']}, RULER@16K of the measured MCKP versions", fontsize=9); axes[r_, 2].grid(alpha=0.3)
            axes[r_, 2].set_xlabel('memory budget (GiB at 16K)', fontsize=8.5); axes[r_, 2].set_ylabel('RULER (seed 0)', fontsize=8.5)
    axes[0, 0].set_ylabel('bits', fontsize=9); axes[1, 0].set_ylabel('bits', fontsize=9)
    h_, l_ = axes[0, 0].get_legend_handles_labels(); fig.legend(h_, l_, fontsize=8, frameon=False, loc='upper center', bbox_to_anchor=(0.5, 0.95), ncol=3)
    fig.suptitle('Why MCKP improved: single-module losses measured from FP16 (not from the all-4-bit model) keep attention and K bits; '
                 'converging the DP alone does not', fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.86)); fig.savefig(f'{FIG}/recent_56_mckp_reference.png', dpi=150); plt.close(fig)
    # ---- 57: search miss -- 4-D objective of the archive's best in box, our final, the MCKP pick
    CFG_ = {'Llama-3.1-8B-Instruct': 'config/llama.json', 'Qwen2.5-7B-Instruct': 'config/qwen2.json'}
    fig, axes = plt.subplots(2, len(LENS), figsize=(19, 7.6), squeeze=False)
    for r_, (m, (arm, gfx)) in enumerate(CUR.items()):
        D = f'{AT}/2610200000_{m}_mckpdiag'
        if not glob.glob(f'{D}/proxy_reg/*.jsonl'): continue
        cfg = json.load(open(CFG_[m]))[m]; A = [(e[0], e[1]) for e in json.load(open(f'{AT}/bo3/{m}_eps_{arm}/iter_200.stats'))['archive'] if e[1] > 0]
        MAP = json.load(open(f'{D}/map.json')); arch = json.load(open(f'{D}/cand.stats'))['archive']
        Rg = {x['u']: x['new'] for x in map(json.loads, open(glob.glob(f'{D}/proxy_reg/*.jsonl')[0]))}
        use = {}
        for x in MAP: use.setdefault((x['L'], x['suf'], x['budget']), {})[x['source']] = x['u']
        val = np.array([v for _, v in A]); MEM = {}
        for c_, (L, suf, nm) in enumerate(LENS):
            if L not in MEM: MEM[L] = np.array([get_net_info(a, cfg, {'w': 128, 'k': 128, 'v': 128}, n_token=L, residual_length=128, attn_sink=8)['memory'] / 2 ** 30 for a, _ in A])
            bs = sorted([b for (L_, s_, b) in use if L_ == L and s_ == suf], key=float); xs = [float(b) for b in bs]
            box = [val[np.abs(MEM[L] - float(b)) <= 0.005 * float(b)].min() if (np.abs(MEM[L] - float(b)) <= 0.005 * float(b)).any() else np.nan for b in bs]
            ax = axes[r_, c_]
            ax.plot(xs, box, ':', marker='o', ms=3, color=MUT_, label='best config the 4-D search measured in the budget box')
            ax.plot(xs, [Rg.get(use[(L, suf, b)].get('final'), np.nan) for b in bs], '-', marker='o', ms=3, color=C_F, label='ours (selected final)')
            ax.plot(xs, [Rg.get(use[(L, suf, b)].get('mckp'), np.nan) for b in bs], '-.', marker='o', ms=3, color=C_M, label='MCKP pick (FP16 reference)')
            ax.set_yscale('log'); ax.grid(alpha=0.3, which='both'); ax.tick_params(labelsize=8)
            ax.set_title(f"{MODELS[m]['short']}, budgets at {nm}", fontsize=9.5); ax.set_xlabel(f'memory budget (GiB at {L // 1024}K)', fontsize=8.5)
            if c_ == 0: ax.set_ylabel('4-D search objective\n(search documents, lower = better)', fontsize=8.5)
    h_, l_ = axes[0, 0].get_legend_handles_labels(); fig.legend(h_, l_, fontsize=9, frameon=False, loc='upper center', bbox_to_anchor=(0.5, 0.95), ncol=3)
    fig.suptitle('Search miss at high budgets: the MCKP pick has a lower objective than every config the 4-D search measured near that budget '
                 '(the box values are optimistic: best of 100s)', fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(f'{FIG}/recent_57_search_miss.png', dpi=150); plt.close(fig)
    # ---- 58: the fix -- stage-1 sets per axis, NSGA archive vs added knapsack points (stride 128 / last 512 for every axis)
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    for r_, m in enumerate(CUR):
        for c_, ax_n in enumerate(('attn', 'mlp', 'kv')):
            f_ = f'{AT}/rescored/2610200000_{m}_{ax_n}_v2/iter_0.stats'; ax = axes[r_, c_]
            if not os.path.exists(f_): ax.axis('off'); continue
            Sv = json.load(open(f_))['archive']; g = 'kv' if ax_n == 'kv' else 'w'; De = f'{AT}/2610200000_{m}_s1v2_env_{g}'
            ek = {key(e[0]) for e, a_ in zip(json.load(open(f'{De}/cand.stats'))['archive'], json.load(open(f'{De}/axis.json'))) if a_ == ax_n}
            isk = np.array([key(e[0]) in ek for e in Sv]); c = np.array([e[2] for e in Sv]); j = np.array([e[1] for e in Sv])
            ax.scatter(c[~isk], j[~isk], s=5, color='#bdbbb4', label='NSGA stage-1 archive', zorder=1)
            ax.scatter(c[isk], j[isk], s=9, color=C_M, label='added knapsack points', zorder=2)
            o = np.lexsort((j, c)); b_ = np.inf; fr = []
            for i in o:
                if j[i] < b_: fr.append(i); b_ = j[i]
            ax.plot(c[fr], j[fr], '-', color=INK_, lw=1, label='front of the new set', zorder=3)
            ax.set_yscale('log'); ax.grid(alpha=0.3, which='both'); ax.tick_params(labelsize=8)
            ax.set_title(f"{MODELS[m]['short']}, {dict(attn='attention weights', mlp='MLP weights', kv='KV cache')[ax_n]}: "
                         f"{isk.sum()} knapsack / {(~isk).sum()} NSGA, {isk[fr].sum()} of {len(fr)} front points", fontsize=8.8)
            ax.set_xlabel('weight bits (wbits)' if g == 'w' else 'effective KV bits', fontsize=8.5)
            if c_ == 0: ax.set_ylabel('stage-1 loss (stride 128 / last 512)', fontsize=8.5)
    h_, l_ = axes[0, 0].get_legend_handles_labels(); fig.legend(h_, l_, fontsize=9, frameon=False, loc='upper center', bbox_to_anchor=(0.5, 0.95), ncol=3)
    fig.suptitle('The fix (running): stage-1 sets = NSGA archive + per-axis knapsack points, all scored in one window; the 4-D search is rerun on them', fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(f'{FIG}/recent_58_stage1_sets.png', dpi=150); plt.close(fig)
    # ---- 59: LongBench-E, Qwen 16K budgets (dataset mean of per-bucket means)
    D59 = glob.glob(f'{AT}/2610190000_Qwen2.5-7B-Instruct_*_t16384_lbe_picks')
    if D59:
        def lbe(i):
            f_ = f'{D59[0]}/m_rot_a100/result_{i}.json'
            if not os.path.exists(f_): return np.nan
            x = json.load(open(f_)).get('longbench_e', {}); ds = [d for d in x if not d.startswith('_')]
            return np.mean([np.mean(list(x[d].values())) for d in ds]) if len(ds) == 13 else np.nan
        rows = list(csv.DictReader(open(f'{D59[0]}/archs.csv'))); ser = {}
        for r in rows:
            for b in r['budgets'].replace(';', ' ').split():
                for s_ in r['source'].replace('+', ';').split(';'): ser.setdefault(s_.replace('final', '4-D final') if s_ == 'final' else s_, {})[float(b)] = lbe(r['idx'])
        fig, ax = plt.subplots(figsize=(7.5, 4.6))
        for s_, col, ls, lab in (('grid', C_G, '--', 'grid (same stage-1 fronts)'), ('MCKP', C_M, '-.', 'MCKP (FP16 reference)'), ('4-D final', C_F, '-', 'ours (RULER-selected final)')):
            if s_ in ser:
                xs = sorted(ser[s_]); y = [ser[s_][x] for x in xs]
                if np.isfinite(y).any(): ax.plot(xs, y, ls, marker='o', ms=4, color=col, label=lab)
        ax.set_xlabel('memory budget (GiB at 16K)'); ax.set_ylabel('LongBench-E (13 datasets)'); ax.grid(alpha=0.3); ax.legend(fontsize=8.5, frameon=False)
        ax.set_title('Qwen2.5-7B, LongBench-E per 16K budget\nours vs grid, paired over 3,668 examples: 4.03 +6.4*, 4.21 +9.0*, 4.57 -2.5*, 5.12 -0.8*, 5.30 -1.1*, rest tie', fontsize=9)
        fig.tight_layout(); fig.savefig(f'{FIG}/recent_59_longbench_e.png', dpi=150); plt.close(fig)
    print('wrote', *[f for f in sorted(os.listdir(FIG)) if f.startswith('recent_5') and f[7:9] in ('55', '56', '57', '58', '59')], flush=True)


if os.environ.get('VIZ_ONLY') == 'oct21':
    _figs_oct21(); sys.exit(0)


# ---- figure 60 (2026-10-21; user: "visualize them" -- the gov vs wikitext stage-1 comparison, finding 298). VIZ_ONLY=s1cmp.
#   recent_60_gov_vs_wikitext.png  per model x component: every front member of the gov-calibrated and the wikitext-calibrated
#   stage-1 search, re-measured on HELD-OUT gov documents 8-15 (mean over documents; whiskers = min / max over documents), and
#   each search's attainment curve (best held-out loss at <= that cost). Absolute values only; the paired gap is in the titles.
def _figs_s1cmp():
    C_G, C_W, INK_ = '#2a6fd6', '#e8692e', '#222222'
    # 2026-10-21 (user: "testing on gov docs might be unfair"): three yardsticks, one row each -- held-out gov (the gov arm's
    # corpus), held-out wikitext (the wikitext arm's corpus), narrativeqa 8 x 8K (used by neither)
    YS = [('proxy_ho', 'held-out gov_report docs 8-15'), ('proxy_wt2', 'held-out wikitext windows'), ('proxy_nqa', 'narrativeqa 8 x 8K (neither)')]
    fig, axes = plt.subplots(3, 4, figsize=(21, 13.5))
    for r_, (SUB, ylab) in enumerate(YS):
      for c_, (m, ax_n) in enumerate([(m_, a_) for m_ in MODELS for a_ in ('attn', 'mlp')]):
            D = f'{AT}/2610210000_{m}_frcmp_{ax_n}'; ax = axes[r_, c_]
            if not os.path.exists(f'{D}/meta.json'): ax.axis('off'); continue
            meta = json.load(open(f'{D}/meta.json'))
            R = {x['u']: np.array(x['per_doc']) for f in glob.glob(f'{D}/{SUB}/*.jsonl') for x in map(json.loads, open(f))}
            if not R: ax.axis('off'); continue
            cost = np.array([mt['cost'] for mt in meta])
            for src, col, lab in (('gov', C_G, 'gov_report-calibrated search'), ('wt2', C_W, 'wikitext-calibrated search')):
                idx = [u for u, mt in enumerate(meta) if src in mt['src'] and u in R]
                c = cost[idx]; v = np.array([R[u].mean() for u in idx]); o = np.argsort(c)
                ax.scatter(c, v, s=9, color=col, alpha=0.45, linewidths=0, label=f'{lab}: front members ({len(idx)})')
                att = np.minimum.accumulate(v[o]); ax.plot(c[o], att, '-', color=col, lw=2, label=f'{lab}: best at <= cost')
            lo_c = max(min(cost[[u for u, mt in enumerate(meta) if s in mt['src'] and u in R]]) for s in ('gov', 'wt2'))
            hi_c = min(max(cost[[u for u, mt in enumerate(meta) if s in mt['src'] and u in R]]) for s in ('gov', 'wt2'))
            grid = np.linspace(lo_c, hi_c, 40)
            def curve(s):
                ids = [u for u, mt in enumerate(meta) if s in mt['src'] and u in R]
                return np.array([min([R[u].mean() for u in ids if cost[u] <= g + 1e-9] or [np.nan]) for g in grid])
            gap = 100 * np.nanmean(curve('wt2') / curve('gov') - 1)
            ax.set_yscale('log'); ax.grid(alpha=0.3, which='both'); ax.tick_params(labelsize=8)
            ax.set_title(f"{MODELS[m]['short']} {dict(attn='attention', mlp='MLP')[ax_n]}: wikitext {gap:+.1f}% vs gov", fontsize=9.5, color=INK_)
            ax.set_xlabel('weight bits (wbits, other group at 4 bits)', fontsize=8.5)
            if c_ == 0: ax.set_ylabel(f'smargin on {ylab}\n(mean over documents, lower = better)', fontsize=9)
    h_, l_ = axes[0, 0].get_legend_handles_labels(); fig.legend(h_, [x.split(': ')[0] + ': ' + x.split(': ')[1].split(' (')[0] for x in l_], fontsize=9.5, frameon=False, loc='upper center', bbox_to_anchor=(0.5, 0.97), ncol=4)
    fig.suptitle('Stage-1 calibration set: gov_report (8 x 8K) vs wikitext (4 x 2K), same search otherwise; both fronts re-measured on three unseen yardsticks '
                 '(rows): gov, wikitext, narrativeqa (neutral)', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(f'{FIG}/recent_60_gov_vs_wikitext.png', dpi=150); plt.close(fig)
    print('wrote recent_60_gov_vs_wikitext.png', flush=True)


if os.environ.get('VIZ_ONLY') == 's1cmp':
    _figs_s1cmp(); sys.exit(0)
def _figs_split():
    """Split section of the deck, one message per figure (2026-10-18; user: "I can't get the points from the figures"):
      recent_split_value.png  RULER points bought per 0.1 GiB on attention vs MLP weights, per model and length -- the overall
                              13-task RULER slope = the task-count-weighted mean of the per-kind OLS slopes (mech_tasks.json,
                              finding 221: retrieval 8, QA 2, aggregate 2, tracking 1 tasks); descriptive, every A100 RULER run
      recent_split_reach.png  mean attention vs MLP weight bits: every config the one-W-front search evaluated, the split-front
                              product, and the chosen configs of both pipelines at the 16K budgets (findings 187 / 212)"""
    MJ_ = '/home1/leesangjun/cpu_jobs/actquant_twin/mech_tasks.json'
    C_A, C_M, INK_, MUT_ = '#2a78d6', '#9a9890', '#222222', '#6b6a65'
    NK = {'retrieval': 8, 'QA': 2, 'aggregate': 2, 'tracking': 1}
    if os.path.exists(MJ_):
        MT = json.load(open(MJ_))
        fig, axes = plt.subplots(1, 2, figsize=(13.3, 5.2), sharey=True)
        for ax, m_ in zip(axes, MODELS):
            Ls = [L for L in ('16384', '65536', '131072') if L in MT.get(m_, {})]
            att = [sum(NK[k] * MT[m_][L][k]['pts_per_01gib'][0] for k in NK) / 13 for L in Ls]
            mlp = [sum(NK[k] * MT[m_][L][k]['pts_per_01gib'][1] for k in NK) / 13 for L in Ls]
            x = np.arange(len(Ls)); w = 0.36
            ax.bar(x - w / 2, att, w * 0.95, color=C_A, label='attention weights')
            ax.bar(x + w / 2, mlp, w * 0.95, color=C_M, label='MLP weights')
            for xi, a_, m2 in zip(x, att, mlp):
                ax.text(xi - w / 2, a_ + 0.25, f'{a_:.1f}', ha='center', va='bottom', fontsize=12, color=INK_)
                ax.text(xi + w / 2, m2 + 0.25, f'{m2:.1f}', ha='center', va='bottom', fontsize=12, color=INK_)
                ax.text(xi, max(a_, m2) + 1.3, f'{a_ / m2:.0f}x', ha='center', va='bottom', fontsize=14, color=C_A, weight='bold')
            ax.set_xticks(x); ax.set_xticklabels([f'RULER@{int(L) // 1024}K' for L in Ls], fontsize=12)
            ax.set_title(MODELS[m_]['short'], fontsize=13); ax.grid(alpha=0.3, axis='y'); ax.set_axisbelow(True)
            ax.tick_params(labelsize=11)
            for s_ in ('top', 'right'): ax.spines[s_].set_visible(False)
        axes[0].set_ylabel('RULER points gained per 0.1 GiB', fontsize=12); axes[0].set_ylim(0, 18)
        axes[0].legend(fontsize=12, frameon=False, loc='upper left')
        fig.tight_layout(); fig.savefig(f'{FIG}/recent_split_value.png', dpi=150); plt.close(fig)
    # reach: where each pipeline can put attention vs MLP bits
    SC_ = f'{AT}/stage2_candidates_m_rot_s1_a100_m_rot_a100.json'
    CF_ = {'Llama-3.1-8B-Instruct': 'config/llama.json', 'Qwen2.5-7B-Instruct': 'config/qwen2.json'}
    J = json.load(open(SC_)) if os.path.exists(SC_) else {}
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 6.4)); drew = False
    for ax, m_ in zip(axes, MODELS):
        cfg = json.load(open(CF_[m_]))[m_]; SH = cfg['linear_shape']; numel = {k: v[0] * v[1] for k, v in SH.items()}
        ATT = [k for k in SH if k.startswith('self_attn')]; MLP = [k for k in SH if k.startswith('mlp')]
        gb = lambda w, G: sum(numel[k] * b for k in G for b in w[k]) / (sum(numel[k] for k in G) * len(w[G[0]]))
        CW = sorted(glob.glob(f'save/search/think/2610080605_{m_}_wbits*_ct/iter_*.stats'), key=lambda f: int(f.rsplit('_', 1)[1].split('.')[0]))
        PR = glob.glob(f'{AT}/2610051830_{m_}_gf3/cand.stats')
        if not (CW and PR): ax.axis('off'); continue
        drew = True
        A = json.load(open(CW[-1]))['archive']; xa = np.array([(gb(e[0]['q']['w'], MLP), gb(e[0]['q']['w'], ATT)) for e in A])
        P = json.load(open(PR[0]))['archive']; xp = np.array([(gb(e[0]['q']['w'], MLP), gb(e[0]['q']['w'], ATT)) for e in P])
        ax.scatter(xp[:, 0], xp[:, 1], s=7, color='#a9c8ee', alpha=0.5, linewidths=0, zorder=1)
        ax.scatter(xa[:, 0], xa[:, 1], s=5, color='#8d8b85', alpha=0.35, linewidths=0, zorder=2)
        BA = J.get(m_, {}).get('_bud_arch', {})
        for k, mk, col in (('comb proxy|calib', 'o', '#222222'), ('gf3 proxy|calib design', 'o', C_A)):
            pts = np.array([(gb(json.loads(BA[b][k])['q']['w'], MLP), gb(json.loads(BA[b][k])['q']['w'], ATT)) for b in BA if BA[b].get(k)])
            if len(pts): ax.scatter(pts[:, 0], pts[:, 1], s=70, marker=mk, facecolors='white' if col == '#222222' else col,
                                    edgecolors=col, linewidths=1.8, zorder=4)
        lo_, hi_ = 1.9, 4.1
        ax.plot([lo_, hi_], [lo_, hi_], '-', color='#555555', lw=1.0, zorder=3)
        ax.text(3.55, 3.42, 'attention = MLP', fontsize=10.5, color='#555555', rotation=45, ha='center', va='center')
        ax.set_xlim(lo_, hi_); ax.set_ylim(lo_, hi_); ax.set_aspect('equal'); ax.grid(alpha=0.3)
        ax.set_xlabel('MLP weight bits (mean)', fontsize=12); ax.set_ylabel('attention weight bits (mean)', fontsize=12)
        ax.set_title(MODELS[m_]['short'], fontsize=13); ax.tick_params(labelsize=11)
    if drew:
        from matplotlib.lines import Line2D
        H = [Line2D([], [], ls='', marker='o', ms=6, color='#8d8b85'), Line2D([], [], ls='', marker='o', ms=6, color='#a9c8ee'),
             Line2D([], [], ls='', marker='o', ms=9, mfc='white', mec='#222222', mew=1.8), Line2D([], [], ls='', marker='o', ms=9, color=C_A)]
        fig.legend(H, ['one W search: all ~10k configs it tried', 'split fronts: configs they make available',
                       'chosen, one W search (16K budgets)', 'chosen, split (16K budgets)'], loc='lower center', ncol=2, fontsize=11.5, frameon=False)
        fig.tight_layout(rect=(0, 0.11, 1, 1)); fig.savefig(f'{FIG}/recent_split_reach.png', dpi=150)
    plt.close(fig)
    # benchmarks (2026-10-19; user: "the meaning of the value in slide 4 does not come", "add analysis over the attn / MLP bits and
    # benchmarks like RULER, LongBench"): a CONTROLLED same-memory move instead of a regression slope. At every budget where
    # stage 2 left the BO pick, its config differs from the pick only in the weight split (same KV, same weight memory):
    # attention +0.3..0.9 bit, MLP -0.05..0.2 bit. Both absolute scores per budget on four benchmarks; star / triangle =
    # paired 95% CI over the same examples above / below 0 (cpu_jobs/actquant_twin/split_exchange.py -> split_exchange.json).
    SXJ = '/home1/leesangjun/cpu_jobs/actquant_twin/split_exchange.json'
    if os.path.exists(SXJ):
        SX = json.load(open(SXJ)); BN = ['RULER@16K', 'RULER@32K', 'LongBench', 'HELMET@16K']
        mods = [m_ for m_ in MODELS if SX.get(m_)]
        fig, axes = plt.subplots(len(mods), len(BN), figsize=(13.3, 2.85 * len(mods) + 0.75), squeeze=False)
        for r_, m_ in enumerate(mods):
            rows_ = SX[m_]
            for c_, bn in enumerate(BN):
                ax = axes[r_, c_]; pts = [(r['budget'], r['bench'][bn]) for r in rows_ if bn in r['bench']]
                if not pts: ax.axis('off'); continue
                xs = [x for x, _ in pts]
                ax.plot(xs, [v['pick'] for _, v in pts], '-o', color='#8d8b85', mfc='white', mew=1.5, ms=5, lw=1.3)
                ax.plot(xs, [v['chosen'] for _, v in pts], '-o', color=C_A, ms=5, lw=1.6)
                nb = nw = 0
                for x_, v in pts:
                    if v['lo'] > 0: ax.plot(x_, v['chosen'], marker='*', ms=13, color=C_A, mec='white', zorder=4); nb += 1
                    elif v['hi'] < 0: ax.plot(x_, v['chosen'], marker='v', ms=10, color=C_A, mec='white', zorder=4); nw += 1
                ax.text(0.97, 0.05, f'better {nb}, worse {nw} of {len(pts)}', transform=ax.transAxes, ha='right', va='bottom', fontsize=9.5, color=INK_)
                if r_ == 0: ax.set_title(bn, fontsize=12)
                if r_ == len(mods) - 1: ax.set_xlabel('memory budget (GiB at 16K)', fontsize=9.5)
                ax.grid(alpha=0.3); ax.tick_params(labelsize=8.5)
                for s_ in ('top', 'right'): ax.spines[s_].set_visible(False)
            axes[r_, 0].set_ylabel(f"{MODELS[m_]['short']}\nscore", fontsize=11)
        ab = [r['attn_bits'][1] - r['attn_bits'][0] for m_ in mods for r in SX[m_]]; mb = [r['mlp_bits'][0] - r['mlp_bits'][1] for m_ in mods for r in SX[m_]]
        from matplotlib.lines import Line2D
        fig.legend([Line2D([], [], color='#8d8b85', marker='o', mfc='white', mew=1.5), Line2D([], [], color=C_A, marker='o'),
                    Line2D([], [], ls='', marker='*', ms=12, color=C_A)],
                   ['search pick', f'same memory, same KV: attention +{np.median(ab):.1f} bit, MLP -{np.median(mb):.1f} bit (median)',
                    'significantly better (paired 95%)'], loc='upper center', ncol=3, fontsize=10.5, frameon=False, bbox_to_anchor=(0.5, 1.0))
        fig.tight_layout(rect=(0, 0, 1, 1 - 0.5 / (2.85 * len(mods) + 0.75)), w_pad=0.8)
        fig.savefig(f'{FIG}/recent_split_benchmarks.png', dpi=150); plt.close(fig)
if os.environ.get('VIZ_ONLY') == 'split':
    _figs_split(); sys.exit(0)
def _figs_deck():
    """Deck-only summaries (2026-10-19; user: "suggest the frames and flow of the ppt newly, compactly, intuitively"):
      recent_deck_choice.png  final choice between the 3-D and 4-D stage-2 picks: RULER points lost vs the better of the two
                              (seed 0 = truth), per rule and model, over every budget where the picks differ (arms_diff.json
                              '_replay', finding 278) -- bars from zero, lower = better"""
    AJ_ = '/home1/leesangjun/cpu_jobs/actquant_twin/arms_diff.json'
    if not os.path.exists(AJ_): return
    J_ = json.load(open(AJ_)); RP = J_.get('_replay')
    if not RP: return
    RULES = [('3-D only', '3-D pick only'), ('4-D only', '4-D pick only'), ('seed 1', '1 RULER seed'), ('model (LOO)', 'model'),
             ('model + seed 1', 'model + 1 seed')]
    mods = [m_ for m_ in MODELS if m_ in J_]
    fig, ax = plt.subplots(figsize=(11.5, 4.8)); w = 0.38; cols = ['#2a78d6', '#7a7974']
    for j, m_ in enumerate(mods):
        rows_ = [(n, r) for n, r in enumerate(J_[m_]) if not r['same'] and not r.get('incomplete')]
        idx = [n for n, r in enumerate([(mm, r) for mm in J_ if not mm.startswith('_') for r in J_[mm] if not r['same'] and not r.get('incomplete')]) if r[0] == m_]
        allr = [(mm, r) for mm in J_ if not mm.startswith('_') for r in J_[mm] if not r['same'] and not r.get('incomplete')]
        reg = []
        for key_, _ in RULES:
            ch = RP[key_]; orc = RP['oracle']
            reg.append(np.mean([allr[i][1]['acc'][orc[i]] - allr[i][1]['acc'][ch[i]] for i in idx]))
        x = np.arange(len(RULES)) + (j - 0.5) * w
        ax.bar(x, reg, w * 0.94, color=cols[j], label=f"{MODELS[m_]['short']} ({len(idx)} budgets)")
        for x_, v in zip(x, reg): ax.text(x_, v + 0.01, f'{v:.2f}', ha='center', va='bottom', fontsize=11)
    ax.set_xticks(np.arange(len(RULES))); ax.set_xticklabels([nm for _, nm in RULES], fontsize=12)
    ax.set_ylabel('RULER points lost vs the better pick', fontsize=11.5); ax.grid(alpha=0.3, axis='y'); ax.set_axisbelow(True)
    for s_ in ('top', 'right'): ax.spines[s_].set_visible(False)
    ax.legend(fontsize=11.5, frameon=False); ax.tick_params(axis='y', labelsize=10.5)
    fig.tight_layout(); fig.savefig(f'{FIG}/recent_deck_choice.png', dpi=150); plt.close(fig)
def _figs_deck2():
    """Deck figures that replace text slides with data + examples (2026-10-19; user: "use examples or visualizations, not only
    texts", "why still can't you make the ppt informative?"):
      recent_deck_pipeline.png   the pipeline drawn with its own data (Llama): the three stage-1 sets, the stage-2 archive in
                                 the (weight bits, KV bits) plane, and one selected config bit by bit (128K, 5.52 GiB)
      recent_deck_why_attn.png   why attention bits: price of +1 bit per part; one same-memory example on four benchmarks;
                                 real RULER answers of the two configs (split_exchange.json + per-example generations)
      recent_deck_one_front.png  why one stage-2 search serves every length: a budget is a line in the (weight bits, KV bits)
                                 plane, its slope set by the context length; the best measured config under each line"""
    from tests.dbs_search import load as _load
    from utils.func import get_net_info
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle
    TW_ = '/home1/leesangjun/cpu_jobs/actquant_twin'; C_A, C_M, C_K, INK_, MUT_ = '#2a78d6', '#8d8b85', '#eb6834', '#222222', '#6b6a65'
    CF_ = {'Llama-3.1-8B-Instruct': 'config/llama.json', 'Qwen2.5-7B-Instruct': 'config/qwen2.json'}
    LIN_ = ['self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj', 'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj']
    key_ = lambda a: json.dumps(json.loads(a) if isinstance(a, str) else a, sort_keys=True)
    def bitsof(cfg):
        numel = {k: v[0] * v[1] for k, v in cfg['linear_shape'].items()}
        return lambda w, G: sum(numel[n] * b for n in G for b in w[n]) / sum(numel[n] * len(w[n]) for n in G)
    # ---------------- pipeline (Llama) ----------------
    m_ = 'Llama-3.1-8B-Instruct'; ST = f'{AT}/bo3/{m_}_eps_moo4_sm/iter_200.stats'   # current Llama arm (10-22)
    if os.path.exists(ST):
        A2 = json.load(open(ST)); ea = A2['elite_search']; cfg = json.load(open(CF_[m_]))[m_]; gb = bitsof(cfg)
        SA, SM, SK = (_load(f)[1] for f in (ea['attn_stats'], ea['mlp_stats'], ea['kv_stats']))
        fig = plt.figure(figsize=(13.3, 5.6)); gs = fig.add_gridspec(2, 5, height_ratios=[1, 1], width_ratios=[1, 1, 1, 1.25, 1.55], hspace=0.55, wspace=0.42)
        def front_(x, y):
            o = np.argsort(x); xs, ys, best = [], [], np.inf
            for i in o:
                if y[i] < best: best = y[i]; xs.append(x[i]); ys.append(y[i])
            return xs, ys
        for c_, (S_, nm, col, xl, xf) in enumerate(((SA, 'attention weights', C_A, 'mean attention bits', lambda e: gb(e[0]['q']['w'], LIN_[:4])),
                                                    (SM, 'MLP weights', '#4d4b46', 'mean MLP bits', lambda e: gb(e[0]['q']['w'], LIN_[4:])),
                                                    (SK, 'KV cache', C_K, 'effective KV bits', lambda e: e[2]))):
            ax = fig.add_subplot(gs[:, c_]) if False else fig.add_subplot(gs[0:2, c_])
            x = np.array([xf(e) for e in S_]); y = np.array([e[1] for e in S_])
            ax.scatter(x, y, s=3, color='#c9c7c0', linewidths=0)
            fx, fy = front_(x, y); ax.plot(fx, fy, '-', color=col, lw=2)
            ax.set_yscale('log'); ax.set_xlabel(xl, fontsize=9.5); ax.tick_params(labelsize=8)
            from matplotlib.ticker import FixedLocator, NullFormatter, FormatStrFormatter
            ax.yaxis.set_major_locator(FixedLocator([0.3, 0.5, 1.0, 2.0])); ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f')); ax.yaxis.set_minor_formatter(NullFormatter())
            ax.set_title(f'{nm}\n{len(S_):,} configs', fontsize=10.5)
            if c_ == 0: ax.set_ylabel('loss (search documents, log)', fontsize=9.5)
            ax.grid(alpha=0.3)
        ax = fig.add_subplot(gs[0:2, 3])
        R2 = np.array([(e[2], e[3], e[1]) for e in A2['archive'] if e[1] > 0])
        sc = ax.scatter(R2[:, 0], R2[:, 1], c=np.log(R2[:, 2]), s=3, cmap='viridis_r', linewidths=0)
        ax.set_xlabel('weight bits (wbits)', fontsize=9.5); ax.set_ylabel('effective KV bits', fontsize=9.5); ax.tick_params(labelsize=8)
        ax.set_title(f'combinations of the three sets\n{len(R2):,} measured (yellow = lower loss)', fontsize=10.5); ax.grid(alpha=0.3)
        # one selected config, bit by bit
        EJ = f'{TW_}/eval_t131072_bo3_moo4_sm_sgrid.json'
        if os.path.exists(EJ):
            Bd = json.load(open(EJ))[m_]['budgets']; b_ = min(Bd, key=lambda q: abs(float(q) - 5.52)); x_ = Bd[b_]
            a = json.loads(x_['one seed+grid arch']); w = a['q']['w']; nL = len(w[LIN_[0]])
            rows = [w[n] for n in LIN_] + [[k[0] for k in a['q']['k']], [v[0] for v in a['q']['v']]]
            lab = ['q', 'k', 'v', 'o', 'gate', 'up', 'down', 'K cache', 'V cache']
            ax = fig.add_subplot(gs[0:2, 4]); cmap = LinearSegmentedColormap.from_list('b', ['#dbe8f8', '#2a6fc4'])
            for r_, row in enumerate(rows):
                for l_, v in enumerate(row):
                    ax.add_patch(Rectangle((l_, r_ + (0.35 if r_ >= 7 else 0)), 0.92, 0.88, color=cmap((v - 2) / 2), lw=0))
            ax.set_xlim(-0.3, nL); ax.set_ylim(9.6, -0.2); ax.set_yticks(np.array([0, 1, 2, 3, 4, 5, 6, 7.35, 8.35]) + 0.44)
            ax.set_yticklabels(lab, fontsize=8.5); ax.set_xticks([0, 8, 16, 24, 31]); ax.set_xticklabels(['0', '8', '16', '24', '31'], fontsize=8)
            ax.set_xlabel('layer', fontsize=9.5); ax.tick_params(length=0)
            for s_ in ax.spines.values(): s_.set_visible(False)
            ax.set_title(f'selected for 128K, {float(b_):.2f} GiB\nRULER@128K {x_["one seed+grid"]:.1f}', fontsize=10.5)
            for i_, bb in enumerate((2, 3, 4)):
                ax.add_patch(Rectangle((2 + 7 * i_, 11.0), 1.6, 0.7, color=cmap((bb - 2) / 2), clip_on=False))
                ax.text(4.1 + 7 * i_, 11.35, f'{bb} bits', fontsize=8.5, va='center', clip_on=False)
        fig.subplots_adjust(left=0.05, right=0.99, top=0.80, bottom=0.14)
        axs_ = fig.axes
        for ax_i, t in ((0, '1  STAGE 1: three separate searches'), (3, '2  STAGE 2: one search'), (4, '3  SELECT')):
            fig.text(axs_[ax_i].get_position().x0 - (0.03 if ax_i == 0 else 0.0), 0.975, t, fontsize=12, color=INK_, weight='bold', va='top')
        fig.text(axs_[0].get_position().x0 - 0.03, 0.925, 'loss vs bits of each group; gray = near-optimal set kept for stage 2', fontsize=9.5, color=MUT_, va='top')
        fig.savefig(f'{FIG}/recent_deck_pipeline.png', dpi=150); plt.close(fig)
    # ---------------- why attention (Qwen 4.03 GiB example) ----------------
    SXJ = f'{TW_}/split_exchange.json'
    if os.path.exists(SXJ):
        SX = json.load(open(SXJ)); m_ = 'Qwen2.5-7B-Instruct'; r = SX[m_][0]
        fig = plt.figure(figsize=(13.3, 5.6)); gs = fig.add_gridspec(1, 3, width_ratios=[0.8, 1.35, 1.25], wspace=0.35)
        ax = fig.add_subplot(gs[0]); x = np.arange(2); w_ = 0.36
        for j, (mm, col) in enumerate((('Llama-3.1-8B-Instruct', '#9ec3ef'), ('Qwen2.5-7B-Instruct', C_A))):
            cfg = json.load(open(CF_[mm]))[mm]; numel = {k: v[0] * v[1] for k, v in cfg['linear_shape'].items()}; nL_ = cfg['n_block']
            g = [sum(numel[n] for n in G) * nL_ / 8 / 2 ** 30 for G in (LIN_[:4], LIN_[4:])]
            ax.bar(x + (j - 0.5) * w_, g, w_ * 0.95, color=col, label=MODELS[mm]['short'])
            for x_, v in zip(x + (j - 0.5) * w_, g): ax.text(x_, v + 0.01, f'{v:.2f}', ha='center', va='bottom', fontsize=10.5)
        ax.set_xticks(x); ax.set_xticklabels(['attention', 'MLP'], fontsize=11.5); ax.set_ylabel('GiB for +1 bit on every layer', fontsize=10.5)
        ax.legend(fontsize=9.5, frameon=False, loc='upper left'); ax.set_title('PRICE: an attention bit is\n4-7x cheaper than an MLP bit', fontsize=11.5, loc='left')
        for s_ in ('top', 'right'): ax.spines[s_].set_visible(False)
        ax = fig.add_subplot(gs[1]); BN = ['RULER@16K', 'RULER@32K', 'HELMET@16K', 'LongBench']; x = np.arange(len(BN))
        pv = [r['bench'][k]['pick'] for k in BN]; cv = [r['bench'][k]['chosen'] for k in BN]
        ax.bar(x - 0.19, pv, 0.36, color='#c9c7c0', label=f"attention {r['attn_bits'][0]:.1f} bits, MLP {r['mlp_bits'][0]:.2f} bits")
        ax.bar(x + 0.19, cv, 0.36, color=C_A, label=f"attention {r['attn_bits'][1]:.1f} bits, MLP {r['mlp_bits'][1]:.2f} bits")
        for x_, a_, b_, k in zip(x, pv, cv, BN):
            ax.text(x_ - 0.19, a_ + 0.8, f'{a_:.0f}', ha='center', fontsize=10.5); ax.text(x_ + 0.19, b_ + 0.8, f'{b_:.0f}', ha='center', fontsize=10.5, weight='bold')
        ax.set_xticks(x); ax.set_xticklabels([k.replace('@', '\n') for k in BN], fontsize=10.5); ax.set_ylabel('score', fontsize=10.5); ax.set_ylim(0, 95)
        ax.legend(fontsize=9.5, frameon=False, loc='upper right')
        ax.set_title(f"VALUE: same {r['budget']:.2f} GiB, same KV (Qwen2.5-7B)\nmove 0.08 MLP bit -> +0.46 attention bit", fontsize=11.5, loc='left')
        for s_ in ('top', 'right'): ax.spines[s_].set_visible(False)
        # real answers of the two configs on RULER multi-key retrieval
        ax = fig.add_subplot(gs[2]); ax.axis('off')
        S = glob.glob(f'{AT}/2610032300_{m_}_*_splitpilot')[0]; sr = list(csv.DictReader(open(f'{S}/archs.csv')))
        ch = json.load(open(f'{S}/split_choice.json'))['choice']; b_ = f"{r['budget']:.3f}"
        cr = next(x_ for x_ in sr if x_['budget'] == b_ and x_['level'] == ch[b_]['budget_level'])
        Pb = glob.glob(f'{AT}/2610012330_{m_}_*_picks_arms')[0]
        pick_i = {round(bb, 3): int(i) for i, u in json.load(open(f'{Pb}/picks_map.json')).items() for a_, bb, f in u}
        fc = glob.glob(f"{S}/m_rot_a100/ruler_{cr['idx']}_len16384_s50/**/per_example_s0.jsonl", recursive=True)
        fp = glob.glob(f"{Pb}/m_rot_a100/ruler_{pick_i[round(r['budget'], 3)]}_len16384_s50/**/per_example_s0.jsonl", recursive=True)
        ax.set_title('EXAMPLE: real RULER answers\n(find the number for a key in 16K tokens)', fontsize=11.5, loc='left')
        if fc and fp:
            C = {(x_['task'], x_['sample_index']): x_ for x_ in map(json.loads, open(fc[0]))}; P = {(x_['task'], x_['sample_index']): x_ for x_ in map(json.loads, open(fp[0]))}
            ex = []
            for k in sorted(C):
                if k in P and k[0].startswith('niah_multikey') and C[k]['score'] > P[k]['score']:
                    t = C[k]['references'][0]; pp = re.findall(r'\d{6,8}', P[k]['prediction']); cc = re.findall(r'\d{6,8}', C[k]['prediction'])
                    if pp and cc and cc[0] == t and len(pp[0]) == len(t) and sum(a_ != b2 for a_, b2 in zip(pp[0], t)) <= 2: ex.append((t, pp[0], cc[0]))
            ys = 0.80; ax.text(0.0, ys + 0.08, 'answer', fontsize=10.5, color=MUT_, transform=ax.transAxes)
            ax.text(0.34, ys + 0.08, 'fewer attn bits', fontsize=10.5, color=MUT_, transform=ax.transAxes)
            ax.text(0.72, ys + 0.08, 'more attn bits', fontsize=10.5, color=C_A, transform=ax.transAxes)
            for i_, (t, p_, c2) in enumerate(ex[:6]):
                y_ = ys - i_ * 0.12
                ax.text(0.0, y_, t, fontsize=13, family='monospace', color=INK_, transform=ax.transAxes)
                ax.text(0.34, y_, p_, fontsize=13, family='monospace', color='#c0392b', transform=ax.transAxes)
                ax.text(0.72, y_, c2, fontsize=13, family='monospace', color=C_A, transform=ax.transAxes)
            n_mk = sum(1 for k in C if k[0].startswith('niah_multikey') and k in P)
            acc = lambda D: 100 * np.mean([D[k]['score'] for k in D if k[0].startswith('niah_multikey') and k in P and k in C])
            ax.text(0.0, ys - 6 * 0.12 + 0.02, f'multi-key retrieval: {acc(P):.0f}% -> {acc(C):.0f}% ({n_mk} questions)\nwrong answers are near-copies: 1-2 digits off',
                    fontsize=10.5, color=INK_, transform=ax.transAxes, va='top')
        fig.subplots_adjust(left=0.06, right=0.99, top=0.83, bottom=0.1)
        fig.savefig(f'{FIG}/recent_deck_why_attn.png', dpi=150); plt.close(fig)
    # ---------------- one front for every length (Qwen) ----------------
    m_ = 'Qwen2.5-7B-Instruct'; ST = f'{AT}/bo3/{m_}_eps_moo4_reg/iter_200.stats'
    if os.path.exists(ST):
        A2 = json.load(open(ST)); cfg = json.load(open(CF_[m_]))[m_]
        R2 = [(e[0], e[1], e[2], e[3]) for e in A2['archive'] if e[1] > 0]; X = np.array([(w_, k_, y_) for _, y_, w_, k_ in R2])
        si = np.random.default_rng(0).choice(len(R2), 24, replace=False); coef = {}
        Xm = np.column_stack([np.ones(len(si)), [R2[i][2] for i in si], [R2[i][3] for i in si]])
        for L in (16384, 131072):
            Mm = np.array([get_net_info(R2[i][0], cfg, {'w': 128, 'k': 128, 'v': 128}, n_token=L, residual_length=128, attn_sink=8)['memory'] / 2 ** 30 for i in si])
            coef[L] = np.linalg.lstsq(Xm, Mm, rcond=None)[0]
        fig, axes = plt.subplots(1, 2, figsize=(13.3, 5.6), gridspec_kw=dict(width_ratios=[1.25, 1]))
        ax = axes[0]; ax.scatter(X[:, 0], X[:, 1], c=np.log(X[:, 2]), s=4, cmap='viridis_r', linewidths=0, alpha=0.8)
        wl = np.linspace(X[:, 0].min(), X[:, 0].max(), 50)
        for L, M, col in ((16384, 4.6, C_A), (131072, 6.2, C_K)):
            c0, c1, c2 = coef[L]; kv = (M - c0 - c1 * wl) / c2
            ok = (kv >= X[:, 1].min() - 0.1) & (kv <= X[:, 1].max() + 0.1); ax.plot(wl[ok], kv[ok], '-', color=col, lw=2.5)
            fe = c0 + c1 * X[:, 0] + c2 * X[:, 1] <= M; i = np.flatnonzero(fe)[np.argmin(X[fe, 2])]
            ax.plot(X[i, 0], X[i, 1], marker='*', ms=20, color=col, mec='white', mew=1.5, zorder=5)
            ax.text(X[i, 0] + 0.06, X[i, 1] + 0.12, f'{M} GiB at {L // 1024}K', color=col, fontsize=12, weight='bold',
                    bbox=dict(fc='white', ec='none', alpha=0.8, pad=1.5))
        ax.set_xlabel('weight bits', fontsize=11); ax.set_ylabel('effective KV bits', fontsize=11); ax.grid(alpha=0.3)
        ax.set_title(f'{MODELS[m_]["short"]}: every config stage 2 measured (yellow = lower loss)\nmemory budget = a line; longer context = flatter line; star = best under it', fontsize=11.5, loc='left')
        ax.set_ylim(X[:, 1].min() - 0.1, X[:, 1].max() + 0.1)
        ax = axes[1]; ax.axis('off')
        lines = [('Search once, without length or memory', INK_, 'bold'),
                 ('memory = fixed + a x weight bits + (length) x b x KV bits', MUT_, 'normal'), ('', INK_, 'normal'),
                 ('Candidates: every combination of the', INK_, 'normal'), ('   three stage-1 sets (1e10)', INK_, 'normal'),
                 ('Each round: a GP scores all candidates;', INK_, 'normal'), ('   measure 50 spread over the predicted front', INK_, 'normal'),
                 ('Then for any (length, memory): best', INK_, 'normal'), ('   measured config under that line (stars)', INK_, 'normal')]
        for i_, (t, col, wt) in enumerate(lines): ax.text(0.0, 0.95 - i_ * 0.1, t, fontsize=12.5, color=col, weight=wt, transform=ax.transAxes, va='top')
        fig.tight_layout(); fig.savefig(f'{FIG}/recent_deck_one_front.png', dpi=150); plt.close(fig)
def _figs_deck3():
    """Example-first deck figures (2026-10-19; user: "don't show just results, use visualizations or examples"). Every result
    slide gets a concrete pair of configs drawn bit by bit (rows = q k v o gate up down linears + K / V cache, columns =
    layers, darker = more bits) and their RULER per task, next to the summary:
      recent_deck_move.png            same memory, same KV: the search pick vs the attention-shifted config (Qwen 4.03 GiB)
      recent_deck_split_example.png   one W front vs split fronts at the same budget (Qwen 4.03 GiB, final picks)
      recent_deck_search_cover.png    where the 3-D and the 4-D search measure, in (MLP bits, attention bits) (Qwen)
      recent_deck_choice_example.png  a budget where the 3-D and 4-D picks differ (Qwen 128K 4.65 GiB) + the rules' summary
      recent_deck_result_example.png  the largest win over the grid (Llama 128K 5.52 GiB): grid pick vs stage-2 pick"""
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle
    sys.path.insert(0, '/home1/leesangjun/cpu_jobs/actquant_twin')
    from labset import ruler_per_ex                                      # noqa: E402
    os.chdir(REPO)
    TW_ = '/home1/leesangjun/cpu_jobs/actquant_twin'; C_A, INK_, MUT_ = '#2a78d6', '#222222', '#6b6a65'
    CF_ = {'Llama-3.1-8B-Instruct': 'config/llama.json', 'Qwen2.5-7B-Instruct': 'config/qwen2.json'}
    LIN_ = ['self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj', 'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj']
    TASKS = [('niah_single_1', 'single 1'), ('niah_single_2', 'single 2'), ('niah_single_3', 'single 3'), ('niah_multikey_1', 'multi-key 1'),
             ('niah_multikey_2', 'multi-key 2'), ('niah_multikey_3', 'multi-key 3'), ('niah_multivalue', 'multi-value'), ('niah_multiquery', 'multi-query'),
             ('ruler_vt', 'var. tracking'), ('ruler_cwe', 'common words'), ('ruler_fwe', 'freq. words'), ('ruler_qa_squad', 'QA squad'), ('ruler_qa_hotpot', 'QA hotpot')]
    key_ = lambda a: json.dumps(json.loads(a) if isinstance(a, str) else a, sort_keys=True)
    cmap = LinearSegmentedColormap.from_list('bits', ['#dbe8f8', '#2a6fc4'])
    TAG = 'awq_kivi_think_w234k234v234_g128r128_sk8'
    def gbits(m, a, G):
        cfg = json.load(open(CF_[m]))[m]; numel = {k: v[0] * v[1] for k, v in cfg['linear_shape'].items()}; w = a['q']['w']
        return sum(numel[n] * b for n in G for b in w[n]) / sum(numel[n] * len(w[n]) for n in G)
    def per_ex_(m, L, a, subs=('m_rot_a100', 'm_rot')):
        k = key_(a); best = None
        for D in glob.glob(f'{AT}/*_{m}_*_t{L}*'):
            if not os.path.exists(f'{D}/archs.csv'): continue
            for r in csv.DictReader(open(f'{D}/archs.csv')):
                if key_(r['arch_json']) == k:
                    for sb in subs:
                        v = ruler_per_ex(D, sb, r['idx'], L, 0)
                        if v and (best is None or len(v) > len(best)): best = v
                    if best and len(best) >= 13 * 50: return best
        return best
    def task_scores(R): return [100 * np.mean([v for (t, _), v in R.items() if t == tk]) if R else np.nan for tk, _ in TASKS]
    def bitmap(ax, m, a, label):
        w = a['q']['w']; nL = len(w[LIN_[0]]); rows = [w[n] for n in LIN_] + [[k[0] for k in a['q']['k']], [v[0] for v in a['q']['v']]]
        for r_, row in enumerate(rows):
            for l_, v in enumerate(row): ax.add_patch(Rectangle((l_, r_ + (0.4 if r_ >= 7 else 0)), 0.92, 0.88, color=cmap((v - 2) / 2), lw=0))
        ax.set_xlim(-0.3, nL); ax.set_ylim(9.5, -0.2)
        ax.set_yticks(np.array([0, 1, 2, 3, 4, 5, 6, 7.4, 8.4]) + 0.44); ax.set_yticklabels(['q', 'k', 'v', 'o', 'gate', 'up', 'down', 'K cache', 'V cache'], fontsize=8.5)
        ax.set_xticks([]); ax.tick_params(length=0)
        for s_ in ax.spines.values(): s_.set_visible(False)
        ax.set_title(label + f"\nattention {gbits(m, a, LIN_[:4]):.2f} bits, MLP {gbits(m, a, LIN_[4:]):.2f} bits", fontsize=10.5, loc='left')
    def bit_legend(fig, x, y):
        for i_, bb in enumerate((2, 3, 4)):
            fig.patches.append(Rectangle((x + i_ * 0.055, y), 0.014, 0.025, color=cmap((bb - 2) / 2), transform=fig.transFigure, figure=fig))
            fig.text(x + 0.017 + i_ * 0.055, y + 0.012, f'{bb} bits', fontsize=9, va='center')
    def task_panel(ax, sA, sB, labA, labB, colA='#b5b3ad', colB=C_A):
        y = np.arange(len(TASKS)); h = 0.38
        ax.barh(y - h / 2, sA, h * 0.95, color=colA, label=labA); ax.barh(y + h / 2, sB, h * 0.95, color=colB, label=labB)
        ax.set_yticks(y); ax.set_yticklabels([nm for _, nm in TASKS], fontsize=9); ax.invert_yaxis(); ax.set_xlim(0, 105)
        ax.set_xlabel('RULER task accuracy (%)', fontsize=9.5); ax.grid(alpha=0.3, axis='x'); ax.tick_params(axis='x', labelsize=8.5)
        for s_ in ('top', 'right'): ax.spines[s_].set_visible(False)
        ax.legend(fontsize=9, frameon=False, loc='lower right')
    def pair_fig(m, L, aA, aB, labA, labB, out, title_right, extra=None):
        RA, RB = per_ex_(m, L, aA), per_ex_(m, L, aB)
        sA, sB = task_scores(RA), task_scores(RB); tA = 100 * np.mean(list(RA.values())) if RA else np.nan; tB = 100 * np.mean(list(RB.values())) if RB else np.nan
        fig = plt.figure(figsize=(13.3, 5.6)); ncol = 3 if extra else 2
        gs = fig.add_gridspec(2, ncol, width_ratios=[1.35, 1.0] + ([0.95] if extra else []), hspace=0.5, wspace=0.35)
        bitmap(fig.add_subplot(gs[0, 0]), m, aA, f'{labA}: RULER {tA:.1f}'); bitmap(fig.add_subplot(gs[1, 0]), m, aB, f'{labB}: RULER {tB:.1f}')
        ax = fig.add_subplot(gs[:, 1]); task_panel(ax, sA, sB, f'{labA} ({tA:.1f})', f'{labB} ({tB:.1f})'); ax.set_title(title_right, fontsize=10.5, loc='left')
        if extra: extra(fig.add_subplot(gs[:, 2]))
        fig.subplots_adjust(left=0.06, right=0.985, top=0.86, bottom=0.12); bit_legend(fig, 0.07, 0.03)
        fig.text(0.07, 0.07, 'each row = one linear / cache, each column = one layer; darker = more bits', fontsize=9, color=MUT_)
        fig.savefig(f'{FIG}/{out}', dpi=150); plt.close(fig)
        return tA, tB
    # ---- slide: same memory, attention-shifted (Qwen 4.03 GiB) ----
    m = 'Qwen2.5-7B-Instruct'; S = glob.glob(f'{AT}/2610032300_{m}_*_splitpilot')[0]; sr = list(csv.DictReader(open(f'{S}/archs.csv')))
    ch = json.load(open(f'{S}/split_choice.json'))['choice']; b_ = '4.025'
    cr = next(x for x in sr if x['budget'] == b_ and x['level'] == ch[b_]['budget_level'])
    Pb = glob.glob(f'{AT}/2610012330_{m}_*_picks_arms')[0]; pbr = list(csv.DictReader(open(f'{Pb}/archs.csv')))
    pick_i = {round(bb, 3): int(i) for i, u in json.load(open(f'{Pb}/picks_map.json')).items() for a_, bb, f in u}
    aP, aC = json.loads(pbr[pick_i[4.025]]['arch_json']), json.loads(cr['arch_json'])
    pair_fig(m, 16384, aP, aC, 'search pick', 'attention-shifted', 'recent_deck_move.png',
             'Qwen2.5-7B, 4.03 GiB, same KV: RULER@16K per task\n(multi-key / multi-value / tracking gain most)')
    # ---- slide: one W front vs split fronts (Qwen 4.03 GiB final picks) ----
    SCJ = f'{AT}/stage2_candidates_m_rot_s1_a100_m_rot_a100.json'
    if os.path.exists(SCJ):
        BA = json.load(open(SCJ))[m]['_bud_arch']['4.025']
        pair_fig(m, 16384, json.loads(BA['comb proxy|calib']), json.loads(BA['gf3 proxy|calib design']), 'no split (stage 1 + 2)', 'split (stage 1 + 2)',
                 'recent_deck_split_example.png', 'Qwen2.5-7B, same 4.03 GiB, same selection rule\nRULER@16K per task')
    # ---- slide: where each search measures (Qwen) ----
    fig, axes = plt.subplots(1, 2, figsize=(13.3, 5.6), sharex=True, sharey=True)
    for ax, arm, nm, col in ((axes[0], 'cov3_reg', '3-D search (wbits, KV)', '#7a7974'), (axes[1], 'moo4_reg', '4-D search (attention, MLP, KV)', '#eb6834')):
        stf = f'{AT}/bo3/{m}_eps_{arm}/iter_200.stats'
        if not os.path.exists(stf): ax.axis('off'); continue
        A2 = json.load(open(stf))['archive']
        xy = np.array([(gbits(m, e[0], LIN_[4:]), gbits(m, e[0], LIN_[:4])) for e in A2[::2]])
        ax.scatter(xy[:, 0], xy[:, 1], s=4, color=col, alpha=0.35, linewidths=0)
        picks = []
        for L in (16384, 32768, 65536, 131072):
            for suf in ('', '_mid'):
                f = f'{TW_}/eval_t{L}{suf}_bo3_{arm}_sgrid.json'
                if os.path.exists(f):
                    for b, x in json.load(open(f)).get(m, {}).get('budgets', {}).items():
                        a = x.get('one seed+grid arch') or x.get('one seed arch')
                        if a: a = json.loads(a); picks.append((gbits(m, a, LIN_[4:]), gbits(m, a, LIN_[:4])))
        if picks: pk = np.array(picks); ax.scatter(pk[:, 0], pk[:, 1], s=60, color='white', edgecolors=INK_, linewidths=1.5, zorder=4, label='final picks (all lengths)')
        ax.plot([2, 4], [2, 4], '-', color='#555555', lw=1); ax.text(3.6, 3.48, 'attention = MLP', rotation=42, fontsize=10, color='#555555')
        ax.set_title(f'{nm}: {len(A2):,} configs measured', fontsize=12); ax.grid(alpha=0.3); ax.set_xlim(1.95, 4.05); ax.set_ylim(1.95, 4.05)
        ax.set_xlabel('MLP weight bits (mean)', fontsize=11); ax.set_aspect('equal')
        if picks: ax.legend(fontsize=10, frameon=False, loc='lower right')
    axes[0].set_ylabel('attention weight bits (mean)', fontsize=11)
    fig.suptitle('Qwen2.5-7B: the 3-D search measures one band of attention / MLP splits; the 4-D search spreads over all of them', fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(f'{FIG}/recent_deck_search_cover.png', dpi=150); plt.close(fig)
    # ---- slide: choosing between the two picks (Qwen 128K 4.65 GiB) ----
    E3, E4 = f'{TW_}/eval_t131072_bo3_cov3_reg_sgrid.json', f'{TW_}/eval_t131072_bo3_moo4_reg_sgrid.json'
    AJ_ = f'{TW_}/arms_diff.json'
    if all(os.path.exists(f) for f in (E3, E4, AJ_)):
        B3, B4 = json.load(open(E3))[m]['budgets'], json.load(open(E4))[m]['budgets']; b_ = min(B3, key=lambda q: abs(float(q) - 4.65))
        a3 = json.loads(B3[b_].get('one seed+grid arch') or B3[b_]['one seed arch']); a4 = json.loads(B4[b_].get('one seed+grid arch') or B4[b_]['one seed arch'])
        J_ = json.load(open(AJ_)); RP = J_['_replay']
        allr = [(mm, r) for mm in J_ if not mm.startswith('_') for r in J_[mm] if not r['same'] and not r.get('incomplete')]
        def rules_panel(ax):
            RULES = [('3-D only', '3-D pick only'), ('4-D only', '4-D pick only'), ('seed 1', '1 RULER seed'), ('model (LOO)', 'model'), ('model + seed 1', 'model + 1 seed')]
            reg = [np.mean([r['acc'][RP['oracle'][i]] - r['acc'][RP[k][i]] for i, (mm, r) in enumerate(allr)]) for k, _ in RULES]
            yb = np.arange(len(RULES)); ax.barh(yb, reg, 0.6, color=['#9a9890', '#9a9890', '#9a9890', '#9a9890', C_A])
            for y_, v in zip(yb, reg): ax.text(v + 0.01, y_, f'{v:.2f}', va='center', fontsize=10)
            ax.set_yticks(yb); ax.set_yticklabels([nm for _, nm in RULES], fontsize=10); ax.invert_yaxis()
            ax.set_xlabel('RULER points lost vs the better pick', fontsize=9.5); ax.set_xlim(0, max(reg) * 1.3)
            ax.set_title(f'all {len(allr)} budgets where the\npicks differ (both models)', fontsize=10.5, loc='left')
            for s_ in ('top', 'right'): ax.spines[s_].set_visible(False)
        pair_fig(m, 131072, a3, a4, '3-D search pick', '4-D search pick', 'recent_deck_choice_example.png',
                 f'Qwen2.5-7B, 128K, {float(b_):.2f} GiB: RULER per task\nmodel + 1 seed picks the 4-D config', extra=rules_panel)
    # ---- slide: the largest win over the grid (Llama 128K 5.52 GiB) ----
    m = 'Llama-3.1-8B-Instruct'; EJ = f'{TW_}/eval_t131072_bo3_moo4_s128_sgrid.json'
    G = glob.glob(f'{AT}/2610072200_{m}_{TAG}_t131072_sgridpicks_full')
    if os.path.exists(EJ) and G:
        Bd = json.load(open(EJ))[m]['budgets']; b_ = min(Bd, key=lambda q: abs(float(q) - 5.52))
        gk = {r['budget']: r['arch_json'] for r in csv.DictReader(open(f'{G[0]}/archs.csv'))}
        gb_ = min(gk, key=lambda q: abs(float(q) - float(b_)))
        pair_fig(m, 131072, json.loads(gk[gb_]), json.loads(Bd[b_].get('one seed+grid arch') or Bd[b_]['one seed arch']), 'split grid', 'stage 2',
                 'recent_deck_result_example.png', f'Llama-3.1-8B, 128K, same {float(b_):.2f} GiB: RULER per task')
    # ======== 2026-10-22 additions (user: "check recent progress and update and reorganize the ppt"; grid no longer a baseline)
    # ---- selection: the attention-share step, one example (Qwen 64K 4.53 GiB, finding 291) ----
    m = 'Qwen2.5-7B-Instruct'; EJ = f'{TW_}/eval_t65536_bo3_moo4_reg_sgrid.json'
    CH = glob.glob(f'{AT}/2610200000_{m}_{TAG}_t65536_attnshare_moo4_reg_chosen')
    if os.path.exists(EJ) and CH:
        Bd = json.load(open(EJ))[m]['budgets']; chr_ = {r['budget']: r for r in csv.DictReader(open(f'{CH[0]}/archs.csv'))}
        b_ = '4.529'
        if b_ in Bd and b_ in chr_:
            pair_fig(m, 65536, json.loads(Bd[b_].get('one seed+grid arch') or Bd[b_]['one seed arch']), json.loads(chr_[b_]['arch_json']),
                     'selected by search + 1 seed', f"attention-share step ({chr_[b_].get('level', '')})", 'recent_deck_attnshare_example.png',
                     f'Qwen2.5-7B, 64K, {float(b_):.2f} GiB, same KV: RULER@64K per task\nthe step tries attention +0.5 / +1 / all-4 bits\n(MLP pays); one RULER seed chooses')
    # ---- ours vs MCKP (FP16 reference), the case MCKP wins (Llama 128K 5.93 GiB, finding 290) ----
    m = 'Llama-3.1-8B-Instruct'; EJ = f'{TW_}/eval_t131072_bo3_moo4_sm_sgrid.json'
    MK = glob.glob(f'{AT}/2610150100_{m}_{TAG}_t131072_mckpfp16'); CH = glob.glob(f'{AT}/2610200000_{m}_{TAG}_t131072_attnshare_moo4_sm_chosen')
    if os.path.exists(EJ) and MK:
        Bd = json.load(open(EJ))[m]['budgets']; mk = {r['budget']: r for r in csv.DictReader(open(f'{MK[0]}/archs.csv'))}
        chr_ = {r['budget']: r for r in csv.DictReader(open(f'{CH[0]}/archs.csv'))} if CH else {}
        b_ = '5.929'
        if b_ in Bd and b_ in mk:
            fin = json.loads(Bd[b_].get('one seed+grid arch') or Bd[b_]['one seed arch'])
            ours = json.loads(chr_[b_]['arch_json']) if b_ in chr_ and per_ex_(m, 131072, json.loads(chr_[b_]['arch_json'])) else fin
            pair_fig(m, 131072, ours, json.loads(mk[b_]['arch_json']), 'previous final', 'MCKP (FP16 reference)',
                     'recent_deck_mckp_example.png', f'Llama-3.1-8B, 128K, same {float(b_):.2f} GiB: RULER@128K per task\nMCKP spends more on MLP, less on K')
    # ---- why MCKP wins at high budgets: a search miss (finding 290 diagnosis) -- example budgets: every config the 4-D search
    # measured in the budget box (+-0.5% memory) on the search objective vs our final and the MCKP pick (same documents)
    from tests.dbs_search import load as _load
    from utils.func import get_net_info
    EXM = [('Llama-3.1-8B-Instruct', 'moo4_sm', 65536, '', 7.25), ('Qwen2.5-7B-Instruct', 'moo4_reg', 16384, '', 5.30)]
    fig, axes = plt.subplots(1, 2, figsize=(13.3, 5.4)); drew = False
    for ax, (m, arm, L, suf, bt) in zip(axes, EXM):
        D_ = f'{AT}/2610200000_{m}_mckpdiag'; ST = f'{AT}/bo3/{m}_eps_{arm}/iter_200.stats'
        if not (glob.glob(f'{D_}/proxy_reg/*.jsonl') and os.path.exists(ST)): ax.axis('off'); continue
        cfg = json.load(open(CF_[m]))[m]; MAP = json.load(open(f'{D_}/map.json')); Rg = {x['u']: x['new'] for x in map(json.loads, open(glob.glob(f'{D_}/proxy_reg/*.jsonl')[0]))}
        cand = json.load(open(f'{D_}/cand.stats'))['archive']
        bb = min({x['budget'] for x in MAP if x['L'] == L and x['suf'] == suf}, key=lambda q: abs(float(q) - bt))
        use = {x['source']: x['u'] for x in MAP if x['L'] == L and x['suf'] == suf and x['budget'] == bb}
        A = [(e[0], e[1]) for e in json.load(open(ST))['archive'] if e[1] > 0]
        mem = np.array([get_net_info(a, cfg, {'w': 128, 'k': 128, 'v': 128}, n_token=L, residual_length=128, attn_sink=8)['memory'] / 2 ** 30 for a, _ in A])
        ib = np.flatnonzero(np.abs(mem - float(bb)) <= 0.005 * float(bb))
        if not len(ib): ax.axis('off'); continue
        drew = True
        xa = [gbits(m, A[i][0], LIN_[:4]) for i in ib]; ya = [A[i][1] for i in ib]
        ax.scatter(xa, ya, s=14, color='#b5b3ad', linewidths=0, label=f'all {len(ib)} configs the 4-D search measured here')
        for src, col, mk, lab in (('final', '#e8692e', 'o', 'ours (selected)'), ('mckp', '#1b8a5a', '*', 'MCKP (FP16 reference)')):
            u = use.get(src)
            if u is None or u not in Rg: continue
            ax.plot(gbits(m, cand[u][0], LIN_[:4]), Rg[u], marker=mk, ms=16 if mk == '*' else 10, color=col, mec='white', mew=1.2, ls='', label=lab, zorder=5)
        lows = ya + [Rg[u] for u in use.values() if u in Rg]
        ax.set_ylim(min(lows) * 0.93, max(np.quantile(ya, 0.6), min(lows) * 1.6))      # zoom on the best configs
        ax.set_xlabel('mean attention bits', fontsize=11); ax.set_ylabel('search objective (lower = better)', fontsize=11); ax.grid(alpha=0.3)
        ax.set_title(f"{MODELS[m]['short']}, {L // 1024}K, {float(bb):.2f} GiB (zoom on the best configs)", fontsize=12)
        ax.legend(fontsize=10, frameon=True, framealpha=0.9, loc='upper left')
    fig.suptitle('Search miss: at high budgets the MCKP config has a lower search objective than every config the 4-D search measured there\n'
                 '(its per-layer parts are not in the stage-1 sets the 4-D search combines)', fontsize=11.5)
    if drew:
        fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(f'{FIG}/recent_deck_search_miss.png', dpi=150)
    plt.close(fig)
    # ---- the fix being tested: the stage-1 KV loss sees KV bits only with FP16 weights around it (finding 299) ----
    KVD = {'Llama-3.1-8B-Instruct': ('2610190348_Llama-3.1-8B-Instruct_eff_kvbits*mgovs*_ct', '2610211810_Llama-3.1-8B-Instruct_eff_kvbits*_bg16'),
           'Qwen2.5-7B-Instruct': ('2610210933_Qwen2.5-7B-Instruct_eff_kvbits*mgovs*_ct', '2610211813_Qwen2.5-7B-Instruct_eff_kvbits*_bg16')}
    def newest(pat):
        g = glob.glob(f'save/search/think/{pat}')
        if not g: return None
        fs = sorted(glob.glob(g[0] + '/iter_*.stats'), key=lambda f: int(f.rsplit('_', 1)[1].split('.')[0]))
        return fs[-1] if fs else None
    fig, axes = plt.subplots(1, 2, figsize=(13.3, 5.4)); drew = False
    for ax, (m, (p4, p16)) in zip(axes, KVD.items()):
        for pat, col, lab in ((p4, '#9a9890', 'weights 4-bit (current stage 1)'), (p16, C_A, 'weights FP16 (being tested)')):
            f_ = newest(pat)
            if not f_: continue
            U = _load(f_)[1]; x = np.array([e[2] for e in U]); y = np.array([e[1] for e in U]); drew = True
            ax.scatter(x, y, s=4, color=col, alpha=0.35, linewidths=0)
            o = np.argsort(x); fx, fy, best = [], [], np.inf
            for i in o:
                if y[i] < best: best = y[i]; fx.append(x[i]); fy.append(y[i])
            ax.plot(fx, fy, '-', color=col, lw=2.2, label=lab)
        ax.set_yscale('log'); ax.set_xlabel('effective KV bits', fontsize=11); ax.grid(alpha=0.3); ax.set_title(MODELS[m]['short'], fontsize=12)
        ax.legend(fontsize=10.5, frameon=False); ax.tick_params(labelsize=9)
    axes[0].set_ylabel('stage-1 KV loss (log)', fontsize=11)
    fig.suptitle('KV stage-1 search: with 4-bit weights around it the loss barely changes above ~3 KV bits (it cannot price the KV split);\nwith FP16 weights the loss keeps falling and the front buys K before V -- the allocation MCKP wins with', fontsize=11.5)
    if drew:
        fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(f'{FIG}/recent_deck_kv_background.png', dpi=150)
    plt.close(fig)
def _figs_deck4():
    """2026-10-22 evening (user: "update and reorganize the ppt with recent progress"): the selection path after the
    attention-share step was withdrawn, and the K / V-part test, as example-first slides (absolute values only):
      recent_deck_refset.png    the 24 reference configs (pricing_match.py MODE=refset, measured once per length): RULER vs the
                                stage-2 loss, colour = attention bits, + what 1 GiB of each part buys at the same loss (logit fit)
      recent_deck_kvsplit.png   equal-memory K / V moves around the Llama 16K finals (kv_share_mk.py KVSPLIT=1): loss and RULER of
                                every move next to the final; grey band = the smallest gap one RULER seed detects (finding 303)"""
    from matplotlib.colors import Normalize
    sys.path.insert(0, '/home1/leesangjun/cpu_jobs/actquant_twin')
    from labset import ruler_per_ex                                      # noqa: E402
    os.chdir(REPO)
    from utils.func import get_net_info                                  # noqa: E402
    INK_, MUT_, C_A, C_W = '#222222', '#6b6a65', '#2a78d6', '#d0562c'
    CF_ = {'Llama-3.1-8B-Instruct': 'config/llama.json', 'Qwen2.5-7B-Instruct': 'config/qwen2.json'}
    key_ = lambda a: json.dumps(json.loads(a) if isinstance(a, str) else a, sort_keys=True)
    rb = np.random.default_rng(0)
    mdd = lambda d: 2.8 * np.std(d, ddof=1) / np.sqrt(len(d))           # 80% power, alpha 0.05, paired (finding 303)
    # ---- reference set: RULER vs loss, colour = attention bits; per-GiB value of each part at the same loss
    m = 'Llama-3.1-8B-Instruct'; cfg = json.load(open(CF_[m]))[m]; RS = {}
    for L in (16384, 32768):
        D = glob.glob(f'{AT}/2610220200_{m}_*_t{L}_refset')
        if not D: continue
        rows = list(csv.DictReader(open(f'{D[0]}/archs.csv'))); pts = []
        for r in rows:
            src = r['labelled'].split('#') if r['labelled'] else [D[0], r['idx']]
            v = ruler_per_ex(src[0], 'm_rot_a100', src[1], L, 0)
            if v: pts.append([float(r['loss']), float(r['attn']), float(r['mlp']), float(r['kv']), 100 * np.mean(list(v.values()))])
        if len(pts) >= 20: RS[L] = (np.array(pts), rows)
    nq = 0
    for D in glob.glob(f'{AT}/2610220200_Qwen2.5-7B-Instruct_*_t16384_refset'):
        for r in csv.DictReader(open(f'{D}/archs.csv')):
            src = r['labelled'].split('#') if r['labelled'] else [D, r['idx']]; nq += bool(ruler_per_ex(src[0], 'm_rot_a100', src[1], 16384, 0))
    if RS:
        def gib_per_bit(rows, L):                                         # as refset_eval.py: finite difference of the memory model
            kw = dict(n_token=L, residual_length=128, attn_sink=8); g_ = {'w': 128, 'k': 128, 'v': 128}
            mem = lambda a: get_net_info(a, cfg, g_, **kw)['memory'] / 2 ** 30
            a0 = json.loads(rows[0]['arch_json']); out = {}
            for part in ('attn', 'mlp'):
                a = json.loads(rows[0]['arch_json'])
                for x in a['q']['w']:
                    if ('self_attn' in x) == (part == 'attn'): a['q']['w'][x] = [v + 1 for v in a['q']['w'][x]]
                out[part] = mem(a) - mem(a0)
            a, a1 = json.loads(rows[0]['arch_json']), json.loads(rows[0]['arch_json'])
            for t in ('k', 'v'):
                a['p'][t] = [0] * len(a['p'][t]); a1['p'][t] = [0] * len(a1['p'][t]); a1['q'][t] = [[q[0] + 1] + list(q[1:]) for q in a1['q'][t]]
            out['kv'] = mem(a1) - mem(a); return out
        logit = lambda y: np.log(np.clip(y, 1, 99) / (100 - np.clip(y, 1, 99)))
        fig = plt.figure(figsize=(13.3, 5.5)); gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.95], wspace=0.32)
        norm = Normalize(1.4, 4.1); cm_ = plt.cm.Blues; PRICE = {}
        for j, L in enumerate(sorted(RS)):
            P, rows = RS[L]; ax = fig.add_subplot(gs[0, j]); z = logit(P[:, 4])
            X1 = np.column_stack([np.ones(len(z)), np.log(P[:, 0]), P[:, 1:4]]); b = np.linalg.lstsq(X1, z, rcond=None)[0]
            B = np.array([np.linalg.lstsq(X1[i], z[i], rcond=None)[0] for i in (rb.integers(len(z), size=len(z)) for _ in range(1000))])
            g = gib_per_bit(rows, L); PRICE[L] = {p_: (16 * b[2 + i] / g[p_], *np.percentile(16 * B[:, 2 + i] / g[p_], [2.5, 97.5])) for i, p_ in enumerate(('attn', 'mlp', 'kv'))}
            c0 = np.linalg.lstsq(X1[:, :2], z, rcond=None)[0]; xx = np.exp(np.linspace(np.log(P[:, 0].min()) - 0.05, np.log(P[:, 0].max()) + 0.05, 100))
            ax.plot(xx, 100 / (1 + np.exp(-(c0[0] + c0[1] * np.log(xx)))), '--', color='#9a9890', lw=1.5, label='loss alone (fit)')
            sc = ax.scatter(P[:, 0], P[:, 4], c=P[:, 1], cmap=cm_, norm=norm, s=62, edgecolors='#333333', linewidths=0.6, zorder=3, label='reference config')
            # the example: the pair with the largest attention difference at (nearly) the same loss
            best = None
            for i in range(len(P)):
                for k in range(i + 1, len(P)):
                    if abs(np.log(P[i, 0] / P[k, 0])) < 0.05 and (best is None or abs(P[i, 1] - P[k, 1]) > abs(P[best[0], 1] - P[best[1], 1])): best = (i, k)
            if best:
                hi_, lo_ = sorted(best, key=lambda i: -P[i, 1])
                ax.plot(P[[hi_, lo_], 0], P[[hi_, lo_], 4], 'o', ms=15, mfc='none', mec=C_W, mew=1.8, zorder=4)
                ax.annotate(f'same loss {P[hi_, 0]:.2f}:\nattention {P[hi_, 1]:.1f} bits -> {P[hi_, 4]:.1f}\nattention {P[lo_, 1]:.1f} bits -> {P[lo_, 4]:.1f}',
                            (P[lo_, 0], P[lo_, 4]), xytext=(0.05, 0.07), textcoords='axes fraction', fontsize=9.5, color=INK_,
                            arrowprops=dict(arrowstyle='->', color=C_W, lw=1.0))
            ax.set_xscale('log'); tk = [t for t in (0.3, 0.4, 0.6, 1.0, 1.5) if P[:, 0].min() * 0.9 <= t <= P[:, 0].max() * 1.1]
            ax.set_xticks(tk); ax.set_xticklabels([f'{t:g}' for t in tk]); ax.xaxis.set_minor_formatter(plt.NullFormatter())
            ax.set_xlabel('stage-2 loss (log, lower = better)', fontsize=10); ax.grid(alpha=0.3); ax.tick_params(labelsize=8.5)
            ax.set_title(f'RULER@{L // 1024}K, {len(P)} reference configs', fontsize=11); ax.legend(fontsize=9, frameon=False, loc='upper right')
            if j == 0: ax.set_ylabel('RULER (seed 0)', fontsize=10)
        cax = fig.add_axes([0.05, 0.045, 0.25, 0.022]); cb = fig.colorbar(sc, cax=cax, orientation='horizontal'); cb.ax.tick_params(labelsize=8)
        cb.set_label('colour = attention W bits', fontsize=9.5); cb.ax.xaxis.set_label_position('top')
        ax = fig.add_subplot(gs[0, 2]); NM = (('attn', 'attention W'), ('mlp', 'MLP W'), ('kv', 'KV cache')); h = 0.36
        for j, (L, col) in enumerate(zip(sorted(PRICE), ('#2a6fc4', '#9cc0ee'))):
            for i, (p_, nm_) in enumerate(NM):
                v, lo, hi = PRICE[L][p_]; y_ = i + (j - 0.5) * h
                ax.barh(y_, v, h * 0.92, color=col, label=f'{L // 1024}K' if i == 0 else None)
                ax.plot([lo, hi], [y_, y_], '-', color=INK_, lw=1.1); ax.text(max(hi, 0) + 2, y_, f'{v:+.0f}' if round(v) else '0', va='center', fontsize=9, color=INK_)
        ax.axvline(0, color=MUT_, lw=0.8); ax.set_yticks(range(len(NM))); ax.set_yticklabels([n for _, n in NM], fontsize=10); ax.invert_yaxis()
        ax.set_xlabel('RULER points per GiB at the same loss\n(near RULER 80; bar = fit, line = 95% CI)', fontsize=9.5); ax.grid(alpha=0.3, axis='x'); ax.tick_params(axis='x', labelsize=8.5)
        ax.set_title('what 1 GiB buys beyond the loss', fontsize=11); ax.legend(fontsize=9, frameon=False, loc='lower right')
        for s_ in ('top', 'right'): ax.spines[s_].set_visible(False)
        fig.suptitle('Llama-3.1-8B: 24 reference configs, chosen once (spread over loss and attention / MLP / KV bits), RULER measured once per length\n'
                     f'at the same loss more attention bits score higher; selection prices the parts with this fit  (Qwen: {nq}/24 measured at 16K)', fontsize=11)
        fig.subplots_adjust(left=0.05, right=0.985, top=0.84, bottom=0.2); fig.savefig(f'{FIG}/recent_deck_refset.png', dpi=150); plt.close(fig)
    # ---- K / V parts: equal-memory moves around the Llama 16K finals
    L = 16384; G = f'{AT}/2610220100_{m}_kvsplit_loss'; Ds = glob.glob(f'{AT}/2610220100_{m}_*_t{L}_kvsplit')
    if Ds and os.path.exists(f'{G}/map.json'):
        order = list(dict.fromkeys(x['key'] for x in json.load(open(f'{G}/map.json'))))
        yv = {r['u']: r['new'] for f in glob.glob(f'{G}/proxy_reg/*.jsonl') for r in map(json.loads, open(f))}; loss = {k: yv.get(u) for u, k in enumerate(order)}
        rows = list(csv.DictReader(open(f'{Ds[0]}/archs.csv')))
        NAME = {'v->k': 'V bits -> K bits', 'k->v': 'K bits -> V bits', 'vdim->kdim': 'V ch. -> K ch.', 'kdim->vdim': 'K ch. -> V ch.',
                'kbits->kdim': 'K bits -> K ch.', 'kdim->kbits': 'K ch. -> K bits', 'vbits->vdim': 'V bits -> V ch.', 'vdim->vbits': 'V ch. -> V bits'}
        def base_ruler(k):
            for Dd in glob.glob(f'{AT}/*_{m}_*_t{L}*'):
                if not os.path.exists(f'{Dd}/archs.csv') or Dd.endswith(('_kvsplit', '_refw', '_refnum')) or f'_t{L}_mid' in Dd: continue
                for r in csv.DictReader(open(f'{Dd}/archs.csv')):
                    if key_(r['arch_json']) == k:
                        v = ruler_per_ex(Dd, 'm_rot_a100', r['idx'], L, 0)
                        if v: return v
        PAN = []
        for bud in sorted({r['budget'] for r in rows}, key=float):
            base = [r for r in rows if r['budget'] == bud and r['move'] == 'base'][0]; bR = base_ruler(key_(base['arch_json']))
            if not bR: continue
            mv = []
            for r in rows:
                if r['budget'] != bud or r['move'] == 'base': continue
                v = ruler_per_ex(Ds[0], 'm_rot_a100', r['idx'], L, 0); lv = loss.get(key_(r['arch_json']))
                if not v or lv is None: continue
                ks = sorted(set(v) & set(bR)); d = 100 * np.array([v[k] - bR[k] for k in ks], float)
                mv.append((r['move'], lv, 100 * np.mean(list(v.values())), d.mean(), mdd(d)))
            if len(mv) >= 4: PAN.append((float(bud), loss[key_(base['arch_json'])], 100 * np.mean(list(bR.values())), mv))
        if PAN:
            fig, axes = plt.subplots(1, len(PAN), figsize=(13.3, 5.0), squeeze=False); axes = axes[0]; cnt = [0, 0, 0]
            for ax, (bud, l0, r0, mv) in zip(axes, PAN):
                ax.axvline(l0, color=MUT_, ls=':', lw=0.9); ax.axhline(r0, color=MUT_, ls=':', lw=0.9)
                for nm_, lv, rv, d, md in mv:
                    c_ = C_W if d < -md else (C_A if d > md else '#9a9890'); cnt[0 if d < -md else (2 if d > md else 1)] += 1
                    ax.plot([lv, lv], [rv - md, rv + md], '-', color=c_, lw=1.4, alpha=0.7, zorder=2)
                    ax.plot(lv, rv, 'o', ms=8, color=c_, mec='white', zorder=3)
                    if c_ != '#9a9890': ax.annotate(NAME[nm_], (lv, rv), xytext=(5, -3), textcoords='offset points', fontsize=8.5, color=INK_)
                ax.plot(l0, r0, '*', ms=17, color=INK_, mec='white', zorder=4)
                ax.annotate('final', (l0, r0), xytext=(-8, 7), textcoords='offset points', fontsize=9.5, ha='right', color=INK_)
                ax.text(0.03, 0.97, 'better on both:\nupper left (empty)', transform=ax.transAxes, fontsize=8.5, color=MUT_, va='top')
                ax.set_title(f'{bud:.2f} GiB (final RULER {r0:.1f})', fontsize=10.5); ax.grid(alpha=0.3); ax.tick_params(labelsize=8.5)
                ax.set_xlabel('stage-2 loss', fontsize=10); ax.margins(x=0.25, y=0.35)
            axes[0].set_ylabel('RULER@16K (seed 0)', fontsize=10)
            from matplotlib.lines import Line2D
            hd = [Line2D([], [], ls='', marker='*', ms=14, color=INK_), Line2D([], [], ls='', marker='o', ms=8, color=C_W),
                  Line2D([], [], ls='', marker='o', ms=8, color='#9a9890'), Line2D([], [], ls='', marker='o', ms=8, color=C_A), Line2D([], [], color='#9a9890', lw=1.4)]
            fig.legend(hd, ['current final', f'move: worse beyond the gap ({cnt[0]})', f'move: within the gap ({cnt[1]})', f'move: better beyond the gap ({cnt[2]})',
                            'bar: +- the gap one RULER seed detects'], fontsize=9.5, frameon=False, loc='upper center', ncol=5, bbox_to_anchor=(0.5, 0.915))
            n_ = sum(len(p[3]) for p in PAN); nup = sum(lv > l0 for _, l0, _, mv in PAN for _, lv, *_ in mv)
            fig.suptitle('Llama-3.1-8B, 16K: move bits or kept channels (ch.) between K and V at the SAME memory, starting from each final\n'
                         f'{nup} of {n_} moves raise the loss; on RULER {cnt[0]} are worse, {cnt[1]} inside the gap, {cnt[2]} better'
                         + (' -> the finals are already balanced in K / V' if cnt[2] == 0 else ''), fontsize=11)
            fig.subplots_adjust(left=0.055, right=0.99, top=0.81, bottom=0.11, wspace=0.3); fig.savefig(f'{FIG}/recent_deck_kvsplit.png', dpi=150); plt.close(fig)
def _figs_mckp():
    """2026-10-22 night (user: "visualize the recent overall results with mckp"): where we stand against MCKP (FP16
    reference), every model x length x budget, RULER@L seed 0, previous final (the measured adopted final: the attention-share
    pick where it was adopted, Qwen) vs MCKP; absolute values, paired 95% bootstrap over the RULER examples:
      recent_deck_mckp_board.png     scoreboard: one cell per budget with both scores in it, colour = paired outcome
      recent_deck_mckp_failures.png  the budgets with a significant winner: how each side's failed examples fail (generated
                                     tokens, tests/ruler_failure_analysis.classify) -- not just the mean
      recent_deck_mckp_alloc.png     how each side spends the same memory, part by part, at every budget
      recent_deck_mckp4_board.png / _mckp4_alloc.png / _mckp_lines.png   the same against the earlier MCKP (4-bit reference,
                                     2610150100_*_mckppicks; user 2026-10-23 "also add 4bit mckp"), and both MCKPs as lines
      recent_deck_mckp3_example.png  one budget, three allocations (4-bit MCKP / FP16 MCKP / previous final) + RULER per task
      recent_deck_mckp_why.png       why the FP16 reference improves MCKP: the knapsack's single-module marginals per reference
      recent_deck_arm_wt2.png        the newest stage-1 arm (wikitext calibration, FP16 weights around; finding 304): its
                                     objective-only picks vs the current arm's, the previous final and MCKP at 16K"""
    from collections import Counter
    from matplotlib.patches import Rectangle, Patch
    from matplotlib.lines import Line2D
    sys.argv = ['x']; sys.path.insert(0, '/home1/leesangjun/cpu_jobs/actquant_twin'); sys.path.insert(0, os.path.join(REPO, 'tests'))
    from labset import ruler_per_ex                                      # noqa: E402
    from ruler_failure_analysis import classify, mean_margin             # noqa: E402
    os.chdir(REPO)
    TW_ = '/home1/leesangjun/cpu_jobs/actquant_twin'; TAG = 'awq_kivi_think_w234k234v234_g128r128_sk8'
    INK_, MUT_, C_A, C_W, C_M = '#222222', '#6b6a65', '#2a78d6', '#d0562c', '#1b8a5a'
    CUR = {'Llama-3.1-8B-Instruct': 'moo4_sm', 'Qwen2.5-7B-Instruct': 'moo4_reg'}
    LENS = [(16384, '', '16K'), (16384, '_mid', '16K mid'), (32768, '', '32K'), (65536, '', '64K'), (131072, '', '128K')]
    key_ = lambda a: json.dumps(json.loads(a) if isinstance(a, str) else a, sort_keys=True)
    IDX = {}
    def locate(m, L, a):                                                  # the most complete seed-0 run of this config at L
        if (m, L) not in IDX:
            IDX[(m, L)] = {}
            for D in glob.glob(f'{AT}/*_{m}_*_t{L}*'):
                if os.path.exists(f'{D}/archs.csv'):
                    for r in csv.DictReader(open(f'{D}/archs.csv')): IDX[(m, L)].setdefault(key_(r['arch_json']), []).append((D, r['idx']))
        best = None
        for D, i in IDX[(m, L)].get(key_(a), []):
            v = ruler_per_ex(D, 'm_rot_a100', i, L, 0)
            if v and (best is None or len(v) > len(best[0])): best = (v, D, i)
        return best
    def rows_of(D, i, L):                                                 # generations, merged over the task shards
        R = [json.loads(x) for d in [f'{D}/m_rot_a100'] + sorted(glob.glob(f'{D}/m_rot_a100_tk*'))
             for f in [f'{d}/ruler_{i}_len{L}_s50/per_example_s0.jsonl'] if os.path.exists(f) for x in open(f)]
        return R or None
    def parts(a):
        a = json.loads(a) if isinstance(a, str) else a; w = a['q']['w']
        return dict(attn=np.mean([np.mean(w[k]) for k in w if 'self_attn' in k]), mlp=np.mean([np.mean(w[k]) for k in w if 'mlp' in k]),
                    kb=np.mean([x[0] for x in a['q']['k']]), vb=np.mean([x[0] for x in a['q']['v']]),
                    kk=100 - 100 * np.mean(a['p']['k']) / 128, vk=100 - 100 * np.mean(a['p']['v']) / 128)
    rb = np.random.default_rng(0); P = []
    def paired(po, pq):
        ks = sorted(set(po) & set(pq)); d = 100 * np.array([po[k] - pq[k] for k in ks], float)
        rr = np.random.default_rng(0)                                      # own stream per pair: verdicts do not depend on call order
        lo, hi = np.percentile(d[rr.integers(len(d), size=(2000, len(d)))].mean(1), [2.5, 97.5])
        return d.mean(), (1 if lo > 0 else -1 if hi < 0 else 0)
    for m, arm in CUR.items():
        for L, suf, nm in LENS:
            ef = f'{TW_}/eval_t{L}{suf}_bo3_{arm}_sgrid.json'; MK = glob.glob(f'{AT}/2610150100_{m}_{TAG}_t{L}{suf}_mckpfp16')
            if not (os.path.exists(ef) and MK) or m not in json.load(open(ef)): continue
            E = json.load(open(ef))[m]['budgets']; mk = {r['budget']: r['arch_json'] for r in csv.DictReader(open(f'{MK[0]}/archs.csv'))}
            M4 = glob.glob(f'{AT}/2610150100_{m}_{TAG}_t{L}{suf}_mckppicks')        # 2026-10-23 (user: "also add 4bit mckp")
            mk4 = {r['budget']: r['arch_json'] for r in csv.DictReader(open(f'{M4[0]}/archs.csv'))} if M4 else {}
            CH = glob.glob(f'{AT}/2610200000_{m}_{TAG}_t{L}{suf}_attnshare_{arm}_chosen')
            ch = {r['budget']: r['arch_json'] for r in csv.DictReader(open(f'{CH[0]}/archs.csv'))} if CH else {}
            for b in sorted(E, key=float):
                fa = E[b].get('one seed+grid arch'); o = locate(m, L, ch[b]) if b in ch else None; oa = ch[b] if o else fa
                o = o or (locate(m, L, fa) if fa else None); q = locate(m, L, mk[b]) if b in mk else None
                if not (o and q): continue
                d, s = paired(o[0], q[0]); ro, rq = rows_of(o[1], o[2], L), rows_of(q[1], q[2], L)
                fail = lambda R: Counter(classify(x) for x in R if x['score'] < 1) if R else None
                q4 = locate(m, L, mk4[b]) if b in mk4 else None; d4, s4 = paired(o[0], q4[0]) if q4 else (np.nan, 0)
                P.append(dict(m=m, L=L, suf=suf, nm=nm, b=float(b), ours=100 * np.mean(list(o[0].values())), mckp=100 * np.mean(list(q[0].values())),
                              mckp4=100 * np.mean(list(q4[0].values())) if q4 else None, s4=s4, pm4=parts(mk4[b]) if q4 else None,
                              ao=oa, a16=mk[b], a4=mk4[b] if q4 else None, ro=o[0], r16=q[0], r4=q4[0] if q4 else None,
                              d=d, s=s, po=parts(oa), pm=parts(mk[b]), fo=fail(ro), fq=fail(rq),
                              mo=np.nanmean([mean_margin(x) for x in ro]) if ro else np.nan, mq=np.nanmean([mean_margin(x) for x in rq]) if rq else np.nan))
    if not P: return
    short = lambda m: MODELS[m]['short']
    # ---- 1. scoreboard, against each MCKP (FP16 reference = the baseline; 4-bit reference = the earlier MCKP, user 2026-10-23)
    def board(VK, SK, NMK, OUT):
        rows_ = [(m, nm) for m in CUR for _, _, nm in LENS if any(p['m'] == m and p['nm'] == nm and p[VK] is not None for p in P)]
        ncol = max(sum(p['m'] == m and p['nm'] == nm and p[VK] is not None for p in P) for m, nm in rows_)
        FILL = {1: '#bcd5f3', -1: '#f5c6b0', 0: '#efeeea'}
        fig, ax = plt.subplots(figsize=(13.3, 6.9)); y = 0; tot = {}
        for i, (m, nm) in enumerate(rows_):
            if i and rows_[i - 1][0] != m: y += 0.45
            cells = sorted((p for p in P if p['m'] == m and p['nm'] == nm and p[VK] is not None), key=lambda p: p['b'])
            for j, p in enumerate(cells):
                ax.add_patch(Rectangle((j + 0.04, y + 0.05), 0.92, 0.9, color=FILL[p[SK]], lw=0))
                ax.text(j + 0.5, y + 0.3, f"{p['b']:.2f} GiB", ha='center', va='center', fontsize=7.5, color=MUT_)
                ax.text(j + 0.5, y + 0.67, f"{p['ours']:.1f} | {p[VK]:.1f}", ha='center', va='center', fontsize=9.5, color=INK_,
                        fontweight='bold' if p[SK] else 'normal')
            c3 = [sum(p[SK] == s_ for p in cells) for s_ in (1, 0, -1)]; t_ = tot.setdefault(m, [0, 0, 0])
            for k in range(3): t_[k] += c3[k]
            ax.text(ncol + 0.15, y + 0.5, f'{c3[0]} / {c3[1]} / {c3[2]}', va='center', fontsize=10, color=INK_)
            ax.text(-0.12, y + 0.5, f'{short(m)}, {nm}', ha='right', va='center', fontsize=10, color=INK_)
            y += 1
        ax.text(ncol + 0.15, -0.25, 'better / tie / worse', fontsize=9, color=MUT_, va='center')
        ax.text(0.04, -0.25, 'budgets, low -> high memory  (cell: previous final | ' + NMK + ', RULER seed 0)', fontsize=9, color=MUT_, va='center')
        ax.set_xlim(-0.05, ncol + 1.45); ax.set_ylim(y + 0.05, -0.5); ax.axis('off')
        fig.legend([Patch(color=FILL[1]), Patch(color=FILL[0]), Patch(color=FILL[-1])],
                   ['previous final better (paired 95%)', 'no significant difference', f'{NMK} better (paired 95%)'],
                   fontsize=10, frameon=False, loc='upper center', ncol=3, bbox_to_anchor=(0.56, 0.955))
        fig.suptitle(f'Previous final vs {NMK} at every budget: '
                     + ';  '.join(f'{short(m)} better {t[0]}, tie {t[1]}, worse {t[2]}' for m, t in tot.items()), fontsize=11.5)
        fig.subplots_adjust(left=0.15, right=0.99, top=0.88, bottom=0.01); fig.savefig(f'{FIG}/{OUT}', dpi=150); plt.close(fig)
    board('mckp', 's', 'MCKP (FP16 reference)', 'recent_deck_mckp_board.png')
    board('mckp4', 's4', 'MCKP (4-bit reference)', 'recent_deck_mckp4_board.png')
    # ---- 1b. both MCKPs and the previous final as lines (absolute), every model x length; counts = paired 95% vs each MCKP
    fig, axes = plt.subplots(2, len(LENS), figsize=(13.3, 6.4), squeeze=False)
    for r_, m in enumerate(CUR):
        for c_, (L, suf, nm) in enumerate(LENS):
            ax = axes[r_, c_]; Q = sorted((p for p in P if p['m'] == m and p['nm'] == nm), key=lambda p: p['b'])
            if not Q: ax.axis('off'); continue
            xs = [p['b'] for p in Q]
            ax.plot(xs, [np.nan if p['mckp4'] is None else p['mckp4'] for p in Q], ':', marker='o', ms=3.2, color='#8cc7a8', lw=1.6, label='MCKP (4-bit reference)')
            ax.plot(xs, [p['mckp'] for p in Q], '-.', marker='o', ms=3.2, color=C_M, lw=1.5, label='MCKP (FP16 reference)')
            ax.plot(xs, [p['ours'] for p in Q], '-', marker='o', ms=3.5, color=C_A, lw=1.8, label='previous final')
            c16 = [sum(p['s'] == v for p in Q) for v in (1, -1)]; Q4 = [p for p in Q if p['mckp4'] is not None]; c4 = [sum(p['s4'] == v for p in Q4) for v in (1, -1)]
            ax.text(0.97, 0.04, f'vs FP16 ref: {c16[0]} better, {c16[1]} worse\n' + (f'vs 4-bit ref: {c4[0]} better, {c4[1]} worse' if Q4 else '4-bit ref: not run'), transform=ax.transAxes,
                    ha='right', va='bottom', fontsize=7.8, color=INK_)
            ax.set_title(f'RULER@{nm}', fontsize=10.5); ax.grid(alpha=0.3); ax.tick_params(labelsize=8); ax.set_xlabel(f'GiB at {L // 1024}K', fontsize=9)
        axes[r_, 0].set_ylabel(f'{short(m)}\nRULER (seed 0)', fontsize=10)
    hl = {}
    for ax_ in axes.ravel():
        for h_, l_ in zip(*ax_.get_legend_handles_labels()): hl.setdefault(l_, h_)
    fig.legend(list(hl.values()), list(hl.keys()), fontsize=10, frameon=False, loc='upper center', ncol=3, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=0.6); fig.savefig(f'{FIG}/recent_deck_mckp_lines.png', dpi=150); plt.close(fig)
    # ---- 2. failure types where one side wins (per budget, counts of failed examples)
    CAT = [('wrong', 'wrong answer', C_W), ('partial', 'partly right (multi-answer)', '#f2a541'), ('truncated', 'cut off at max tokens', C_A),
           ('repetition', 'repetition loop', '#7b4fc4'), ('other', 'empty / refusal / format', '#9a9890')]
    SIG = [p for p in P if p['s'] and p['fo'] and p['fq']]
    if SIG:
        fig, axes = plt.subplots(2, 1, figsize=(13.3, 7.0), squeeze=False); axes = axes[:, 0]
        for ax, m in zip(axes, CUR):
            S = sorted((p for p in SIG if p['m'] == m), key=lambda p: ([nm for _, _, nm in LENS].index(p['nm']), p['b']))
            for j, p in enumerate(S):
                for k, F in enumerate((p['fo'], p['fq'])):
                    x0 = j * 2.5 + k * 1.05; bot = 0
                    for c, _, col in CAT:
                        v = F.get(c, 0) if c != 'other' else sum(n for kk, n in F.items() if kk not in ('wrong', 'partial', 'truncated', 'repetition'))
                        ax.bar(x0, v, 1.0, bottom=bot, color=col, edgecolor='white', lw=0.4); bot += v
                    win = (p['s'] > 0) == (k == 0)
                    ax.text(x0, bot + 6, ('F' if k == 0 else 'M') + ('*' if win else ''), ha='center', va='bottom', fontsize=8,
                            color=INK_ if win else MUT_, fontweight='bold' if win else 'normal')
            ax.set_xticks([j * 2.5 + 0.52 for j in range(len(S))]); ax.set_xticklabels([f"{p['nm']}\n{p['b']:.2f}" for p in S], fontsize=7.5)
            ax.set_ylabel('failed examples\n(of 650)', fontsize=9.5); ax.grid(alpha=0.3, axis='y'); ax.tick_params(axis='y', labelsize=8.5)
            ax.set_xlim(-0.8, len(S) * 2.5 - 0.6); ax.margins(y=0.12)
            for s_ in ('top', 'right'): ax.spines[s_].set_visible(False)
            nb = sum(p['s'] > 0 for p in S); ax.set_title(f'{short(m)}: the {len(S)} budgets with a significant winner (previous final better at {nb}, MCKP at {len(S) - nb})',
                                                          fontsize=10.5, loc='left')
        fig.legend([Patch(color=c) for _, _, c in CAT], [n for _, n, _ in CAT], fontsize=9.5, frameon=False, loc='upper center', ncol=5, bbox_to_anchor=(0.5, 0.94))
        fig.suptitle('How the failed RULER examples fail (generated tokens), per budget: F = previous final, M = MCKP, * = the significantly better side',
                     fontsize=11.5)
        fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(f'{FIG}/recent_deck_mckp_failures.png', dpi=150); plt.close(fig)
    # ---- 3. allocation, part by part, at the same memory
    PARTS = [('attn', 'attention W bits'), ('mlp', 'MLP W bits'), ('kb', 'K cache bits'), ('vb', 'V cache bits'), ('kk', 'K channels kept (%)'), ('vk', 'V channels kept (%)')]
    MK_ = dict(zip(CUR, ('o', 's')))
    def alloc(PK, SK, NMK, OUT):
        PP = [p for p in P if p[PK] is not None]
        OUTC = ((0, '#b5b3ad', 'no significant difference'), (1, C_A, 'previous final better'), (-1, C_W, f'{NMK} better'))
        fig, axes = plt.subplots(2, 3, figsize=(13.3, 7.2))
        for ax, (k, nm) in zip(axes.ravel(), PARTS):
            for m in CUR:
                for s_, col, _ in OUTC:
                    Q = [p for p in PP if p['m'] == m and p[SK] == s_]
                    ax.scatter([p[PK][k] for p in Q], [p['po'][k] for p in Q], marker=MK_[m], s=34, color=col, edgecolors='white', linewidths=0.5, zorder=3)
            v = [p[PK][k] for p in PP] + [p['po'][k] for p in PP]; lim = (min(v) - 0.03 * (max(v) - min(v)), max(v) + 0.03 * (max(v) - min(v)))
            ax.plot(lim, lim, ':', color=MUT_, lw=1); ax.set_xlim(lim); ax.set_ylim(lim)
            tol = 1.0 if k in ('kk', 'vk') else 0.05
            na, nb_ = sum(p['po'][k] > p[PK][k] + tol for p in PP), sum(p['po'][k] < p[PK][k] - tol for p in PP)
            ax.text(0.03, 0.97, f'previous final spends more: {na}', transform=ax.transAxes, fontsize=8.5, va='top', color=INK_)
            ax.text(0.97, 0.03, f'{NMK} spends more: {nb_}', transform=ax.transAxes, fontsize=8.5, ha='right', va='bottom', color=INK_)
            ax.set_title(nm, fontsize=11); ax.set_xlabel(NMK, fontsize=9.5); ax.set_ylabel('previous final', fontsize=9.5); ax.grid(alpha=0.3); ax.tick_params(labelsize=8.5)
        hd = [Line2D([], [], ls='', marker='o', ms=7, color=c) for _, c, _ in OUTC] + [Line2D([], [], ls='', marker=MK_[m], ms=7, mfc='white', mec=INK_) for m in CUR]
        fig.legend(hd, [n for _, _, n in OUTC] + [short(m) for m in CUR], fontsize=9.5, frameon=False, loc='upper center', ncol=5, bbox_to_anchor=(0.5, 0.945))
        fig.suptitle(f'Same memory, different spending: previous final vs {NMK} at all {len(PP)} budgets (every length; above the line = previous final spends more)', fontsize=11.5)
        fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(f'{FIG}/{OUT}', dpi=150); plt.close(fig)
    alloc('pm', 's', 'MCKP (FP16 reference)', 'recent_deck_mckp_alloc.png')
    alloc('pm4', 's4', 'MCKP (4-bit reference)', 'recent_deck_mckp4_alloc.png')
    # ---- 5. one budget, three allocations (user 2026-10-23: "results over 4bit mckp / fp16 mckp / ours and why fp16 mckp
    # improves"): the Llama 16K budget with the largest RULER gap between the two MCKPs; K / V cells = bits x kept channels
    TASKS = [('niah_single_1', 'single 1'), ('niah_single_2', 'single 2'), ('niah_single_3', 'single 3'), ('niah_multikey_1', 'multi-key 1'),
             ('niah_multikey_2', 'multi-key 2'), ('niah_multikey_3', 'multi-key 3'), ('niah_multivalue', 'multi-value'), ('niah_multiquery', 'multi-query'),
             ('ruler_vt', 'var. tracking'), ('ruler_cwe', 'common words'), ('ruler_fwe', 'freq. words'), ('ruler_qa_squad', 'QA squad'), ('ruler_qa_hotpot', 'QA hotpot')]
    LIN = ['self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj', 'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj']
    from matplotlib.colors import LinearSegmentedColormap
    cm3 = LinearSegmentedColormap.from_list('bits3', ['#f3f6fa', '#2a6fc4'])
    C3 = [p for p in P if p['m'] == 'Llama-3.1-8B-Instruct' and p['L'] == 16384 and p['suf'] == '' and p['mckp4'] is not None]
    if C3:
        p = max(C3, key=lambda p: p['mckp'] - p['mckp4']); m = p['m']
        fig = plt.figure(figsize=(13.3, 6.6)); gs = fig.add_gridspec(3, 2, width_ratios=[1.35, 1.0], hspace=0.62, wspace=0.25)
        trio = [('MCKP, 4-bit reference', p['a4'], p['r4'], '#8cc7a8', p['pm4']), ('MCKP, FP16 reference', p['a16'], p['r16'], C_M, p['pm']),
                ('previous final', p['ao'], p['ro'], C_A, p['po'])]
        for i, (lab, a, R, col, pp) in enumerate(trio):
            a = json.loads(a) if isinstance(a, str) else a; w = a['q']['w']; ax = fig.add_subplot(gs[i, 0]); nL = len(w[LIN[0]])
            eff = lambda t: [q[0] * (128 - pr) / 128 for q, pr in zip(a['q'][t], a['p'][t])]
            for r_, row in enumerate([w[n] for n in LIN] + [eff('k'), eff('v')]):
                for l_, v in enumerate(row): ax.add_patch(Rectangle((l_, r_ + (0.4 if r_ >= 7 else 0)), 0.92, 0.88, color=cm3((v - 1) / 3), lw=0))
            ax.set_xlim(-0.3, nL); ax.set_ylim(9.5, -0.2); ax.set_xticks([]); ax.tick_params(length=0)
            ax.set_yticks(np.array([0, 1, 2, 3, 4, 5, 6, 7.4, 8.4]) + 0.44); ax.set_yticklabels(['q', 'k', 'v', 'o', 'gate', 'up', 'down', 'K cache', 'V cache'], fontsize=8)
            for s_ in ax.spines.values(): s_.set_visible(False)
            ax.set_title(f"{lab}: RULER {100 * np.mean(list(R.values())):.1f}\nattention {pp['attn']:.2f}, MLP {pp['mlp']:.2f} | K {np.mean(eff('k')):.2f}, V {np.mean(eff('v')):.2f} effective bits",
                         fontsize=9.5, loc='left', color=INK_)
        for i_, bb in enumerate((1, 2, 3, 4)):
            fig.patches.append(Rectangle((0.06 + i_ * 0.06, 0.02), 0.014, 0.022, color=cm3((bb - 1) / 3), transform=fig.transFigure, figure=fig))
            fig.text(0.077 + i_ * 0.06, 0.031, f'{bb} bits', fontsize=8.5, va='center')
        fig.text(0.31, 0.031, 'K / V cells: bits x kept channels; one column = one layer', fontsize=8.5, va='center', color=MUT_)
        ax = fig.add_subplot(gs[:, 1]); yy = np.arange(len(TASKS)); h = 0.27
        for j, (lab, _, R, col, _) in enumerate(trio):
            sc_ = [100 * np.mean([v for (t, _), v in R.items() if t == tk]) for tk, _ in TASKS]
            ax.barh(yy + (j - 1) * h, sc_, h * 0.95, color=col, label=f'{lab} ({100 * np.mean(list(R.values())):.1f})')
        ax.set_yticks(yy); ax.set_yticklabels([n for _, n in TASKS], fontsize=9); ax.invert_yaxis(); ax.set_xlim(0, 105)
        ax.set_xlabel('RULER@16K task accuracy (%)', fontsize=9.5); ax.grid(alpha=0.3, axis='x'); ax.tick_params(axis='x', labelsize=8.5)
        for s_ in ('top', 'right'): ax.spines[s_].set_visible(False)
        ax.legend(fontsize=8.5, frameon=False, loc='lower center', bbox_to_anchor=(0.45, 1.0), ncol=1)
        fig.suptitle(f"Llama-3.1-8B, 16K, same {p['b']:.2f} GiB: the 4-bit-reference MCKP sells K-cache bits (light K row); the FP16-reference MCKP keeps them", fontsize=11)
        fig.subplots_adjust(left=0.07, right=0.985, top=0.84, bottom=0.1); fig.savefig(f'{FIG}/recent_deck_mckp3_example.png', dpi=150); plt.close(fig)
    # ---- 6. why the FP16 reference improves MCKP (finding 292): the single-module marginals the knapsack is solved on, measured
    # with every other module at 4 bits (run 2610142228) vs in FP16 (run 2610190720; Delta = d - d_ref, the module's own 4-bit
    # loss subtracted); per module type: (a) share of 4 -> 3-bit steps measured as free (<= 0), (b) loss per saved bit, 4 -> 2
    # bits (median over layers, the module's own cost unit), FP16 / 4-bit ratio written above
    MT = [('q', 'q'), ('k', 'k'), ('v', 'v'), ('o', 'o'), ('gate', 'gate'), ('up', 'up'), ('down', 'down'), ('K', 'K cache'), ('V', 'V cache')]
    RUNS = (('4-bit reference (every other module at 4 bits)', '2610142228', '#8cc7a8'), ('FP16 reference (every other module FP16)', '2610190720', C_M))
    MG, RAW, BASE = {}, {}, {}
    for m in CUR:
        for lab, run, _ in RUNS:
            f_ = glob.glob(f'save/search/mckp/{run}_{m}_wbits-eff_kvbits_*/iter_mckp.stats')
            if not f_: continue
            R = {}; S_ = json.load(open(f_[0])); BASE[(m, run)] = (S_['base_jsd'], f_[0].split('/')[-2])
            for ax_ in S_['marginals']:
                for mo in ax_['modules']:
                    dr = mo.get('d_ref', 0.0) if run == '2610190720' else 0.0
                    if mo['kind'] == 'w': t = mo['loc'][0].split('.')[1].replace('_proj', ''); i3, i2 = mo['options'].index(3), mo['options'].index(2)
                    else:
                        t = mo['kind'][0].upper(); ops = [json.dumps(o) for o in mo['options']]; i3, i2 = ops.index('[[3, 128], 0]'), ops.index('[[2, 128], 0]')
                    R.setdefault(t, []).append((mo['d'][i3] - dr, (mo['d'][i2] - dr) / -mo['cost'][i2]))
                    RAW[(m, run, t, mo['loc'][1] if mo['kind'] == 'w' else mo['loc'])] = (mo['d'][i3], mo['d'][i2], mo.get('d_ref'))
            MG[(m, lab)] = R
    if len(MG) == 4:
        fig, axes = plt.subplots(2, 2, figsize=(13.3, 6.8), gridspec_kw=dict(width_ratios=[1, 1.15]))
        xs = np.arange(len(MT)) + np.array([0] * 7 + [0.6] * 2); w_ = 0.38
        for r_, m in enumerate(CUR):
            for j, (lab, _, col) in enumerate(RUNS):
                R = MG[(m, lab)]
                fr = [100 * np.mean([x[0] <= 0 for x in R[t]]) for t, _ in MT]; pr = [np.median([x[1] for x in R[t]]) for t, _ in MT]
                axes[r_, 0].bar(xs + (j - 0.5) * w_, fr, w_ * 0.95, color=col, label=lab)
                axes[r_, 1].bar(xs + (j - 0.5) * w_, pr, w_ * 0.95, color=col, label=lab)
            p4 = [np.median([x[1] for x in MG[(m, RUNS[0][0])][t]]) for t, _ in MT]; p16 = [np.median([x[1] for x in MG[(m, RUNS[1][0])][t]]) for t, _ in MT]
            for x_, a_, b_ in zip(xs, p4, p16): axes[r_, 1].text(x_ + w_ / 2, b_ * 1.25, f'x{b_ / a_:.0f}' if b_ / a_ >= 10 else f'x{b_ / a_:.1f}', ha='center', fontsize=8, color=INK_)
            axes[r_, 1].set_yscale('log'); axes[r_, 1].set_ylim(min(p4) * 0.5, max(p16) * 4)
            for ax in axes[r_]:
                ax.set_xticks(xs); ax.set_xticklabels([n for _, n in MT], fontsize=9); ax.grid(alpha=0.3, axis='y'); ax.tick_params(axis='y', labelsize=8.5)
                for s_ in ('top', 'right'): ax.spines[s_].set_visible(False)
            axes[r_, 0].set_ylabel(f'{short(m)}\nsteps measured free (%)', fontsize=9.5); axes[r_, 1].set_ylabel('loss per saved bit (log)', fontsize=9.5)
        axes[0, 0].set_title('(a) 4 -> 3 bits measured as no loss or a gain (noise)', fontsize=10.5, loc='left')
        axes[0, 1].set_title('(b) price of 4 -> 2 bits, per saved bit (median over layers); x = FP16 / 4-bit', fontsize=10.5, loc='left')
        h_, l_ = axes[0, 0].get_legend_handles_labels()
        fig.legend(h_, l_, fontsize=10, frameon=False, loc='upper center', ncol=2, bbox_to_anchor=(0.5, 0.915))
        fig.suptitle('Why the FP16 reference helps MCKP: measured from the all-4-bit model, a module\'s damage is hidden in noise (a)\nand under-priced, the KV cache most (b) -> the knapsack sells K-cache bits',
                     fontsize=11.5)
        fig.tight_layout(rect=(0, 0, 1, 0.87)); fig.savefig(f'{FIG}/recent_deck_mckp_why.png', dpi=150); plt.close(fig)
    # ---- 7. why the FP16 reference improves MCKP, explained on one example (user 2026-10-23: "why are you only showing results in
    # explaining why fp16 mckp improve slide"): (1) how the knapsack prices one module -- Llama layer n/2, its K cache and its
    # q_proj (the same memory per bit at 16K: 8 KV heads x 128 x 16K tokens = 4096 x 4096 weights), whole-model loss with only that
    # module lowered, measured on top of the all-4-bit model vs on top of FP16; (2) what the knapsack then buys at one budget (the
    # Llama 16K budget with the largest gap between the two MCKPs): K-cache and q bits per layer; (3) what that does to RULER:
    # real generations where the FP16-reference pick answers and the 4-bit-reference pick does not
    m = 'Llama-3.1-8B-Instruct'; r4, r16 = '2610142228', '2610190720'
    C3 = [p for p in P if p['m'] == m and p['L'] == 16384 and p['suf'] == '' and p['mckp4'] is not None]
    if C3 and (m, r4) in BASE and (m, r16) in BASE:
        nL = 32; ly = nL // 2; p = max(C3, key=lambda p: p['mckp'] - p['mckp4'])
        fig = plt.figure(figsize=(13.3, 6.6)); gs = fig.add_gridspec(2, 3, width_ratios=[1.0, 1.1, 1.5], hspace=0.55, wspace=0.3)
        win = lambda run: 'answer window 128 tokens' if 'pp128' in BASE[(m, run)][1] else 'answer window 512 tokens'
        for r_, (run, ttl) in enumerate(((r4, 'from the all-4-bit model'), (r16, 'from FP16'))):
            ax = fig.add_subplot(gs[r_, 0]); b0 = BASE[(m, run)][0]; xs_ = [0, 1, 2, 3]
            for t, nm_, col in (('K', f'K cache, layer {ly}', C_W), ('q', f'q_proj, layer {ly}', '#6b6a65')):
                d3, d2, dr = RAW[(m, run, t, ly)]
                ys = [b0, b0 + dr, b0 + d3, b0 + d2] if run == r16 else [np.nan, b0, b0 + d3, b0 + d2]
                ax.plot(xs_, ys, '-o', ms=5, color=col, lw=1.8, label=nm_)
                ax.annotate(f'4->2: {ys[3] - ys[1]:+.3f}', (3, ys[3]), xytext=(6, 0), textcoords='offset points', fontsize=8.5, va='center', color=col)
            (k3, k2, kr), (q3, q2, qr) = RAW[(m, run, 'K', ly)], RAW[(m, run, 'q', ly)]
            rk = (k2 - (kr or 0)) / (q2 - (qr or 0))
            ax.text(0.03, 0.62 if r_ == 0 else 0.55, f'K costs {rk:.2f}x q\n-> K looks {"cheap: sold first" if rk < 1 else "expensive: kept"}', transform=ax.transAxes,
                    fontsize=9, color=INK_, fontweight='bold')
            ax.axhline(b0, color=MUT_, ls=':', lw=0.9)
            ax.set_xticks(xs_); ax.set_xticklabels(['FP16', '4', '3', '2'], fontsize=9); ax.set_xlim(-0.3, 4.4); ax.tick_params(axis='y', labelsize=8)
            ax.set_ylabel('whole-model loss', fontsize=9); ax.grid(alpha=0.3)
            ax.set_title(f'1  price one module, {ttl}\n({win(run)}; all others {"4-bit" if run == r4 else "FP16"})', fontsize=9.5, loc='left')
            if r_ == 0: ax.legend(fontsize=8, frameon=False, loc='upper left')
            if r_ == 1: ax.set_xlabel('bits of that one module', fontsize=9)
        A4, A16 = (json.loads(x) if isinstance(x, str) else x for x in (p['a4'], p['a16']))
        effk = lambda a: [q[0] * (128 - pr) / 128 for q, pr in zip(a['q']['k'], a['p']['k'])]
        mlpb = lambda a: [np.mean([a['q']['w'][n][l_] for n in ('mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj')]) for l_ in range(nL)]
        for r_, (nm_, f_) in enumerate((('K-cache bits', effk), ('MLP bits', mlpb))):
            ax = fig.add_subplot(gs[r_, 1]); xl = np.arange(nL)
            for a_, lab, col in ((A4, 'MCKP, 4-bit reference', '#8cc7a8'), (A16, 'MCKP, FP16 reference', C_M)):
                v = f_(a_); ax.step(xl, v, where='mid', color=col, lw=2, label=f'{lab} (mean {np.mean(v):.2f})')
            ax.set_ylim(0.8, 4.3); ax.set_xlim(-0.5, nL - 0.5); ax.grid(alpha=0.3); ax.tick_params(labelsize=8)
            ax.set_title(f"2  the knapsack's pick, {p['b']:.2f} GiB: {nm_}", fontsize=9.5, loc='left'); ax.legend(fontsize=8, frameon=False, loc='upper right')
            if r_ == 1: ax.set_xlabel('layer', fontsize=9)
        # 3: real generations, FP16-reference pick right / 4-bit-reference pick wrong, retrieval tasks first
        l4, l16 = locate(m, 16384, p['a4']), locate(m, 16384, p['a16'])
        R4 = {(x['task'], x['sample_index']): x for x in (rows_of(l4[1], l4[2], 16384) or [])} if l4 else {}
        R16 = {(x['task'], x['sample_index']): x for x in (rows_of(l16[1], l16[2], 16384) or [])} if l16 else {}
        import difflib
        PRI = ('niah_multikey_3', 'niah_single_3', 'niah_multikey_2', 'niah_multiquery')
        TN = {'niah_multikey_3': 'multi-key 3 (uuid)', 'niah_single_3': 'single 3 (uuid)', 'niah_multikey_2': 'multi-key 2 (number)', 'niah_multiquery': 'multi-query (numbers)'}
        clean = lambda t: ' '.join(t.replace(':', ' ', 1).split())[:44] if t.strip(' :\n') else '(no answer)'
        pick = []
        for t in PRI:   # per task, the 4-bit-reference failure closest to the right answer (the near miss)
            ks = [k for k in R4 if k[0] == t and k in R16 and R16[k]['score'] >= 1 and R4[k]['score'] <= 0]
            if ks: pick.append(max(ks, key=lambda k: difflib.SequenceMatcher(None, ' '.join(R16[k]['references']), clean(R4[k]['prediction'])).ratio()))
        ax = fig.add_subplot(gs[:, 2]); ax.axis('off')
        ax.text(0, 1.0, f"3  real RULER@16K answers, {p['b']:.2f} GiB", fontsize=9.5, va='top', transform=ax.transAxes)
        for i, k in enumerate(pick):
            y_ = 0.92 - i * 0.2
            ax.text(0, y_, TN[k[0]], fontsize=8.5, transform=ax.transAxes, color=MUT_)
            for j, (lab, txt, col) in enumerate((('answer  ', ', '.join(R16[k]['references'])[:44], INK_), ('4-bit   ', clean(R4[k]['prediction']), C_W),
                                                 ('FP16    ', clean(R16[k]['prediction']), C_M))):
                ax.text(0, y_ - 0.045 * (j + 1), lab + txt, fontsize=8, transform=ax.transAxes, color=col, family='monospace')
        n4 = sum(1 for k in R4 if k in R16 and R16[k]['score'] >= 1 and R4[k]['score'] <= 0); n16 = sum(1 for k in R4 if k in R16 and R4[k]['score'] >= 1 and R16[k]['score'] <= 0)
        ax.text(0, 0.92 - len(pick) * 0.2, f"RULER@16K: 4-bit-ref MCKP {p['mckp4']:.1f}, FP16-ref MCKP {p['mckp']:.1f}\n"
                f"right only with FP16 ref: {n4} examples; only with 4-bit ref: {n16}", fontsize=8.5, va='top', transform=ax.transAxes, color=INK_)
        fig.suptitle('Why the FP16 reference helps MCKP (Llama-3.1-8B, 16K): on top of the all-4-bit model, K-cache damage is masked, so K looks cheap;\n'
                     'the knapsack sells K-cache bits (and buys MLP bits), and retrieval answers break into near misses',
                     fontsize=10.5)
        fig.subplots_adjust(left=0.06, right=0.995, top=0.84, bottom=0.08); fig.savefig(f'{FIG}/recent_deck_mckp_why2.png', dpi=150); plt.close(fig)
    # ---- 4. the newest stage-1 arm at 16K: objective-only picks, wikitext calibration with FP16 weights around (finding 304)
    fig, axes = plt.subplots(1, 2, figsize=(13.3, 5.0)); drew = False
    for ax, (m, arm) in zip(axes, CUR.items()):
        S = {n_: {} for n_ in ('new', 'cur')}
        for suf in ('', '_mid'):
            N = glob.glob(f'{AT}/2610120000_{m}_{TAG}_t16384{suf}_gf3sel*_bo3_moo4_wt2bg16'); C = glob.glob(f'{AT}/2610120000_{m}_{TAG}_t16384{suf}_gf3sel*_bo3_{arm}')
            for n_, Dd in (('new', N), ('cur', C)):
                if Dd: S[n_].update({float(r['budget']): r['arch_json'] for r in csv.DictReader(open(f'{Dd[0]}/archs.csv')) if r['kind'] == 'proxy'})
        Q = sorted((p for p in P if p['m'] == m and p['L'] == 16384), key=lambda p: p['b'])
        if not Q: continue
        xs = [p['b'] for p in Q]
        ax.plot(xs, [p['mckp'] for p in Q], '-.', marker='o', ms=4, color=C_M, lw=1.5, label='MCKP (FP16 reference)')
        ax.plot(xs, [p['ours'] for p in Q], '-', marker='o', ms=4, color=C_A, lw=1.8, label='previous final (4-D search + selection)')
        def closest(Dct, b): k_ = min(Dct, key=lambda x: abs(x - b)) if Dct else None; return Dct[k_] if k_ is not None and abs(k_ - b) < 0.01 else None
        cur, new = [], []
        for b in xs:
            a_c, a_n = closest(S['cur'], b), closest(S['new'], b); lc = locate(m, 16384, a_c) if a_c else None; ln = locate(m, 16384, a_n) if a_n else None
            cur.append(100 * np.mean(list(lc[0].values())) if lc else np.nan)
            new.append((100 * np.mean(list(ln[0].values())), paired(ln[0], lc[0])[1] if lc else 0) if ln else (np.nan, 0))
        ax.plot(xs, cur, '--', marker='o', ms=4, color='#9a9890', lw=1.4, label='objective-only pick, current stage 1 (gov, 4-bit weights around)')
        yn = [v for v, _ in new]; ax.plot(xs, yn, '-', marker='o', ms=4.5, color=C_W, lw=1.6, label='objective-only pick, new stage 1 (wikitext, FP16 weights around)')
        nw_ = 0
        for x_, (v, s_) in zip(xs, new):
            if np.isfinite(v) and s_ < 0: ax.plot(x_, v, 'v', ms=10, color=C_W, mec='white', zorder=4); nw_ += 1
        nm_ = int(np.isfinite(yn).sum()); drew |= nm_ > 0
        ax.text(0.97, 0.04, f"wikitext arm measured at {nm_} budget{'s' if nm_ != 1 else ''}:\nworse than the current pick at {nw_} (paired 95%)", transform=ax.transAxes, ha='right', va='bottom', fontsize=9, color=INK_)
        ax.set_title(f'{short(m)}, RULER@16K (budgets + midpoints)', fontsize=11); ax.set_xlabel('memory budget (GiB at 16K)', fontsize=10); ax.grid(alpha=0.3); ax.tick_params(labelsize=8.5)
        if ax is axes[0]: ax.set_ylabel('RULER (seed 0)', fontsize=10)
    hl = {}
    for ax_ in axes:
        for h_, l_ in zip(*ax_.get_legend_handles_labels()): hl.setdefault(l_, h_)
    hl['significantly worse than the current pick'] = Line2D([], [], ls='', marker='v', ms=9, color=C_W)
    fig.legend(list(hl.values()), list(hl.keys()), fontsize=9.5, frameon=False, loc='upper center', ncol=3, bbox_to_anchor=(0.5, 0.995))
    if drew: fig.tight_layout(rect=(0, 0, 1, 0.84)); fig.savefig(f'{FIG}/recent_deck_arm_wt2.png', dpi=150)
    plt.close(fig)
def _figs_why_split():
    """Why split attention / MLP weight bits, as a mechanism on real data (2026-10-23; user: "why did you drop detailed explain on
    why should we split attn mlp?"):
      recent_deck_why_split.png  per model: (1) from the joint search's pick at every 16K budget, move 0.5 bit between attention
                                 and MLP at the same memory (labelled set, findings 187-190): the stage-2 loss calls BOTH moves worse,
                                 RULER@16K (seed 0) rewards attention-up and punishes attention-down -> the loss cannot see the
                                 attention benefit; (2) so a joint W search driven by that loss only explores a band (all ~10k configs
                                 it tried), while separate attention / MLP fronts make attention-heavy configs available and the
                                 split pipeline picks them (finding 212)"""
    from matplotlib.lines import Line2D
    sys.argv = ['x']; sys.path.insert(0, '/home1/leesangjun/cpu_jobs/actquant_twin')
    import labset as _ls                                                 # noqa: E402
    os.chdir(REPO)
    C_A, C_D, INK_, MUT_ = '#2a78d6', '#d0562c', '#222222', '#6b6a65'
    CF_ = {'Llama-3.1-8B-Instruct': 'config/llama.json', 'Qwen2.5-7B-Instruct': 'config/qwen2.json'}
    SC_ = f'{AT}/stage2_candidates_m_rot_s1_a100_m_rot_a100.json'; J = json.load(open(SC_)) if os.path.exists(SC_) else {}
    def sig(p, q):
        ks = sorted(set(p) & set(q)); d = 100 * np.array([p[k] - q[k] for k in ks], float); rr = np.random.default_rng(0)
        lo, hi = np.percentile(d[rr.integers(len(d), size=(2000, len(d)))].mean(1), [2.5, 97.5]); return 1 if lo > 0 else -1 if hi < 0 else 0
    acc_ = lambda R: 100 * np.mean(list(R.values()))
    fig, axes = plt.subplots(2, 2, figsize=(13.3, 7.4), gridspec_kw=dict(width_ratios=[1.25, 1]))
    for r_, m_ in enumerate(MODELS):
        LB = _ls.labelled(m_); os.chdir(REPO); ax = axes[r_, 0]
        by = {(r['kind'], r['b']): r for r in LB}; cnt = {+1: [0, 0, 0, 0], -1: [0, 0, 0, 0]}
        for (k, b), p in sorted(by.items()):
            if k != 'pick': continue
            ax.plot(p['proxy'], acc_(p['s0']), 'o', ms=7, mfc='white', mec=INK_, mew=1.6, zorder=4)
            for kk, col, sgn in (('a+0.5', C_A, +1), ('a-0.5', C_D, -1)):
                q = by.get((kk, b))
                if not q: continue
                ax.annotate('', (q['proxy'], acc_(q['s0'])), (p['proxy'], acc_(p['s0'])), arrowprops=dict(arrowstyle='-|>', color=col, lw=1.6, alpha=0.85), zorder=3)
                ax.plot([q['proxy']], [acc_(q['s0'])], ls='', marker='o', ms=1, alpha=0)          # arrow heads inside the axis limits
                c = cnt[sgn]; c[0] += 1; c[1] += q['proxy'] > p['proxy']; s_ = sig(q['s0'], p['s0']); c[2] += s_ > 0; c[3] += s_ < 0
        ax.set_xscale('log'); ax.grid(alpha=0.3); ax.tick_params(labelsize=8.5)
        ax.set_xticks([0.3, 0.4, 0.6, 1.0, 1.5]); ax.set_xticklabels(['0.3', '0.4', '0.6', '1.0', '1.5']); ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_xlabel('stage-2 loss (log; lower = better)', fontsize=9.5); ax.set_ylabel(f"{MODELS[m_]['short']}\nRULER@16K (seed 0)", fontsize=10)
        u, d = cnt[+1], cnt[-1]
        ax.text(0.98, 0.05, f'attention +0.5 bit (MLP pays): loss worse at {u[1]}/{u[0]}; RULER better {u[2]}, worse {u[3]}\n'
                f'attention -0.5 bit (MLP gets it): loss worse at {d[1]}/{d[0]}; RULER better {d[2]}, worse {d[3]}',
                transform=ax.transAxes, ha='right', va='bottom', fontsize=8.5, color=INK_)
        if r_ == 0: ax.set_title('1  same memory, move 0.5 bit between attention and MLP, from each 16K pick:\n'
                                 '   the loss calls both moves worse; RULER punishes attention-down, often rewards attention-up', fontsize=10, loc='left')
        # 2: reach of the joint search vs the split fronts (as recent_split_reach)
        ax = axes[r_, 1]; cfg = json.load(open(CF_[m_]))[m_]; SH = cfg['linear_shape']; numel = {k: v[0] * v[1] for k, v in SH.items()}
        ATT = [k for k in SH if k.startswith('self_attn')]; MLP = [k for k in SH if k.startswith('mlp')]
        gb = lambda w, G: sum(numel[k] * b for k in G for b in w[k]) / (sum(numel[k] for k in G) * len(w[G[0]]))
        CW = sorted(glob.glob(f'save/search/think/2610080605_{m_}_wbits*_ct/iter_*.stats'), key=lambda f: int(f.rsplit('_', 1)[1].split('.')[0]))
        PR = glob.glob(f'{AT}/2610051830_{m_}_gf3/cand.stats')
        if CW and PR:
            xa = np.array([(gb(e[0]['q']['w'], MLP), gb(e[0]['q']['w'], ATT)) for e in json.load(open(CW[-1]))['archive']])
            xp = np.array([(gb(e[0]['q']['w'], MLP), gb(e[0]['q']['w'], ATT)) for e in json.load(open(PR[0]))['archive']])
            ax.scatter(xp[:, 0], xp[:, 1], s=6, color='#a9c8ee', alpha=0.5, linewidths=0, zorder=1)
            ax.scatter(xa[:, 0], xa[:, 1], s=4, color='#8d8b85', alpha=0.35, linewidths=0, zorder=2)
            BA = J.get(m_, {}).get('_bud_arch', {})
            for k, col in (('comb proxy|calib', INK_), ('gf3 proxy|calib design', C_A)):
                pts = np.array([(gb(json.loads(BA[b][k])['q']['w'], MLP), gb(json.loads(BA[b][k])['q']['w'], ATT)) for b in BA if BA[b].get(k)])
                if len(pts): ax.scatter(pts[:, 0], pts[:, 1], s=55, facecolors='white' if col == INK_ else col, edgecolors=col, linewidths=1.6, zorder=4)
            ax.plot([1.9, 4.1], [1.9, 4.1], '-', color='#555555', lw=0.9, zorder=3)
            ax.set_xlim(1.9, 4.1); ax.set_ylim(1.9, 4.1); ax.grid(alpha=0.3); ax.tick_params(labelsize=8.5)
            ax.set_xlabel('MLP weight bits (mean)', fontsize=9.5); ax.set_ylabel('attention weight bits (mean)', fontsize=9.5)
        if r_ == 0: ax.set_title('2  so a joint W search (driven by that loss) stays in a band;\n'
                                 '   split attention / MLP fronts reach attention-heavy configs', fontsize=10, loc='left')
    H = [Line2D([], [], ls='', marker='o', ms=7, mfc='white', mec=INK_, mew=1.6), Line2D([], [], color=C_A, lw=1.8), Line2D([], [], color=C_D, lw=1.8),
         Line2D([], [], ls='', marker='o', ms=5, color='#8d8b85'), Line2D([], [], ls='', marker='o', ms=5, color='#a9c8ee'),
         Line2D([], [], ls='', marker='o', ms=8, mfc='white', mec=INK_, mew=1.6), Line2D([], [], ls='', marker='o', ms=8, color=C_A)]
    fig.legend(H, ['joint search pick', 'attention +0.5 bit, MLP pays', 'attention -0.5 bit, MLP gets it', 'joint W search: every config it tried',
                   'split fronts: configs available', 'chosen, joint (16K budgets)', 'chosen, split (16K budgets)'],
               fontsize=9, frameon=False, loc='lower center', ncol=4, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle('Why split attention and MLP weight bits: the loss cannot see what attention bits buy, so a search on one joint weight front never tries them',
                 fontsize=11.5)
    fig.tight_layout(rect=(0, 0.08, 1, 0.96)); fig.savefig(f'{FIG}/recent_deck_why_split.png', dpi=150); plt.close(fig)
def _figs_1025():
    """Deck SJ/ppt/261025 (2026-10-29; user: "make ppt for recent progress in SJ/ppt/261025"): slide versions of the 10-23 .. 10-28
    results, absolute values side by side, examples first. Data helpers are the ones the judges use (cpu_jobs/actquant_twin/
    token_why.py: s0 / s1 / picks / rows / kind / prof), so every number matches the PROJECT.md tables.
    10-29 (user: "make the PPT easily, compactly and intuitively"): slide-size figures, 12-15 pt text, no suptitles (the slide title
    carries the message), at most two panels; two new ones replace dense project figures on the slides:
      d1025_board.png          results per budget: ours vs MCKP-FP16 / vs previous final, both RULER values per cell, colour = paired verdict
      d1025_misrank.png        objective_vs_ruler.log in two panels: agreement with RULER per length, the part it mis-buys when wrong
      d1025_kv_background.png  why the FP16 stage-1 reference: the KV loss with 4-bit vs FP16 weights around it
      d1025_mckp_window.png    the 4-bit -> FP16 MCKP gain split into scoring window (128 -> 512 tokens) and reference (finding 316)
      d1025_failures.png       how our losses / wins against MCKP-FP16 fail: failure types, first-answer-token margin, real answers
      d1025_window_test.png    TEST 1: does a deployment-length loss rank like RULER? one pair at every window + agreement per length
      d1025_high_scorers.png   at equal memory, what the top third by RULER spends on (one budget per length, both models)
      d1025_gpcand.png         the transferred GP's candidate in our seed-1 choice (Llama 16K / 32K) and the task that decides it
      d1025_other_bench.png    LongBench-E / HELMET@16K at three budgets: previous final vs MCKP-FP16 vs uniform"""
    import re
    from collections import Counter
    TW_ = '/home1/leesangjun/cpu_jobs/actquant_twin'; sys.argv = ['x']; sys.path.insert(0, TW_); sys.path.insert(0, os.path.join(REPO, 'tests'))
    from labset import ruler_per_ex                                      # noqa: E402
    from ruler_failure_analysis import classify                          # noqa: E402
    os.chdir(REPO)
    NS = dict(json=json, glob=glob, csv=csv, os=os, re=re, np=np, Counter=Counter, classify=classify, ruler_per_ex=ruler_per_ex)
    src = open(f'{TW_}/token_why.py').read().replace("os.path.dirname(os.path.abspath(__file__))", repr(TW_))
    exec(src[src.index('AT = '):src.index("K = ['near-miss'")], NS)
    s0, s1, picks, rows, kind, prof, sig, key_, TAG = (NS[k] for k in ('s0', 's1', 'picks', 'rows', 'kind', 'prof', 'sig', 'key', 'TAG'))
    OURS, PREV = NS['OURS'], NS['PREV']
    INK_, MUT_, C_O, C_M, C_P, C_U, C_J = '#222222', '#6b6a65', '#1f3f7a', '#d4682a', '#7fa7d9', '#8a8a8a', '#6a51a3'
    accf = lambda p: 100 * np.mean(list(p.values()))
    short = lambda m: MODELS[m]['short']; MS = list(PREV)
    csvd = lambda pat: {r['budget']: r['arch_json'] for g in glob.glob(f'{AT}/{pat}/archs.csv')[:1] for r in csv.DictReader(open(g))}
    def mean_kbits(a):
        a = json.loads(a) if isinstance(a, str) else a; return np.mean([q[0] for q in a['q']['k']])
    # ---- 0. why the FP16 reference (the 10-22 KV-front figure, relabelled: FP16 is our stage 1 now, user decision 10-24)
    from tests.dbs_search import load as _load
    KVD = {'Llama-3.1-8B-Instruct': ('2610190348_Llama-3.1-8B-Instruct_eff_kvbits*mgovs*_ct', '2610211810_Llama-3.1-8B-Instruct_eff_kvbits*_bg16'),
           'Qwen2.5-7B-Instruct': ('2610210933_Qwen2.5-7B-Instruct_eff_kvbits*mgovs*_ct', '2610211813_Qwen2.5-7B-Instruct_eff_kvbits*_bg16')}
    def newest(pat):
        g = glob.glob(f'save/search/think/{pat}')
        fs = sorted(glob.glob(g[0] + '/iter_*.stats'), key=lambda f: int(f.rsplit('_', 1)[1].split('.')[0])) if g else []
        return fs[-1] if fs else None
    # 10-29 (user: "make the PPT easily, compactly and intuitively"): every slide figure below is drawn at slide size (12.8 in wide)
    # with 12-15 pt text and no suptitle -- the slide title carries the message
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.5)); drew = False
    for ax, (m, (p4, p16)) in zip(axes, KVD.items()):
        for pat, col, lab in ((p4, '#9a9890', 'before: weights at 4 bits around it'), (p16, '#2a78d6', 'now: weights in FP16 around it')):
            f_ = newest(pat)
            if not f_: continue
            U = _load(f_)[1]; x = np.array([e[2] for e in U]); y = np.array([e[1] for e in U]); drew = True
            ax.scatter(x, y, s=3, color=col, alpha=0.22, linewidths=0)
            o = np.argsort(x); fx, fy, best = [], [], np.inf
            for i in o:
                if y[i] < best: best = y[i]; fx.append(x[i]); fy.append(y[i])
            ax.plot(fx, fy, '-', color=col, lw=3.2, label=lab)
            if col == '#9a9890':
                j = int(np.searchsorted(fx, 3.4)); j = min(j, len(fx) - 1)
                ax.annotate('flat above ~3 bits:\nKV damage hidden', xy=(fx[j], fy[j]), xytext=(0.5, 0.72), textcoords='axes fraction', fontsize=13,
                            color='#5f5e5a', arrowprops=dict(arrowstyle='->', color='#5f5e5a', lw=1.4))
        ax.set_yscale('log'); ax.set_xlabel('effective KV bits', fontsize=14); ax.grid(alpha=0.3); ax.set_title(short(m), fontsize=15)
        ax.tick_params(labelsize=12)
    axes[0].set_ylabel('stage-1 KV loss (log)', fontsize=14)
    h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, fontsize=14, frameon=False, loc='upper center', ncol=2)
    if drew: fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(f'{FIG}/d1025_kv_background.png', dpi=150)
    plt.close(fig)
    # ---- A. MCKP: window vs reference (16K, both models)
    KS = [('4-bit ref, 128-token window', ('mckpopt_fine', 'mckpopt'), '#3b6fb6', '-'), ('4-bit ref, 512-token window', ('mckp4b512',), '#8fb3e3', '-'),
          ('FP16 ref, 512-token window', ('mckpfp16',), C_M, '-')]
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.5)); shares = {}
    for c, m in enumerate(MS):
        L = 16384; O = picks(m, L, OURS); res = {}; ax = axes[c]
        for lab, sfxs, col, ls in KS:
            P_ = next((d for d in (csvd(f'2610150100_{m}_{TAG}_t{L}_{s}') for s in sfxs) if d), {})
            pts = sorted((float(b), accf(s0(m, a, L)), mean_kbits(a)) for b, a in P_.items() if s0(m, a, L))
            if not pts: continue
            res[lab] = {round(b, 3): (r, k) for b, r, k in pts}; xs, rs, ks = zip(*pts)
            ax.plot(xs, rs, '-o', ms=6, color=col, lw=2.6, label=f'MCKP, {lab}')
        po = sorted((float(b), accf(s0(m, a, L)), mean_kbits(a)) for b, a in O.items() if s0(m, a, L))
        if po:
            xs, rs, ks = zip(*po); ax.plot(xs, rs, '--s', ms=5, color=INK_, lw=1.6, label='ours')
        if len(res) == 3:
            a_, b_, c_ = (res[l] for l, *_ in KS); sh = []
            for b in a_:
                if b in b_ and b in c_ and c_[b][0] - a_[b][0] >= 2: sh.append((b_[b][0] - a_[b][0]) / (c_[b][0] - a_[b][0]))
            shares[m] = (np.median(sh), len(sh)) if sh else None
            if sh: ax.text(0.97, 0.05, f'window = {100 * np.median(sh):.0f}% of the gain\n(median of {len(sh)} budgets)',
                           transform=ax.transAxes, ha='right', va='bottom', fontsize=14, color=INK_, fontweight='bold')
        ax.set_title(short(m), fontsize=15); ax.set_xlabel('memory budget at 16K (GiB)', fontsize=13); ax.grid(alpha=0.3); ax.tick_params(labelsize=12)
    axes[0].set_ylabel('RULER@16K (%)', fontsize=14)
    h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, fontsize=13, frameon=False, loc='upper center', ncol=2)
    fig.tight_layout(rect=(0, 0, 1, 0.84)); fig.savefig(f'{FIG}/d1025_mckp_window.png', dpi=150); plt.close(fig)
    # ---- B. failures: one budget where ours loses to MCKP-FP16 (16K) and one where it wins (32K), Llama
    m = MS[0]; CASES = []
    for L, want in ((16384, -1), (32768, +1)):
        O = picks(m, L, OURS); MK = csvd(f'2610150100_{m}_{TAG}_t{L}_mckpfp16'); best = None
        for b in O:
            so, sm_ = s0(m, O[b], L), s0(m, MK.get(b), L) if MK.get(b) else None
            if not (so and sm_) or key_(O[b]) == key_(MK[b]): continue
            d, s = sig(so, sm_)
            if s and np.sign(d) == want and (best is None or abs(d) > abs(best[1])): best = (b, d)
        if best: CASES.append((L, best[0], best[1], O[best[0]], MK[best[0]]))
    if CASES:
        KK = [('near-miss', ('near-miss',), 'near miss (right needle, a digit wrong)', '#f2a541'), ('wrong', ('wrong',), 'wrong item', C_M),
              ('partial', ('partial',), 'partly right', '#e8c89a'), ('other', ('truncated', 'repetition', 'refusal', 'empty', 'format-miss'), 'other', '#b4b2a9')]
        fig = plt.figure(figsize=(12.8, 5.6)); gs = fig.add_gridspec(2, len(CASES), height_ratios=[1, 1.45], hspace=0.36, wspace=0.32)
        for j, (L, b, d, ao, am) in enumerate(CASES):
            ro, rm = rows(m, ao, L), rows(m, am, L); po, pm = prof(dict(ro)), prof(dict(rm)); ax = fig.add_subplot(gs[0, j])
            for i, (nm, P_) in enumerate((('ours', po), ('MCKP-FP16', pm))):
                bot = 0
                for k, ks_, lab, col in KK:
                    v = sum(P_['fails'].get(x, 0) for x in ks_); ax.barh(i, v, left=bot, color=col, height=0.62, label=lab if i == 0 else None); bot += v
                ax.text(bot + 6, i, f"{bot} fails", va='center', fontsize=12, color=INK_)
            ax.set_yticks([0, 1]); ax.set_yticklabels(['ours', 'MCKP-FP16'], fontsize=13); ax.invert_yaxis(); ax.set_xlim(0, ax.get_xlim()[1] * 1.3)
            ax.tick_params(axis='x', labelsize=11)
            for s_ in ('top', 'right'): ax.spines[s_].set_visible(False)
            who = f"MCKP-FP16 {pm['acc']:.1f} vs ours {po['acc']:.1f}" if d < 0 else f"ours {po['acc']:.1f} vs MCKP-FP16 {pm['acc']:.1f}"
            ax.set_title(f"{short(m).split('-')[0]} {L // 1024}K, {float(b):.2f} GiB: {who}", fontsize=13.5, loc='left', color=C_M if d < 0 else C_O)
            # real answers: examples the winner gets right and the loser misses, near misses first
            W, Lr = (rm, ro) if d < 0 else (ro, rm); wl, ll = ('MCKP', 'ours') if d < 0 else ('ours', 'MCKP')
            ex = [k for k in Lr if float(W[k]['score']) >= 1 and float(Lr[k]['score']) <= 0]
            ex.sort(key=lambda k: (kind(Lr[k]) != 'near-miss', kind(Lr[k]) != 'wrong', k))
            ax2 = fig.add_subplot(gs[1, j]); ax2.axis('off')
            cl = lambda t: ' '.join(t.replace(':', ' ', 1).split())[:26] if t.strip(' :\n') else '(no answer)'
            ax2.text(0, 1.0, f'right for {wl}, wrong for {ll}: {len(ex)} examples, e.g.', fontsize=12.5, va='top', transform=ax2.transAxes, color=INK_)
            for i, k in enumerate(ex[:3]):
                y_ = 0.83 - i * 0.28; refs = W[k]['references']
                ref = ', '.join(refs)[:26] if isinstance(refs, list) else str(refs)[:26]
                ax2.text(0, y_, f"{k[0].replace('niah_', '').replace('ruler_', '').replace('qa_', ''):11s} answer {ref}", fontsize=12, family='monospace', color=MUT_,
                         transform=ax2.transAxes, va='top')
                for jj, (lab, txt, col) in enumerate(((ll, cl(Lr[k]['prediction']), C_M if ll == 'MCKP' else C_O), (wl, cl(W[k]['prediction']), C_O if wl == 'ours' else C_M))):
                    ax2.text(0, y_ - 0.08 * (jj + 1), f"{'':11s} {lab:6s} {txt}", fontsize=12, family='monospace', color=col, transform=ax2.transAxes, va='top')
        h, l = fig.axes[0].get_legend_handles_labels()
        fig.legend(h, l, fontsize=12.5, frameon=False, loc='upper center', ncol=4)
        fig.subplots_adjust(left=0.105, right=0.99, top=0.84, bottom=0.0); fig.savefig(f'{FIG}/d1025_failures.png', dpi=150); plt.close(fig)
    # ---- C. TEST 1: length-matched loss vs RULER (pglen), one pair + agreement per length
    T_ = 'pg_smargin_pp512_s128_chat_sl'; YARN = {65536: '_y2', 131072: '_y4'}; pool = {L: {'gov4K': [0, 0], 'pg4K': [0, 0], 'pgL': [0, 0]} for L in (32768, 65536, 131072)}
    EXP = None
    for m in MS:
        D = glob.glob(f'{AT}/2610271900_{m}_*_pglen')
        if not D: continue
        D = D[0]; PJ = json.load(open(f'{D}/pairs.json')); rws = list(csv.DictReader(open(f'{D}/archs.csv'))); obj = {}
        for f in glob.glob(f'{AT}/bo3/{m}_eps_*/iter_200.stats'):
            for e in json.load(open(f))['archive']:
                if e[1] > 0: obj.setdefault(key_(e[0]), e[1])
        MD = f'{AT}/2610200000_{m}_mckpdiag'; MC = json.load(open(f'{MD}/cand.stats'))['archive']
        for f in glob.glob(f'{MD}/proxy_reg/smargin_shard*.jsonl'):
            for x in map(json.loads, open(f)): obj.setdefault(key_(MC[x['u']][0]), x['new'])
        def lossw(i, W):
            f = f'{D}/m_rot_a100' + (YARN.get(W, '') if m.startswith('Qwen') else '') + f'/result_{i}.json'
            v = json.load(open(f)).get(f'{T_}{W}') if os.path.exists(f) else None
            return v if isinstance(v, (int, float)) else None
        for p in PJ['pairs']:
            L, io, ix, d = p['L'], p['i_ours'], p['i_other'], p['ruler_base_minus_ours']
            g = obj[key_(rws[ix]['arch_json'])] - obj[key_(rws[io]['arch_json'])]
            l4, lL = (lambda a, b: None if a is None or b is None else a - b)(lossw(ix, 4096), lossw(io, 4096)), \
                     (lambda a, b: None if a is None or b is None else a - b)(lossw(ix, L), lossw(io, L))
            if l4 is None or lL is None: continue
            for k, x in (('gov4K', g), ('pg4K', l4), ('pgL', lL)): pool[L][k][0] += int(np.sign(-x) == np.sign(d)); pool[L][k][1] += 1
            if m.startswith('Llama') and L == 131072 and d > 0 and g > 0 and (EXP is None or d > EXP['d']):
                ws = [4096, 32768, 65536, 131072]
                EXP = dict(m=m, L=L, b=p['budget'], base=p['base'], d=d, gov=(obj[key_(rws[io]['arch_json'])], obj[key_(rws[ix]['arch_json'])]),
                           pg={W: (lossw(io, W), lossw(ix, W)) for W in ws}, r=(accf(s0(m, rws[io]['arch_json'], L)), accf(s0(m, rws[ix]['arch_json'], L))))
    if EXP:
        fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.5), gridspec_kw=dict(width_ratios=[1.1, 1]))
        ax = axes[0]; ws = sorted(EXP['pg']); xl = ['gov 4K\n(now)'] + [f'PG19\n{W // 1024}K' for W in ws]
        for j, (lab, col) in enumerate((('ours', C_O), (f"{'MCKP-FP16' if EXP['base'] == 'MCKP' else 'previous final'}", C_M))):
            ys = [EXP['gov'][j]] + [EXP['pg'][W][j] for W in ws]
            ax.plot(range(len(ys)), ys, '-o', color=col, lw=3, ms=8, label=f"{lab}  (RULER {EXP['r'][j]:.1f})")
        ax.axvspan(-0.4, 0.4, color='#ececec', zorder=0)
        ax.set_xticks(range(len(xl))); ax.set_xticklabels(xl, fontsize=12); ax.set_xlabel('loss window', fontsize=13); ax.set_ylabel('loss (lower = better)', fontsize=13)
        ax.grid(alpha=0.3); ax.tick_params(axis='y', labelsize=11); ax.legend(fontsize=12.5, frameon=False, loc='upper left')
        ax.set_title(f"{short(EXP['m'])} 128K, {float(EXP['b']):.2f} GiB: the loss prefers ours\nat every window, RULER prefers the baseline", fontsize=13.5, loc='left')
        ax = axes[1]; Ls_ = sorted(pool); w_ = 0.38
        for j, (k, lab, col) in enumerate((('gov4K', '4K window (now)', '#9a9890'), ('pgL', 'window = context length', C_O))):
            v = [100 * pool[L][k][0] / max(pool[L][k][1], 1) for L in Ls_]
            ax.bar(np.arange(len(Ls_)) + (j - 0.5) * w_, v, w_ * 0.94, color=col, label=lab)
            for x_, vv in zip(np.arange(len(Ls_)) + (j - 0.5) * w_, v): ax.text(x_, vv + 1.5, f'{vv:.0f}%', ha='center', fontsize=12)
        ax.axhline(50, color=MUT_, ls=':', lw=1.2, label='coin flip')
        ax.axhline(75, color=C_M, ls='--', lw=1.2); ax.text(-0.5, 76.5, 'bar set in advance: 75%', fontsize=11, color=C_M)
        ax.set_ylim(0, 105); ax.set_xticks(range(len(Ls_))); ax.set_xticklabels([f'{L // 1024}K\n({pool[L]["pgL"][1]} pairs)' for L in Ls_], fontsize=12)
        ax.set_ylabel('loss picks the RULER winner (%)', fontsize=13); ax.tick_params(axis='y', labelsize=11)
        ax.legend(fontsize=12.5, frameon=False, loc='upper right', bbox_to_anchor=(1.0, 1.0), ncol=1); ax.grid(alpha=0.3, axis='y')
        ax.set_title('every significant pair, both models', fontsize=13.5, loc='left')
        fig.tight_layout(); fig.savefig(f'{FIG}/d1025_window_test.png', dpi=150); plt.close(fig)
    # ---- G. results board (replaces the 8-panel final_matrix_ruler.png on the slide): every model x length x budget, ours vs one
    # baseline per board; the cell holds BOTH absolute RULER values (ours bold, the baseline below), its colour the paired-CI verdict.
    # Same picks / s0 / sig as final_matrix_fig.py (token_why.py helpers), so the counts must equal final_matrix_fig.log
    Ls4 = (16384, 32768, 65536, 131072); BASE_ = NS['BASE']
    GRID = {(m, L): sorted({r['budget'] for g in glob.glob(f'{AT}/2610150100_{m}_{TAG}_t{L}_mckpfp16/archs.csv')[:1] for r in csv.DictReader(open(g))}, key=float)
            for m in MS for L in Ls4}
    def basepicks(m, L, pat):
        B = csvd(pat.format(m=m, L=L))
        if B:                                                  # grid budget above the space maximum: the arm's top-budget pick (as final_matrix_fig.py)
            for b in set(GRID[m, L]) - set(B):
                if float(b) > max(map(float, B)): B[b] = B[max(B, key=float)]
        return B
    VER = {}
    for m in MS:
        for L in Ls4:
            O = {} if (L == 131072 and m.startswith('Llama')) else picks(m, L, OURS)    # Llama 128K: our selection not run (grid fallback)
            Os = {b: s0(m, a, L) for b, a in O.items()}
            for nm, B in (('mckp', basepicks(m, L, BASE_[0][1])), ('prev', picks(m, L, PREV[m])), ('uni', basepicks(m, L, BASE_[1][1])),
                          ('joint', basepicks(m, L, BASE_[2][1]))):
                cell = {}
                for b in GRID[m, L]:
                    vb, vo = (s0(m, B[b], L) if B.get(b) else None), Os.get(b)
                    if vb and vo:
                        d, s = sig(vb, vo); cell[b] = (accf(vo), accf(vb), 'better' if s and d < 0 else 'worse' if s else 'tie')
                    else:
                        cell[b] = (accf(vo) if vo else None, accf(vb) if vb else None, None)
                VER[nm, m, L] = cell
                t = Counter(v for *_, v in cell.values() if v)
                if nm in ('mckp', 'prev') and t: print(f"board {short(m)} {L // 1024}K vs {nm}: {t['better']} better / {t['worse']} worse / {t['tie']} tie")
    RW = [(m, L) for m in MS for L in Ls4]; CV = {'better': ('#2a5fa8', 'white'), 'worse': ('#d4682a', 'white'), 'tie': ('#e4e3df', INK_)}
    yof = lambda r: r + (0.4 if r >= 4 else 0)
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.7))
    for ax, (nm, ttl) in zip(axes, (('mckp', 'ours vs MCKP-FP16'), ('prev', 'ours vs previous final (4-bit reference)'))):
        for r, (m, L) in enumerate(RW):
            y = yof(r); cell = VER[nm, m, L]; t = Counter(v for *_, v in cell.values() if v)
            for c, b in enumerate(GRID[m, L]):
                o, bv, v = cell[b]; fc, tc = CV[v] if v else ('white', MUT_)
                ax.add_patch(plt.Rectangle((c + 0.04, y + 0.04), 0.92, 0.92, fc=fc, ec=fc if v else '#cfcdc6', lw=0.8))
                ax.text(c + 0.5, y + 0.37, f'{o:.0f}' if o is not None else '-', ha='center', va='center', fontsize=12, fontweight='bold', color=tc)
                if bv is not None: ax.text(c + 0.5, y + 0.74, f'{bv:.0f}', ha='center', va='center', fontsize=9, color=tc)
            if t:
                for k, (key2, col) in enumerate((('better', '#2a5fa8'), ('tie', MUT_), ('worse', '#d4682a'))):
                    ax.text(10.5 + 0.75 * k, y + 0.5, str(t[key2]), ha='center', va='center', fontsize=12.5, fontweight='bold', color=col)
            else:
                ax.text(10.25, y + 0.5, 'ours: not run', va='center', fontsize=10.5, color=MUT_)
        for k, (lab, col) in enumerate((('win', '#2a5fa8'), ('tie', MUT_), ('loss', '#d4682a'))):
            ax.text(10.5 + 0.75 * k, -0.15, lab, ha='center', va='bottom', fontsize=10.5, color=col)
        ax.set_xlim(0, 12.3); ax.set_ylim(8.5, -0.6); ax.set_xticks([])
        ax.set_yticks([yof(r) + 0.5 for r in range(len(RW))]); ax.set_yticklabels([f"{short(m).split('-')[0]} {L // 1024}K" for m, L in RW], fontsize=12.5)
        ax.tick_params(axis='y', length=0)
        for s_ in ax.spines.values(): s_.set_visible(False)
        ax.set_title(ttl, fontsize=14, loc='left'); ax.text(5, 8.55, 'memory budget: lowest  ->  highest', ha='center', va='top', fontsize=12, color=INK_)
    from matplotlib.patches import Patch
    tal = {nm: Counter(v for (n_, *_), cell in VER.items() if n_ == nm for *_, v in cell.values() if v) for nm in ('uni', 'joint')}
    fig.legend([Patch(fc=CV[k][0]) for k in ('better', 'tie', 'worse')], ['ours better (paired 95% CI)', 'tie', 'baseline better'],
               fontsize=12, frameon=False, loc='lower left', ncol=3, bbox_to_anchor=(0.01, 0.03))
    fig.text(0.99, 0.045, 'cell: ours (bold) over the baseline, RULER seed 0 (%); - = not run yet', ha='right', fontsize=11.5, color=INK_)
    fig.text(0.99, 0.005, f"not shown: uniform (ours better at {tal['uni']['better']}, worse at {tal['uni']['worse']} of {sum(tal['uni'].values())} budgets), "
             f"joint NSGA-III without split ({tal['joint']['better']} / {tal['joint']['worse']} of {sum(tal['joint'].values())})", ha='right', fontsize=11.5, color=MUT_)
    print('board vs uniform / joint NSGA-III:', {k: dict(v) for k, v in tal.items()})
    fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(f'{FIG}/d1025_board.png', dpi=150); plt.close(fig)
    # ---- H. where our objective misranks (cpu_jobs/actquant_twin/objective_vs_ruler.log; the 16-panel objective_vs_ruler.png in two
    # panels): per budget, how often the objective picks the RULER winner among significant same-budget pairs, and in the pairs it gets
    # wrong, how often its favourite holds MORE of each part (each budget one point; the bar / cell = median over budgets)
    LOG = f'{TW_}/objective_vs_ruler.log'
    if os.path.exists(LOG):
        AG, PT = {}, {}; PP = [('attn', 'attention W'), ('mlp', 'MLP W'), ('keff', 'K cache'), ('veff', 'V cache')]
        for blk in open(LOG).read().split('=== ')[1:]:
            m = blk.split(':')[0]
            for Lk, seg in zip(re.findall(r'\n  (\d+)K\n', blk), re.split(r'\n  \d+K\n', blk)[1:]):
                for line in seg.splitlines():
                    g = re.match(r'\s+([\d.]+): (\d+) configs, (\d+) pairs, objective agrees (\d+)%', line)
                    if not g: continue
                    AG.setdefault((m, int(Lk)), []).append(int(g.group(4)))
                    for p, _ in PP:
                        q = re.search(rf' {p} (\d+)%', line)
                        if q: PT.setdefault((p, int(Lk)), []).append(int(q.group(1)))
        LL = sorted({L for _, L in AG}); fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.5), gridspec_kw=dict(width_ratios=[1, 1.05]))
        ax = axes[0]; rr = np.random.default_rng(0)
        for k, (m, col) in enumerate(zip(MS, (C_O, '#f2a541'))):
            for i, L in enumerate(LL):
                v = AG.get((m, L), [])
                if not v: continue
                xo = i + (k - 0.5) * 0.3; ax.scatter(xo + rr.uniform(-0.06, 0.06, len(v)), v, s=28, color=col, alpha=0.55, linewidths=0)
                ax.plot([xo - 0.12, xo + 0.12], [np.median(v)] * 2, color=col, lw=3.5, label=short(m) if i == 0 else None)
        ax.axhline(50, color=MUT_, ls=':', lw=1.2, label='coin flip')
        ax.set_xticks(range(len(LL))); ax.set_xticklabels([f'{L}K' for L in LL], fontsize=12.5); ax.set_ylim(0, 105); ax.tick_params(axis='y', labelsize=11)
        ax.set_ylabel('objective picks the RULER winner (%)', fontsize=13); ax.grid(alpha=0.3, axis='y'); ax.legend(fontsize=12, frameon=False, loc='lower left')
        ax.set_title('right less often at longer context\n(dot = one budget, bar = median)', fontsize=13.5, loc='left')
        ax = axes[1]; M_ = np.array([[np.median(PT[p, L]) if PT.get((p, L)) else np.nan for L in LL] for p, _ in PP])
        cm_ = matplotlib.colors.LinearSegmentedColormap.from_list('div', ['#d4682a', '#f1f0ec', '#2a5fa8'])
        ax.imshow(M_, cmap=cm_, vmin=0, vmax=100, aspect='auto')
        for r in range(M_.shape[0]):
            for c in range(M_.shape[1]):
                if np.isfinite(M_[r, c]): ax.text(c, r, f'{M_[r, c]:.0f}%', ha='center', va='center', fontsize=13, color='white' if abs(M_[r, c] - 50) > 25 else INK_)
        ax.set_xticks(range(len(LL))); ax.set_xticklabels([f'{L}K' for L in LL], fontsize=12.5); ax.set_yticks(range(len(PP))); ax.set_yticklabels([n for _, n in PP], fontsize=12.5)
        ax.set_title("when it is wrong, its pick holds MORE of ...\n(blue = over-buys, orange = under-buys)", fontsize=13.5, loc='left')
        print('misrank medians: agree', {f'{short(m)} {L}K': np.median(v) for (m, L), v in AG.items()}, '\nparts', dict(zip([p for p, _ in PP], M_.round(0).tolist())))
        fig.tight_layout(); fig.savefig(f'{FIG}/d1025_misrank.png', dpi=150); plt.close(fig)
    # ---- D. high scorers at equal memory, one budget per length (the best-populated one), both models
    PC = json.load(open(f'{TW_}/within_box_configs.json')); PARTS = [('attn', 'attention W'), ('mlp', 'MLP W'), ('keff', 'K eff.'), ('veff', 'V eff.')]
    fig, axes = plt.subplots(2, 4, figsize=(13.3, 6.6), sharey=True)
    for r_, m in enumerate(MS):
        for c, L in enumerate((16384, 32768, 65536, 131072)):
            ax = axes[r_, c]; cs = PC[m][str(L)]; bud = sorted(json.load(open(f'{TW_}/eval_t{L}_bo3_{PREV[m]}_sgrid.json'))[m]['budgets'], key=float)
            box = lambda B: sorted([q for q in cs if 0.97 * B <= q['mem'] <= 1.005 * B], key=lambda q: -q['acc'])
            b = max(bud, key=lambda b: len(box(float(b)))); bx = box(float(b)); k = len(bx) // 3
            if k < 2: ax.axis('off'); continue
            hi = [np.mean([q[p] for q in bx[:k]]) for p, _ in PARTS]; lo = [np.mean([q[p] for q in bx[-k:]]) for p, _ in PARTS]
            x = np.arange(len(PARTS)); ax.bar(x - 0.2, hi, 0.38, color=C_O, label='top third by RULER'); ax.bar(x + 0.2, lo, 0.38, color=C_M, alpha=0.75, label='bottom third')
            ax.set_xticks(x); ax.set_xticklabels([n for _, n in PARTS], fontsize=8.5); ax.grid(alpha=0.3, axis='y'); ax.tick_params(axis='y', labelsize=8)
            ax.set_title(f'{short(m)} {L // 1024}K, {float(b):.2f} GiB ({len(bx)} configs)', fontsize=9.5)
            ax.text(0.98, 0.97, f"RULER {np.mean([q['acc'] for q in bx[:k]]):.0f} vs {np.mean([q['acc'] for q in bx[-k:]]):.0f}", transform=ax.transAxes, ha='right', va='top', fontsize=8.5, color=INK_)
            ax.set_ylim(0, 4.5)
            if c == 0: ax.set_ylabel('bits (K / V: bits x kept share)', fontsize=9)
    h, l = axes[0, 0].get_legend_handles_labels(); fig.legend(h, l, fontsize=10, frameon=False, loc='upper center', ncol=2, bbox_to_anchor=(0.5, 0.945))
    fig.suptitle('Same memory, different spending (one budget per length): the top third keeps more attention bits up to 64K and more K at 16K-32K;\n'
                 'at 128K it holds more MLP and fewer K / V bits. An association across configs, not a controlled move', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(f'{FIG}/d1025_high_scorers.png', dpi=150); plt.close(fig)
    # ---- E. the transferred GP's candidate in our seed-1 choice (Llama 16K / 32K)
    CHJ = f'{TW_}/gpcand_choice.json'
    if os.path.exists(CHJ):
        CH = json.load(open(CHJ)); m = MS[0]; cells = [(int(t.split('|')[1]), b, v) for t, d in CH.items() if t.startswith(m) for b, v in d.items()]
        cells.sort(key=lambda t: (t[0], float(t[1])))
        fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.5), gridspec_kw=dict(width_ratios=[1.55, 1]))
        ax = axes[0]; x = np.arange(len(cells))
        ax.bar(x - 0.2, [v['s1_ours'] for *_, v in cells], 0.38, color=C_O, label='our pick')
        ax.bar(x + 0.2, [v['s1_g'] for *_, v in cells], 0.38, color='#f2a541', label="GP's candidate")
        for xi, (_, _, v) in zip(x, cells):
            g_ = v['chosen'] == 'g'; ax.plot(xi + (0.2 if g_ else -0.2), (v['s1_g'] if g_ else v['s1_ours']) + 4, marker='v', ms=9, color=INK_)
        ax.plot([], [], 'v', ms=9, color=INK_, ls='none', label='chosen')
        ax.set_xticks(x); ax.set_xticklabels([f"{float(b):.2f}" for L, b, _ in cells], fontsize=10.5, rotation=60); ax.set_ylim(0, 128)
        for L_ in sorted({L for L, *_ in cells}):
            xs_ = [i for i, (L, *_) in enumerate(cells) if L == L_]; ax.text(np.mean(xs_), -27, f'{L_ // 1024}K budgets (GiB)', ha='center', fontsize=12, color=INK_)
        ax.set_ylabel('RULER seed 1 (choice tasks, %)', fontsize=13); ax.legend(fontsize=12, frameon=False, loc='upper left', ncol=3); ax.set_yticks(range(0, 101, 20)); ax.grid(alpha=0.3, axis='y')
        ax.tick_params(axis='y', labelsize=11)
        ng = sum(v['chosen'] == 'g' for *_, v in cells)
        mx = max([v['s1_g'] - v['s1_ours'] for *_, v in cells if v['chosen'] == 'g'] or [0])
        ax.set_title(f"{short(m)}: GP's candidate chosen at {ng} of {len(cells)} budgets (each by <= {mx:.1f})", fontsize=13.5, loc='left')
        # per task at the budget with the largest loss of g
        L, b, v = min(cells, key=lambda t: t[2]['s1_g'] - t[2]['s1_ours'])
        D = glob.glob(f'{AT}/2610280700_{m}_{TAG}_t{L}_gpcand'); ax = axes[1]
        if D:
            g = next((r['arch_json'] for r in csv.DictReader(open(f'{D[0]}/archs.csv')) if r['kind'] == 'gpcand' and r['budget'] == b), None)
            sg, so = s1(m, g, L), s1(m, picks(m, L, OURS)[b], L)
            if sg and so:
                T = sorted({t for t, _ in sg} & {t for t, _ in so}); yy = np.arange(len(T))
                ax.barh(yy - 0.2, [100 * np.mean([so[k] for k in so if k[0] == t]) for t in T], 0.38, color=C_O, label='our pick')
                ax.barh(yy + 0.2, [100 * np.mean([sg[k] for k in sg if k[0] == t]) for t in T], 0.38, color='#f2a541', label="GP's candidate")
                ax.set_yticks(yy); ax.set_yticklabels([t.replace('niah_', '').replace('ruler_', '') for t in T], fontsize=12); ax.invert_yaxis(); ax.set_xlim(0, 105)
                ax.set_xlabel('RULER seed 1 per task (%)', fontsize=13); ax.grid(alpha=0.3, axis='x'); ax.tick_params(axis='x', labelsize=11)
                ga, gk_ = json.loads(g), json.loads(picks(m, L, OURS)[b])
                ef = lambda a, t: np.mean([q[0] * (128 - p) / 128 for q, p in zip(a['q'][t], a['p'][t])])
                aw = lambda a: np.mean([np.mean(a['q']['w'][n]) for n in a['q']['w'] if 'self_attn' in n])
                ax.set_title(f"{L // 1024}K {float(b):.2f} GiB, attention / K bits:\nours {aw(gk_):.2f} / {ef(gk_, 'k'):.2f}, GP {aw(ga):.2f} / {ef(ga, 'k'):.2f}",
                             fontsize=13.5, loc='left')
        fig.tight_layout(); fig.savefig(f'{FIG}/d1025_gpcand.png', dpi=150); plt.close(fig)
    # ---- F. other benchmarks at three budgets (fm3): previous final vs MCKP-FP16 vs uniform
    def exb(D, sub, idx, kind_):
        out = {}
        pat = f'{D}/{sub}/longbench_e_{idx}/pred_e/*.jsonl' if kind_ == 'lbe' else f'{D}/{sub}/helmet_{idx}_len16384/*.jsonl'
        for f in glob.glob(pat):
            for x in map(json.loads, open(f)):
                if 'score' in x: out[(x.get('dataset', x.get('task')), x.get('_id', x.get('id', x.get('i'))))] = 100 * float(x['score'])
        return out
    def macro(v):
        T = {}
        for (t, _), s_ in v.items(): T.setdefault(t, []).append(s_)
        return np.mean([np.mean(s_) for s_ in T.values()])
    def msig(v, b):
        T = sorted({t for t, _ in v} & {t for t, _ in b}); per = [np.array([v[k] - b[k] for k in v if k[0] == t and k in b]) for t in T]; per = [d for d in per if len(d)]
        rr = np.random.default_rng(0); B = [np.mean([d[rr.integers(len(d), size=len(d))].mean() for d in per]) for _ in range(1000)]
        lo, hi = np.percentile(B, [2.5, 97.5]); return lo > 0 or hi < 0
    FD = sorted(glob.glob(f'{AT}/2610240200_*_fm3'))
    if FD:
        fig, axes = plt.subplots(2, 2, figsize=(13.3, 6.4))
        for r_, D in enumerate(FD[:2]):
            m = next(mm for mm in MS if mm in D); rws = list(csv.DictReader(open(f'{D}/archs.csv')))
            for c, (kd, sub, nm) in enumerate((('lbe', 'm_rot_a100_lbe', 'LongBench-E'), ('hel', 'm_rot_a100_helmet16k', 'HELMET@16K'))):
                ax = axes[r_, c]; byb = {}
                for r in rws:
                    srci = rws[int(r['dup_of'])]['idx'] if r['dup_of'] else r['idx']; byb.setdefault(r['budget'], {})[r['kind']] = exb(D, sub, srci, kd)
                bs = sorted(byb, key=float); x = np.arange(len(bs))
                for j, (k, lab, col) in enumerate((('ours', 'previous final (ours, 4-bit reference)', C_P), ('mckpfp16', 'MCKP-FP16', C_M), ('uniform', 'uniform', C_U))):
                    vals = [macro(byb[b][k]) if byb[b].get(k) else np.nan for b in bs]; ax.bar(x + (j - 1) * 0.27, vals, 0.25, color=col, label=lab)
                    for xi, b, vv in zip(x, bs, vals):
                        if not np.isfinite(vv): continue
                        st = '*' if k != 'ours' and byb[b].get('ours') and msig(byb[b][k], byb[b]['ours']) else ''
                        ax.text(xi + (j - 1) * 0.27, vv + 1, f'{vv:.0f}{st}', ha='center', fontsize=8)
                ax.set_xticks(x); ax.set_xticklabels([f'{float(b):.2f} GiB' for b in bs], fontsize=9); ax.grid(alpha=0.3, axis='y'); ax.set_ylim(0, 85)
                ax.set_title(f'{short(m)}: {nm} (macro over tasks)', fontsize=10.5)
        h, l = axes[0, 0].get_legend_handles_labels(); fig.legend(h, l, fontsize=10, frameon=False, loc='upper center', ncol=3, bbox_to_anchor=(0.5, 0.97))
        fig.text(0.5, 0.01, '* = paired 95% CI vs the previous final excludes 0. The FP16-reference picks (our method now) are queued on these benchmarks.',
                 ha='center', fontsize=9, color=MUT_)
        fig.tight_layout(rect=(0, 0.03, 1, 0.92)); fig.savefig(f'{FIG}/d1025_other_bench.png', dpi=150); plt.close(fig)
def _figs_1031():
    """Deck SJ/ppt/261025, 10-31 update (user: "update the ppt file with recent progress compactly easily intuitively"): the
    10-29 .. 10-31 results of PROJECT.md section 6 (rows 'DEPTH DOE', 'KNAPSACK NOT DOMINATED'), slide size as _figs_1025, absolute
    values side by side, recomputed from the judges' inputs. The corrected results board is d1025_board.png (VIZ_ONLY=d1025):
    token_why.py picks() no longer puts the previous final's 4-bit grid pick into ours (10-30 16:03).
      d1031_doe.png         16K: every equal-memory move around our pick (depth DOE + ISO rows) vs the pick, RTX3090 seed 0
      d1031_swap.png        Llama 16K: knapsack config X vs X with our stage-1 attention part, on smargin / JSD / RULER
      d1031_widen.png       why: smargin's widening rebate (expected loss vs the bias of the top-2 gap) + stage-1 attention sets by bits
      d1031_indiff.png      Llama 64K: MCKP-FP16 vs our final on RULER and on the 4K objective (16 documents)
      d1031_loss_parts.png  share of the 4K objective that is K / V-cache error + each path's per-step price vs length (FP16 model)
      d1031_attn_moves.png  Llama 64K: our final, MCKP-FP16 and every attention / cache move tried, absolute RULER
      d1031_failure_map.png which part protects which answer: failure types that flip in the retrieval-layer moves + real answers"""
    from collections import Counter
    from scipy.stats import norm
    TW_ = '/home1/leesangjun/cpu_jobs/actquant_twin'; sys.argv = ['x']; sys.path.insert(0, TW_); sys.path.insert(0, os.path.join(REPO, 'tests'))
    from labset import ruler_per_ex                                      # noqa: E402
    from ruler_failure_analysis import classify                          # noqa: E402
    from utils.func import get_net_info                                  # noqa: E402
    os.chdir(REPO)
    NS = dict(json=json, glob=glob, csv=csv, os=os, re=re, np=np, Counter=Counter, classify=classify, ruler_per_ex=ruler_per_ex)
    src = open(f'{TW_}/token_why.py').read().replace("os.path.dirname(os.path.abspath(__file__))", repr(TW_))
    exec(src[src.index('AT = '):src.index("K = ['near-miss'")], NS)
    s0, picks, sig, kind, TAG, OURS = (NS[k] for k in ('s0', 'picks', 'sig', 'kind', 'TAG', 'OURS'))
    INK_, MUT_, C_O, C_M, C_V = '#222222', '#6b6a65', '#1f3f7a', '#d4682a', '#7a3e9d'
    accf = lambda p: 100 * np.mean(list(p.values())); short = lambda m: MODELS[m]['short'].split('-')[0]; MS = list(NS['PREV']); LM = MS[0]
    csvd = lambda pat: {r['budget']: r['arch_json'] for g in glob.glob(f'{AT}/{pat}/archs.csv')[:1] for r in csv.DictReader(open(g))}
    jl = lambda f: json.load(open(f'{TW_}/{f}'))
    def spines(ax):
        for s_ in ('top', 'right'): ax.spines[s_].set_visible(False)
    # ---- 1. is our pick a local optimum at 16K? every depth-DOE / ISO row vs its anchor (= our pick), RTX3090 seed 0, paired per
    # example (the layout of depth_doe_eval.py DOE_MEAS=rtx3090 DOE_ISO=1)
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.4)); rr = np.random.default_rng(0)
    for ax, m in zip(axes, MS):
        L = 16384; D = f'{AT}/2610290500_{m}_{TAG}_t{L}_depthdoe'; DA = f'{AT}/2610291425_{m}_{TAG}_t{L}_doeanchor'; DI = f'{AT}/2610292040_{m}_{TAG}_t{L}_isodoe'
        B = json.load(open(f'{D}/design.json'))['budgets']
        anc = {r['budget']: ruler_per_ex(DA, 'm_rot_rtx3090', r['idx'], L, 0) for r in csv.DictReader(open(f'{DA}/archs.csv'))}
        cnt = Counter()
        for Dx, mk, col, lab in ((D, 'o', C_M, 'one-step moves (depth DOE)'), (DI, 'D', C_V, 'moves the objective calls equal (ISO)')):
            xs, ys = [], []
            for r in csv.DictReader(open(f'{Dx}/archs.csv')):
                v, a = ruler_per_ex(Dx, 'm_rot_rtx3090', r['idx'], L, 0), anc.get(r['budget'])
                if not (v and a): continue
                d, s = sig(v, a); cnt['n'] += 1; cnt['better'] += int(s and d > 0); cnt['worse'] += int(s and d < 0)
                xs.append(B.index(r['budget']) + rr.uniform(-0.22, 0.22)); ys.append(accf(v))
            ax.scatter(xs, ys, s=30 if mk == 'o' else 26, marker=mk, color=col, alpha=0.55, linewidths=0, zorder=2, label=lab)
        for i, b in enumerate(B):
            if anc.get(b): ax.plot([i - 0.38, i + 0.38], [accf(anc[b])] * 2, color=C_O, lw=4, solid_capstyle='butt', zorder=3, label='our pick' if i == 0 else None)
        ax.set_xticks(range(len(B))); ax.set_xticklabels([f'{float(b):.2f}' for b in B], fontsize=11, rotation=45); ax.set_ylim(-3, 103)
        ax.set_xlabel('memory budget at 16K (GiB)', fontsize=13); ax.tick_params(axis='y', labelsize=11); ax.grid(alpha=0.3, axis='y'); spines(ax)
        ax.set_title(f"{short(m)}: {cnt['better']} of {cnt['n']} moves beat our pick, {cnt['worse']} lose", fontsize=14, loc='left')
        print(f'doe {short(m)} 16K:', dict(cnt))
    axes[0].set_ylabel('RULER@16K seed 0 (%)', fontsize=13)
    h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, fontsize=12.5, frameon=False, loc='upper center', ncol=3)
    fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig(f'{FIG}/d1031_doe.png', dpi=150); plt.close(fig)
    # ---- 2. the knapsack swap (mckp_swap_judge.py / swap_interaction_judge.py / swap_ruler_judge.py): X = the MCKP-FP16 config, X with
    # our stage-1 attention member; smargin / JSD on the stage-2 documents (A5000, same job), RULER@16K seed 0 (A5000, paired)
    D = f'{AT}/2610301800_{LM}_mckpswap'; IX = {(int(r['L']), r['budget'], r['kind']): int(r['u']) for r in csv.DictReader(open(f'{D}/index.csv'))}
    def lossv(sub, lf):
        V = {}
        for f in glob.glob(f'{D}/{sub}/{lf}_shard*.jsonl'):
            for x in map(json.loads, open(f)): V[int(x['u'])] = x['new']
        return V
    LV = {'smargin': lossv('proxy_reg', 'smargin'), 'JSD': lossv('proxy_jsd', 'jsd')}
    DR = f'{AT}/2610302030_{LM}_{TAG}_t16384_swapruler'; RR = list(csv.DictReader(open(f'{DR}/archs.csv')))
    RU = {(r['budget'], r['kind']): ruler_per_ex(DR, 'm_rot_a5000', r['idx'], 16384, 0) for r in RR}; B16 = sorted({r['budget'] for r in RR}, key=float)
    AR = (('mckp', 'knapsack config X (MCKP-FP16)', C_M, 'o'), ('swap_attn', 'X with OUR stage-1 attention part', C_O, 's'))
    fig = plt.figure(figsize=(12.8, 5.3)); gs = fig.add_gridspec(4, 3, wspace=0.36, hspace=0.12); x = np.arange(len(B16)); w_ = 0.38
    for c, nm in enumerate(('smargin', 'JSD')):
        ax = fig.add_subplot(gs[:, c]); V = LV[nm]                      # log axis: the lowest budget's loss is 3-15x the others'
        for j, (k, lab, col, mk) in enumerate(AR):
            ax.scatter(x + (j - 0.5) * 0.3, [V.get(IX[16384, b, k], np.nan) for b in B16], s=70, marker=mk, color=col, zorder=3, label=lab)
        for i, b in enumerate(B16): ax.plot([i - 0.15, i + 0.15], [V[IX[16384, b, 'mckp']], V[IX[16384, b, 'swap_attn']]], color=MUT_, lw=1, zorder=2)
        md = np.median([100 * np.log(V[IX[16384, b, 'swap_attn']] / V[IX[16384, b, 'mckp']]) for b in B16])
        ax.set_title(f"{'stage-2 objective (smargin)' if nm == 'smargin' else 'JSD to the FP16 model'}\nour attention: {md:+.1f}% (median)",
                     fontsize=13.5, loc='left', color=MUT_ if abs(md) < 1 else C_M)
        ax.set_yscale('log'); ax.set_xlim(-0.6, len(B16) - 0.4)
        for fm, keep in ((ax.yaxis.set_major_formatter, '125'), (ax.yaxis.set_minor_formatter, '235')):   # plain numbers on the log axis
            fm(matplotlib.ticker.FuncFormatter(lambda v, _, keep=keep: f'{v:g}' if f'{v:.0e}'[0] in keep else ''))
        ax.set_xticks(x); ax.set_xticklabels([f'{float(b):.2f}' for b in B16], fontsize=10.5, rotation=45); ax.tick_params(axis='y', labelsize=10.5)
        ax.set_ylabel('lower = better (log)', fontsize=12); ax.grid(alpha=0.3, axis='y', which='both'); spines(ax)
    # RULER: the lowest budget sits ~55 points below the rest -> a broken axis (lower part for it), both parts linear
    vals = {(b, k): accf(RU[b, k]) for b in B16 for k, *_ in AR if RU.get((b, k))}
    lo_b = [b for b in B16 if vals.get((b, 'mckp'), 100) < 60]; hi_vals = [v for (b, _), v in vals.items() if b not in lo_b]
    axt, axb = fig.add_subplot(gs[:3, 2]), fig.add_subplot(gs[3, 2]); nlow = 0
    for ax_, sel in ((axt, lambda b: b not in lo_b), (axb, lambda b: b in lo_b)):
        for j, (k, lab, col, mk) in enumerate(AR):
            ax_.scatter([i + (j - 0.5) * 0.3 for i, b in enumerate(B16) if sel(b)], [vals[b, k] for b in B16 if sel(b)], s=70, marker=mk, color=col, zorder=3)
        for i, b in enumerate(B16):
            if not sel(b) or (b, 'swap_attn') not in vals: continue
            ax_.plot([i - 0.15, i + 0.15], [vals[b, 'mckp'], vals[b, 'swap_attn']], color=MUT_, lw=1, zorder=2)
            d, s = sig(RU[b, 'swap_attn'], RU[b, 'mckp']); nlow += int(d < 0)
            if s: ax_.text(i + 0.15, vals[b, 'swap_attn'] - (0.9 if ax_ is axt else 2.2), '*', ha='center', fontsize=16, color=C_O)
        ax_.set_xlim(-0.6, len(B16) - 0.4); ax_.grid(alpha=0.3, axis='y'); ax_.tick_params(axis='y', labelsize=10.5)
    axt.set_ylim(min(hi_vals) - 1.5, max(hi_vals) + 1); axt.set_xticks([]); axt.spines['bottom'].set_visible(False)
    if lo_b: axb.set_ylim(min(vals[b, k] for b in lo_b for k, *_ in AR) - 3, max(vals[b, k] for b in lo_b for k, *_ in AR) + 2)
    axb.spines['top'].set_visible(False); axb.set_xticks(x); axb.set_xticklabels([f'{float(b):.2f}' for b in B16], fontsize=10.5, rotation=45)
    for s_ in ('right',): axt.spines[s_].set_visible(False); axb.spines[s_].set_visible(False)
    axt.set_title(f'RULER@16K seed 0 (%)\nours lower at {nlow} of {len(B16)} budgets', fontsize=13.5, loc='left', color=C_M)
    axt.set_ylabel('higher = better', fontsize=12)
    fig.text(0.5, 0.005, 'memory budget at 16K (GiB), Llama;   * = paired 95% CI excludes 0', ha='center', fontsize=12, color=INK_)
    h, l = fig.axes[0].get_legend_handles_labels(); fig.legend(h, l, fontsize=12.5, frameon=False, loc='upper center', ncol=2)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.8, bottom=0.17); fig.savefig(f'{FIG}/d1031_swap.png', dpi=150); plt.close(fig)
    # ---- 3. why: smargin per token = relu(-D) + 0.25 relu(D), D = student top-1/top-2 log-gap minus the teacher's (s1_widen_mk.py
    # theory); for D ~ N(mu, 1) its expectation falls until P(D < 0) = 0.2 (mu* = 0.84), JSD (~ mu^2 + var) is lowest at mu = 0.
    # Right: the stage-1 attention SETS stage 2 composes from (smargin set vs the JSD set of 10-31, same size), members by W bits
    mu = np.linspace(-1.5, 2.5, 401)
    esm = lambda u: (norm.pdf(u) - u * norm.cdf(-u)) + 0.25 * (norm.pdf(u) + u * norm.cdf(u))
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.4), gridspec_kw=dict(width_ratios=[1, 1.1]))
    ax = axes[0]; ax.axvspan(0, 2.5, color='#eef3fa', zorder=0)
    ax.plot(mu, esm(mu) / esm(0), color=C_M, lw=3, label='smargin (our objective)'); ax.plot(mu, 1 + mu ** 2, color=C_O, lw=3, label='JSD')
    us = norm.ppf(0.8); ax.plot([us], [esm(us) / esm(0)], 'o', color=C_M, ms=10); ax.plot([0], [1], 'o', color=C_O, ms=10)
    ax.text(-0.95, 0.36, f'smargin is lowest when the quantized model\nis MORE confident than FP16 (mean {us:.2f})', fontsize=12, color=C_M)
    W1 = jl('s1_widen_judge.json')['cells']['Llama attn']['share_D_neg']
    ax.text(1.58, 2.35, f"tokens that narrow,\nLlama attention\n(held-out docs):\nrandom {100 * W1['doe']['H']:.0f}%\nsearch's best {100 * W1['best']['H']:.0f}%\nsmargin optimum 20%",
            fontsize=11.5, color=INK_, va='top')
    ax.text(2.05, 3.0, 'widening', fontsize=12.5, color=MUT_, ha='center'); ax.set_ylim(0.3, 3.2); ax.set_xlim(-1, 2.5)
    ax.set_xlabel('mean change of the top-1 vs top-2 log-gap\nagainst the FP16 model (units of its spread)', fontsize=12.5)
    ax.set_ylabel('expected loss per token (no change = 1)', fontsize=12.5); ax.legend(fontsize=12.5, frameon=False, loc='upper left'); ax.grid(alpha=0.3); spines(ax)
    ax.tick_params(labelsize=11); ax.set_title('the loss pays a config for widening the gap', fontsize=13.5, loc='left')
    ax = axes[1]; cfg = json.load(open('config/llama.json'))[LM]; GS = {'w': 128, 'k': 128, 'v': 128}; bins = np.arange(3.0, 4.36, 0.1)
    bits = lambda a: get_net_info(a, cfg, GS, n_token=0, residual_length=128, attn_sink=8)['attn_wbits']
    for f, col, lab in ((f'{AT}/rescored/2610230100_{LM}_attn_gbg16abs/iter_0.stats', C_M, 'smargin (stage 2 so far)'),
                        (f'{AT}/rescored/2610310000_{LM}_attn_gjsd/iter_0.stats', C_O, 'JSD (adopted 10-30, stage 2 running)')):
        A = json.load(open(f))['archive']; c = np.array([bits(e[0]) for e in A]); n39 = int((c >= 3.9).sum())
        ax.hist(c, bins=bins, histtype='step', lw=3, color=col, label=f'{lab}:\n{n39} of {len(A)} members at >= 3.9 bits')
    ax.axvline(3.9, color=MUT_, ls=':', lw=1.2); ax.set_xlabel('attention weight bits of the member (incl. scales)', fontsize=12.5)
    ax.set_ylabel('members of the stage-1 attention set', fontsize=12.5); ax.legend(fontsize=11.5, frameon=False, loc='upper right'); ax.grid(alpha=0.3); spines(ax)
    ax.tick_params(labelsize=11); ax.set_title('Llama stage-1 attention set, from 3 bits up', fontsize=13.5, loc='left')
    fig.tight_layout(); fig.savefig(f'{FIG}/d1031_widen.png', dpi=150); plt.close(fig)
    # ---- 4. Llama 64K: MCKP-FP16 vs our final (base_indiff.py: the guard's 4K objective per document, A5000; RULER seed 0 A100)
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.3)); L = 65536; BI = jl('base_indiff_judge.json')
    Dm = f'{AT}/2610311300_{LM}_baseindiff'; M_ = [e for e in json.load(open(f'{Dm}/map.json')) if e['L'] == L]; A = json.load(open(f'{Dm}/cand.stats'))['archive']
    OD = {}
    for f in glob.glob(f'{Dm}/proxy_reg_a5000/smargin_shard*.jsonl'):
        for x_ in map(json.loads, open(f)): OD[x_['u']] = np.array(x_['per_doc'])
    M_.sort(key=lambda e: float(e['budget'])); bx = [float(e['budget']) for e in M_]; nw = nfl = 0
    for k, lab, col, mk in (('final', 'ours (final)', C_O, 's'), ('mckp', 'MCKP-FP16', C_M, 'o')):
        R0 = [s0(LM, A[e[k]][0], L) for e in M_]; axes[0].plot(bx, [accf(r) if r else np.nan for r in R0], '-' + mk, color=col, lw=2.6, ms=8, label=lab)
        mo = [OD[e[k]].mean() for e in M_]; r_ = np.random.default_rng(0)
        ci = np.array([np.percentile([OD[e[k]][r_.integers(16, size=16)].mean() for _ in range(2000)], [2.5, 97.5]) for e in M_])
        axes[1].fill_between(bx, ci[:, 0], ci[:, 1], color=col, alpha=0.18, lw=0); axes[1].plot(bx, mo, '-' + mk, color=col, lw=2.6, ms=8, label=lab)
    for e in M_:
        v = BI[f"Llama {L // 1024}K {e['budget']}"]
        if v['s0_sig']:                                                  # * above the significantly better arm
            nw += int(v['s0'] > 0); nfl += int(v['s0'] > 0 and v['flag']); k = 'mckp' if v['s0'] > 0 else 'final'
            axes[0].text(float(e['budget']), accf(s0(LM, A[e[k]][0], L)) + 1.2, '*', ha='center', fontsize=17, color=C_M if k == 'mckp' else C_O)
    axes[0].set_ylabel('RULER@64K seed 0 (%)', fontsize=13); axes[1].set_ylabel('4K objective (16 documents, lower = better)', fontsize=13)
    axes[0].set_title(f'RULER: MCKP-FP16 better at {nw} of {len(M_)} budgets', fontsize=14, loc='left')
    axes[1].set_title(f'our objective: no difference at {nw - nfl} of those {nw}\n(band = 95% CI over documents)', fontsize=14, loc='left')
    for ax in axes:
        ax.set_xlabel('memory budget at 64K (GiB), Llama', fontsize=13); ax.grid(alpha=0.3); ax.tick_params(labelsize=11); spines(ax); ax.legend(fontsize=12.5, frameon=False)
    fig.tight_layout(); fig.savefig(f'{FIG}/d1031_indiff.png', dpi=150); plt.close(fig)
    print(f'indiff Llama 64K: {nw} MCKP wins, {nfl} flagged')
    # ---- 5. what the 4K objective sees (kshare.py: the objective with the K / V-cache quantization residual removed) and each path's
    # per-step output-error price vs length on the FP16 model (cache_avg / kcache_avg / wpath judges 4K -> 16K, range_judge 16K -> 64K)
    KS, RJ = jl('kshare_judge.json'), jl('range_judge.json'); PATH = (('V', 'V cache (per-token error)', C_V, jl('cache_avg_judge.json')),
                                                                       ('K', 'K cache (per-token error)', C_M, jl('kcache_avg_judge_rho_s0.3.json')),
                                                                       ('W', 'key weights (same error on every token)', C_O, jl('wpath_judge_esys_s0.3.json')))
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.2), gridspec_kw=dict(width_ratios=[1, 1.05]))
    ax = axes[0]
    for i, m in enumerate(MS):
        kv = -KS[m]['kv0']['median']; ax.barh(i, 100 - kv, color=C_O, height=0.55, label='weights (and the rest)' if i == 0 else None)
        ax.barh(i, kv, left=100 - kv, color=C_M, height=0.55, label='K + V cache error' if i == 0 else None)
        ax.text(50 - kv / 2, i, f'{100 - kv:.0f}%', ha='center', va='center', fontsize=14, color='white', fontweight='bold')
        ax.text(101, i, f"{kv:.1f}%\n(K {-KS[m]['k0']['median']:.1f}, V {-KS[m]['v0']['median']:.1f})", va='center', fontsize=12, color=C_M)
    ax.set_yticks(range(len(MS))); ax.set_yticklabels([short(m) for m in MS], fontsize=13); ax.invert_yaxis(); ax.set_xlim(0, 128); ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel('share of the 4K objective (median over configs)', fontsize=12.5); ax.tick_params(axis='x', labelsize=11); spines(ax)
    ax.legend(fontsize=12, frameon=False, loc='upper center', bbox_to_anchor=(0.45, -0.17), ncol=2); ax.set_title('the objective is mostly weight error', fontsize=14, loc='left')
    ax = axes[1]; Lx = [4, 16, 64]; G64 = {}
    for p, lab, col, J4 in PATH:
        g16 = np.exp(J4['16384']['median']); g64 = G64[p] = g16 * np.exp(RJ[p]['delta_16_64'])
        ax.plot(Lx, [1, g16, g64], '-o', color=col, lw=3, ms=9, label=lab)
    for p, lab, col, J4 in PATH:                                       # value labels at 64K, pushed apart when two paths end close
        nb = [q for q in G64 if q != p and abs(G64[q] - G64[p]) < 0.03]
        ax.text(70, G64[p] + (0.018 * np.sign(G64[p] - G64[nb[0]]) if nb else 0), f'x{G64[p]:.2f}', va='center', fontsize=12.5, color=col)
    ax.axhline(1, color=MUT_, ls=':', lw=1); ax.set_xscale('log', base=2); ax.set_xticks(Lx); ax.set_xticklabels([f'{v}K' for v in Lx], fontsize=12); ax.set_xlim(3.4, 100)
    ax.set_ylim(0.6, 1.15); ax.set_xlabel('context length', fontsize=12.5); ax.set_ylabel('output error per step, relative to 4K', fontsize=12.5)
    ax.tick_params(axis='y', labelsize=11); ax.grid(alpha=0.3); spines(ax); ax.legend(fontsize=12, frameon=False, loc='lower left')
    ax.set_title('V-cache error fades with length (both models)', fontsize=14, loc='left')
    fig.tight_layout(); fig.savefig(f'{FIG}/d1031_loss_parts.png', dpi=150); plt.close(fig)
    # ---- 6. Llama 64K: every attention / cache move tried (10-30 .. 10-31) drawn as our final + its paired seed-0 change from its judge
    GR = sorted({r['budget'] for g in glob.glob(f'{AT}/2610150100_{LM}_{TAG}_t{L}_mckpfp16/archs.csv')[:1] for r in csv.DictReader(open(g))}, key=float)
    O, MK = picks(LM, L, OURS), csvd(f'2610150100_{LM}_{TAG}_t{L}_mckpfp16'); fo = {b: accf(s0(LM, O[b], L)) for b in GR if O.get(b) and s0(LM, O[b], L)}
    QK, WK = jl('qk_dom_judge.json')[f'{LM} {L}'], jl('wkv4_judge.json')
    MV = [('W_q / W_k moved to the retrieval layers', 'v', '#2a9d8f', {b: v['rh_fwd_64'] for b, v in jl('rhead_move_judge_wqk.json')['per_budget'].items()}),
          ('K cache moved to the retrieval layers', '^', C_V, {b: v['rh_fwd_64'] for b, v in jl('rhead_move_judge.json')['per_budget'].items()}),
          ('more W_q / W_k at equal objective', 'D', '#e9b33c', {b: (v['d'], v['sig']) for b, v in QK.items() if v and v.get('chosen') == 'cand'}),
          ('W_k / W_v raised to 4 bits', 'P', '#8a8a8a', {k.split()[1]: (v['s0'], v['s0_sig']) for k, v in WK.items() if k.startswith('Llama')})]
    fig, ax = plt.subplots(figsize=(12.8, 5.4)); xb = [float(b) for b in GR]
    ax.plot([float(b) for b in GR if b in fo], [fo[b] for b in GR if b in fo], '-s', color=C_O, lw=3, ms=9, label='ours (final)', zorder=3)
    ax.plot(xb, [accf(s0(LM, MK[b], L)) if s0(LM, MK.get(b), L) else np.nan for b in GR], '-o', color=C_M, lw=3, ms=9, label='MCKP-FP16', zorder=3)
    nwin = Counter()
    for j, (lab, mk, col, dd) in enumerate(MV):
        pts = [(float(b), fo[b] + d, s, d) for b, (d, s) in dd.items() if b in fo and d is not None]
        ax.scatter([p[0] + (j - 1.5) * 0.035 for p in pts], [p[1] for p in pts], s=110, marker=mk, color=col, edgecolors=col, zorder=4, label=lab)
        for x_, y_, s, _ in pts:
            if s: ax.text(x_ + (j - 1.5) * 0.035, y_ + 1.1, '*', ha='center', fontsize=15, color=col)
        nwin[lab] = (sum(bool(s) and d > 0 for *_, s, d in pts), sum(bool(s) and d < 0 for *_, s, d in pts), len(pts))
    ax.set_xlabel('memory budget at 64K (GiB), Llama', fontsize=13); ax.set_ylabel('RULER@64K seed 0 (%)', fontsize=13); ax.tick_params(labelsize=11.5)
    ax.grid(alpha=0.3); spines(ax); ax.legend(fontsize=11.5, frameon=False, loc='lower right', ncol=2)
    ax.set_title('moves drawn as our final + their paired change (* = paired 95% CI excludes 0)', fontsize=12.5, loc='left', color=MUT_)
    print('attn moves (significant gains, n):', dict(nwin))
    fig.tight_layout(); fig.savefig(f'{FIG}/d1031_attn_moves.png', dpi=150); plt.close(fig)
    # ---- 7. which part protects which answer (rhead_move.py pools): our pick's per-layer states of one part sorted so the layers with
    # the most FP16 retrieval mass get the most precise ones (FWD) or the least (REV), same memory; examples that flip between them
    def exrows(Dx, sub, i, L):
        R = {}
        for f in glob.glob(f'{Dx}/{sub}*/ruler_{i}_len{L}_s50/per_example_s0.jsonl'):
            for x_ in map(json.loads, open(f)): R[(x_['task'], x_['sample_index'])] = x_
        return R if len(R) == 650 else None
    KK = [('wrong', ('wrong',), 'wrong item'), ('partial', ('partial',), 'list partly right'), ('near-miss', ('near-miss',), 'right needle, copy slip')]
    PO = [('K cache', '', 65536, 'm_rot_a100'), ('W_q / W_k weights', 'w', 65536, 'm_rot_a100'), ('V cache', 'v', 16384, 'm_rot_a5000')]
    fig = plt.figure(figsize=(12.8, 5.2)); gs = fig.add_gridspec(2, 3, height_ratios=[1, 0.62], hspace=0.45, wspace=0.12)
    for c, (nm, sfx, L_, sub) in enumerate(PO):
        Dx = f'{AT}/2610301600_{LM}_{TAG}_t65536_rhmove{sfx}'; RW_ = list(csv.DictReader(open(f'{Dx}/archs.csv'))); F = {k: [0, 0] for k, *_ in KK}; EX = {}
        for b in sorted({r['budget'] for r in RW_}, key=float):
            fw, rv = (next(r['idx'] for r in RW_ if r['budget'] == b and r['move'] == mv) for mv in ('rh_fwd', 'rh_rev'))
            Rf, Rr = exrows(Dx, sub, fw, L_), exrows(Dx, sub, rv, L_)
            if not (Rf and Rr): continue
            for k_ in sorted(set(Rf) & set(Rr)):
                sf, sr = float(Rf[k_]['score']), float(Rr[k_]['score'])
                for j, (lo, hi_) in enumerate(((Rr, sf), (Rf, sr))):         # j 0: fails only with the least precise states at the retrieval layers
                    if float(lo[k_]['score']) < 1 and hi_ >= 1:
                        kd = kind(lo[k_])
                        if kd in F: F[kd][j] += 1; EX.setdefault((kd, j), []).append((k_, lo[k_], (Rf if j == 0 else Rr)[k_]))
        ax = fig.add_subplot(gs[0, c]); yy = np.arange(len(KK))
        ax.barh(yy - 0.2, [F[k][0] for k, *_ in KK], 0.38, color=C_M, label='retrieval layers get the LEAST precise states')
        ax.barh(yy + 0.2, [F[k][1] for k, *_ in KK], 0.38, color=C_O, label='retrieval layers get the MOST precise states')
        for i, (k, *_) in enumerate(KK):
            for j in (0, 1): ax.text(F[k][j] + 1.5, i + (j - 0.5) * 0.4, str(F[k][j]), va='center', fontsize=11.5, color=C_M if j == 0 else C_O)
        ax.set_yticks(yy); ax.set_yticklabels([n for *_, n in KK] if c == 0 else [], fontsize=12.5); ax.invert_yaxis(); spines(ax)
        ax.set_xlim(0, max(max(v) for v in F.values()) * 1.25 + 3); ax.tick_params(axis='x', labelsize=10.5)
        ax.set_title(f'{nm} ({L_ // 1024}K, 4 budgets)', fontsize=13.5, loc='left')
        top = max(F, key=lambda k: F[k][0] - F[k][1])               # example: the shortest answer of the kind with the largest excess
        e_ = min(EX.get((top, 0), []), key=lambda t: (not t[0][0].startswith('niah'), len(str(t[1]['references'])) + len(t[2]['prediction']), t[0]), default=None)
        ax2 = fig.add_subplot(gs[1, c]); ax2.axis('off')
        if e_:
            (t, _), lo, hi_ = e_; ref = lo['references']; ref = ', '.join(ref) if isinstance(ref, list) else str(ref)
            cl = lambda s_: ' '.join(s_.replace(':', ' ', 1).split())[:30]
            ax2.text(0, 1.0, f"e.g. {t.replace('niah_', '').replace('ruler_', '')}", fontsize=12, transform=ax2.transAxes, va='top', color=INK_)
            for i, (lab, txt, col) in enumerate((('answer', ref[:30], MUT_), ('least', cl(lo['prediction']), C_M), ('most', cl(hi_['prediction']), C_O))):
                ax2.text(0, 0.7 - 0.27 * i, f'{lab:7s}{txt}', fontsize=10.5, family='monospace', transform=ax2.transAxes, va='top', color=col)
        print(f'failure map {nm}:', {k: tuple(v) for k, v in F.items()})
    h, l = fig.axes[0].get_legend_handles_labels(); fig.legend(h, l, fontsize=12, frameon=False, loc='upper center', ncol=2)
    fig.text(0.01, 0.855, 'RULER examples that fail in only one of the two placements (same config, same memory, Llama):', fontsize=12, color=MUT_)
    fig.subplots_adjust(left=0.165, right=0.99, top=0.79, bottom=0.02); fig.savefig(f'{FIG}/d1031_failure_map.png', dpi=150); plt.close(fig)
def _figs_1101():
    """Deck SJ/ppt/261025, 11-01 update (user: "update and reorganize the ppt file with recent progress easily compactly
    intuitively"): PROJECT.md section 6 'KNAPSACK NOT DOMINATED' items (57) .. (88), absolute values side by side (paired
    differences only as text), slide size as _figs_1031, recomputed from the judges' inputs.
      d1101_mlp.png       Llama 64K: our final with one MCKP-FP16 part (part_swap.py) and, at MCKP's MLP amount, the stage-1 MLP
                          set's best layer pattern vs MCKP's (mlp_depth.py); RULER@64K seed 0, A100
      d1101_jsd_sets.png  Llama stage-1 attention: smargin set vs JSD set from 3 bits up (stage1_coverage.py data) + cells where
                          MCKP's layer pattern beats the stage-1 member in the deployed config (profile_gap judges, smargin / JSD)
      d1101_kv_search.png KV stage-1 search on its own loss: log-target JSD arm (adopted) vs raw-target arm vs MCKP-FP16 KV parts
      d1101_kv_small.png  share of the 4K objective per part (wshare / kshare judges) + KV share of our finals' memory per length
      d1101_headroom.png  every budget box (headroom_split.py boxes): members' RULER, the 4K pick S0, the box-best chosen on one
                          half of the examples and scored on the other half (mean over 200 task-stratified splits)
      d1101_disagree.png  the (78) boxes: S0 vs the box's RULER-best b on the 4K objective, RULER and HELMET
      d1101_seldesign.png sel_design.py: held-out RULER of the pick after k benchmark runs per box, per design (JTOP / FPS /
                          GPEI / RAND) at the boxes with headroom"""
    TW_ = '/home1/leesangjun/cpu_jobs/actquant_twin'; sys.argv = ['x']; sys.path.insert(0, TW_); sys.path.insert(0, os.path.join(REPO, 'tests'))
    from labset import ruler_per_ex                                      # noqa: E402
    from utils.func import get_net_info                                  # noqa: E402
    os.chdir(REPO)
    NS = dict(json=json, glob=glob, csv=csv, os=os, re=re, np=np, ruler_per_ex=ruler_per_ex)
    src = open(f'{TW_}/token_why.py').read().replace("os.path.dirname(os.path.abspath(__file__))", repr(TW_))
    exec(src[src.index('AT = '):src.index("K = ['near-miss'")], NS)
    s0, picks, sig, TAG, OURS, key = (NS[k] for k in ('s0', 'picks', 'sig', 'TAG', 'OURS', 'key'))
    INK_, MUT_, C_O, C_M, C_V, C_B, C_Y = '#222222', '#6b6a65', '#1f3f7a', '#d4682a', '#7a3e9d', '#2a9d8f', '#e9b33c'
    accf = lambda p: 100 * np.mean(list(p.values())); short = lambda m: MODELS[m]['short'].split('-')[0]; MS = list(NS['PREV']); LM = MS[0]
    jl = lambda f: json.load(open(f'{TW_}/{f}')); CF_ = {m: f"config/{'llama' if m.startswith('Llama') else 'qwen2'}.json" for m in MS}
    rows_ = lambda D: list(csv.DictReader(open(f'{AT}/{D}/archs.csv')))
    def spines(ax):
        for s_ in ('top', 'right'): ax.spines[s_].set_visible(False)
    def logticks(ax):                                                    # plain numbers at 1 / 1.5 / 2 / 3 / 5 / 7 x 10^k on a log axis
        ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=(1, 1.5, 2, 3, 5, 7)))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:.3g}')); ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    # ---- 1. Llama 64K: which MCKP part carries its win (46 / 57), and at MCKP's MLP amount whose layer pattern (58)
    L = 65536; PS, MD = rows_(f'2610311540_{LM}_{TAG}_t{L}_partswap'), rows_(f'2610312140_{LM}_{TAG}_t{L}_mlpdepth')
    MK = {r['budget']: r['arch_json'] for r in rows_(f'2610150100_{LM}_{TAG}_t{L}_mckpfp16')}; BU = sorted({r['budget'] for r in PS}, key=float)
    FIN = {r['budget']: s0(LM, json.loads(r['final_json']), L) for r in PS}; HY = {(r['budget'], r['part']): s0(LM, json.loads(r['arch_json']), L) for r in PS}
    ST1 = {r['budget']: s0(LM, json.loads(r['arch_json']), L) for r in MD}; MKR = {b: s0(LM, json.loads(MK[b]), L) for b in BU}
    PJ, DJ = jl('part_swap_judge.json'), jl('mlp_depth_judge.json')
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.3), gridspec_kw=dict(width_ratios=[1.35, 1]))
    def dots(ax, arms, ref, star_ref):
        x = np.arange(len(BU)); n = len(arms)
        for j, (lab, col, mk, V) in enumerate(arms):
            xs = x + (j - (n - 1) / 2) * 0.15; ys = [accf(V[b]) for b in BU]
            ax.scatter(xs, ys, s=95, marker=mk, color=col, zorder=3, label=lab)
            for xi, b in zip(xs, BU):
                if V is not ref and star_ref(V) is not None:
                    d, s = sig(V[b], star_ref(V)[b])
                    if s: ax.text(xi, accf(V[b]) + 0.7, '*', ha='center', fontsize=16, color=col)
        for i, b in enumerate(BU):
            ax.plot([i - (n - 1) / 2 * 0.15, i + (n - 1) / 2 * 0.15], [accf(ref[b])] * 2, color=C_O, lw=1, ls=':', zorder=1)
        ax.set_xticks(x); ax.set_xticklabels([f'{float(b):.2f} GiB' for b in BU], fontsize=12); ax.tick_params(axis='y', labelsize=11)
        ax.grid(alpha=0.3, axis='y'); spines(ax); ax.set_xlim(-0.6, len(BU) - 0.4)
    part = lambda p: {b: HY[b, p] for b in BU}
    A1 = [('our final', C_O, 's', FIN), ('+ MCKP attention bits', C_V, '^', part('attn')), ('+ MCKP K / V cache', '#8a8a8a', 'v', part('kv')),
          ('+ MCKP MLP bits', C_Y, 'P', part('mlp')), ('MCKP-FP16', C_M, 'o', MKR)]
    dots(axes[0], A1, FIN, lambda V: None if V is MKR else FIN)
    axes[0].set_ylabel('RULER@64K seed 0 (%)', fontsize=13)
    axes[0].set_title(f"swap ONE MCKP part into our final:\nits MLP bits carry most of the gap (pooled {PJ['mlp pooled']['mean']:+.1f}*)", fontsize=13.5, loc='left')
    axes[0].legend(fontsize=11.5, frameon=False, loc='lower left', ncol=2)
    A2 = [('our final', C_O, 's', FIN), ("+ stage 1's best MLP layer pattern", C_B, 'D', ST1), ("+ MCKP's MLP layer pattern", C_Y, 'P', part('mlp'))]
    dots(axes[1], A2, FIN, lambda V: ST1 if V is not ST1 else None)
    axes[1].set_title(f"same MLP bits, different layers:\nMCKP's pattern wins (pooled {DJ['pooled']['mean']:+.1f}*)", fontsize=13.5, loc='left')
    axes[1].legend(fontsize=11.5, frameon=False, loc='lower left')
    yl = [min(axes[0].get_ylim()[0], axes[1].get_ylim()[0]), max(axes[0].get_ylim()[1], axes[1].get_ylim()[1]) + 1]
    for ax in axes: ax.set_ylim(yl[0] - 6, yl[1])
    fig.text(0.5, 0.01, 'Llama, 3 budgets with the largest gap;  * = paired 95% CI excludes 0 (left: vs our final, right: vs the stage-1 pattern);'
             '  the MLP swap adds 1.2-3.0% memory', ha='center', fontsize=11, color=MUT_)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.85, bottom=0.12, wspace=0.18); fig.savefig(f'{FIG}/d1101_mlp.png', dpi=150); plt.close(fig)
    print('mlp:', {b: (round(accf(FIN[b]), 1), round(accf(HY[b, 'mlp']), 1), round(accf(ST1[b]), 1), round(accf(MKR[b]), 1)) for b in BU})
    # ---- 2. why JSD for the stage-1 weight sets: the Llama attention set from 3 bits up (smargin vs JSD) + where MCKP's layer
    # pattern beats the stage-1 member in the deployed config (profile_gap judges: smargin 10-31 (59), JSD 11-01 (71))
    cfg = json.load(open(CF_[LM]))[LM]; LN = ('self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj')
    nu = {n: int(np.prod(cfg['linear_shape'][n])) for n in LN}; tot = sum(nu.values()) * cfg['n_block']
    cost = lambda a: sum(nu[n] * sum(a['q']['w'][n]) for n in LN) / tot
    mkc = [cost(json.loads(r['arch_json'])) for L_ in (16384, 32768, 65536) for r in rows_(f'2610150100_{LM}_{TAG}_t{L_}_mckpfp16')]
    fig = plt.figure(figsize=(12.8, 5.3)); gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.85], wspace=0.42)
    for c_, (setf, nm) in enumerate(((f'{AT}/rescored/2610230100_{LM}_attn_gbg16abs/iter_0.stats', 'smargin'), (f'{AT}/rescored/2610310000_{LM}_attn_gjsd/iter_0.stats', 'JSD'))):
        S = json.load(open(setf)); A = json.load(open(S['rescored_from'])); U = {}
        for e in A['archive']: U.setdefault(key(e[0]), e)
        U = list(U.values()); kept = {key(e[0]) for e in S['archive']}
        cu = np.array([cost(e[0]) for e in U]); ju = np.array([e[1] for e in U]); ku = np.array([key(e[0]) in kept for e in U]); w_ = cu >= 3.0
        o = np.argsort(cu); fr = np.minimum.accumulate(ju[o]); ax = fig.add_subplot(gs[0, c_])
        ax.scatter(cu[w_ & ~ku], ju[w_ & ~ku], s=7, color='#c9c7c0', lw=0, label='measured, not kept')
        ax.scatter(cu[w_ & ku], ju[w_ & ku], s=7, color=C_O, lw=0, label='kept for stage 2')
        ax.step(cu[o], fr, where='post', color=INK_, lw=1.6, label='lowest loss at <= bits')
        cs = np.sort(np.unique(np.round(cu[ku], 4))); big = [i for i in np.flatnonzero(np.diff(cs) > 0.1) if cs[i + 1] > 3.0]
        for i in big: ax.axvspan(cs[i], cs[i + 1], color='#f3d9c9', zorder=0, label='no kept config' if i == big[0] else None)
        lo, hi = np.percentile(ju[w_], [0, 99]); ax.set_ylim(lo * 0.9, hi * 1.05); ax.set_xlim(3.0, 4.02)
        ax.plot(mkc, [lo * 0.93] * len(mkc), '|', color=C_M, ms=11, mew=1.6, label="MCKP's attention bits")
        ax.set_yscale('log'); logticks(ax)
        ax.set_xlabel('attention weight bits (mean)', fontsize=12); ax.tick_params(labelsize=10.5); ax.grid(alpha=0.3); spines(ax)
        ax.set_title(f"{nm} stage-1 set, Llama attention\n" + (f'flat above 3.5 bits; gap {cs[big[0]]:.2f}-{cs[big[0] + 1]:.2f}' if big else 'keeps falling; no gap'), fontsize=13, loc='left')
        if c_ == 0: ax.set_ylabel('stage-1 loss (FP16 background)', fontsize=12); ax.legend(fontsize=10, frameon=False, loc='upper right', markerscale=2)
    ax = fig.add_subplot(gs[0, 2]); PG = (('smargin', jl('profile_gap_judge.json'), '#9a9a9a'), ('JSD', jl('profile_gap_judge_jsd.json'), C_O))
    GR_ = [(m, p) for m in MS for p in ('attn', 'mlp')]; yy = np.arange(len(GR_))
    for j, (nm, J, col) in enumerate(PG):
        f_ = [J[f'{m} {p}']['flagged'] for m, p in GR_]; n_ = [J[f'{m} {p}']['n'] for m, p in GR_]
        ax.barh(yy + (j - 0.5) * 0.38, f_, 0.36, color=col, label=f'{nm} everywhere ({sum(f_)} of {sum(n_)})')
        for i, (a_, b_) in enumerate(zip(f_, n_)): ax.text(a_ + 0.15, i + (j - 0.5) * 0.38, f'{a_} / {b_}', va='center', fontsize=11, color=col)
    ax.set_yticks(yy); ax.set_yticklabels([f"{'Qwen' if m.startswith('Qwen') else 'Llama'}\n{'attn' if p == 'attn' else 'MLP'}" for m, p in GR_], fontsize=12); ax.invert_yaxis()
    ax.set_xlim(0, 12.5); ax.set_xticks([0, 4, 8, 12]); ax.tick_params(axis='x', labelsize=10.5); spines(ax)
    ax.legend(fontsize=11, frameon=False, loc='upper center', bbox_to_anchor=(0.45, -0.07), ncol=1)
    ax.set_title("cells where MCKP's layer\npattern beats stage 1's", fontsize=13, loc='left')
    fig.subplots_adjust(left=0.07, right=0.99, top=0.84, bottom=0.2); fig.savefig(f'{FIG}/d1101_jsd_sets.png', dpi=150); plt.close(fig)
    # ---- 3. the KV stage-1 search on its own loss (kvab.py arms, latest saved iteration) vs MCKP-FP16's KV parts (kvjsd_gap.json)
    G = jl('kvjsd_gap.json'); fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.2)); KVG = {}
    for ax, m in zip(axes, MS):
        P = sorted({(round(p['c'], 6), p['J_mckp']) for p in G[m]}); md = {}
        for tag, pat, col, ls in (('log', f'save/search/think/2611010955_{m}_eff_kvbits_*_plogy_rbf', C_O, '-'), ('raw', f'save/search/think/2611010604_{m}_eff_kvbits_*_bg16', '#9a9a9a', '--')):
            d = sorted(glob.glob(pat))[-1]; it = max(int(f.split('_')[-1].split('.')[0]) for f in glob.glob(f'{d}/iter_*.stats'))
            A = np.array([[e[2], e[1]] for e in json.load(open(f'{d}/iter_{it}.stats'))['archive']]); o = np.argsort(A[:, 0]); fr = np.minimum.accumulate(A[o, 1])
            if tag == 'log': ax.scatter(A[:, 0], A[:, 1], s=3, color='#d5dbe6', lw=0, zorder=1, label='configs measured (log arm)')
            fa = lambda c: fr[np.searchsorted(A[o, 0], c + 1e-9, side='right') - 1]
            md[tag] = (it, float(np.median([100 * np.log(fa(c) / j) for c, j in P])))
            ax.step(A[o, 0], fr, where='post', color=col, ls=ls, lw=2.4, zorder=3,
                    label='log-scale surrogate (adopted)' if tag == 'log' else 'raw-scale surrogate (stopped)')
        ax.scatter([c for c, _ in P], [j for _, j in P], s=40, marker='s', color=C_M, zorder=4, label='MCKP-FP16 KV parts')
        ax.set_yscale('log'); ax.set_xlabel('effective KV bits', fontsize=12.5); ax.tick_params(labelsize=11); ax.grid(alpha=0.3); spines(ax)
        ax.set_title(f"{short(m)}: median gap to MCKP's parts\nraw {md['raw'][1]:+.0f}% (iteration {md['raw'][0]}) -> log {md['log'][1]:+.0f}% (iteration {md['log'][0]})",
                     fontsize=13.5, loc='left'); KVG[m] = md
    axes[0].set_ylabel('KV stage-1 loss (JSD, FP16 weights)', fontsize=12.5); lg = axes[1].legend(fontsize=11.5, frameon=False, loc='upper right')
    (getattr(lg, 'legend_handles', None) or lg.legendHandles)[0].set_sizes([30])
    fig.tight_layout(); fig.savefig(f'{FIG}/d1101_kv_search.png', dpi=150); plt.close(fig); print('kv search gap:', KVG)
    # ---- 4. how much the KV cache weighs: in the 4K objective (part made exact, median over configs) and in our finals' memory
    WS, KS = jl('wshare_judge.json'), jl('kshare_judge.json')
    PT = (('MLP weights', lambda m: WS[m]['mlp16']['median_abs']), ('attention weights', lambda m: WS[m]['attn16']['median_abs']),
          ('K cache', lambda m: KS[m]['k0']['median_abs']), ('V cache', lambda m: KS[m]['v0']['median_abs']))
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.2), gridspec_kw=dict(width_ratios=[1, 1.15])); ax = axes[0]; x = np.arange(len(PT))
    for j, (m, col) in enumerate(zip(MS, (C_O, '#7f9cc9'))):
        v = [f(m) for _, f in PT]; ax.bar(x + (j - 0.5) * 0.38, v, 0.36, color=col, label=short(m))
        for xi, vi in zip(x + (j - 0.5) * 0.38, v): ax.text(xi, vi + 0.8, f'{vi:.0f}', ha='center', fontsize=11.5, color=INK_)
    ax.set_xticks(x); ax.set_xticklabels([p.replace(' ', '\n') for p, _ in PT], fontsize=12); ax.set_ylabel('% of the 4K objective removed\nwhen the part is exact (median)', fontsize=12)
    ax.tick_params(axis='y', labelsize=11); ax.legend(fontsize=12, frameon=False); ax.grid(alpha=0.3, axis='y'); spines(ax)
    ax.set_title('in the loss: KV cache ~9% (Llama) / ~7% (Qwen)', fontsize=13.5, loc='left')
    ax = axes[1]; LS_ = (16384, 32768, 65536, 131072); CL = dict(zip(LS_, ('#b9cbe6', '#7f9cc9', '#3d63a3', C_O))); top = {}
    for m, ls in zip(MS, ('-', ':')):
        cf = json.load(open(CF_[m]))[m]
        for L_ in LS_:
            P = picks(m, L_, OURS); xs, ys = [], []
            for b in sorted(P, key=float):
                a = json.loads(P[b]) if isinstance(P[b], str) else P[b]
                t_ = get_net_info(a, cf, {'w': 128, 'k': 128, 'v': 128}, n_token=L_, residual_length=128, attn_sink=8)['memory']
                w0 = get_net_info(a, cf, {'w': 128, 'k': 128, 'v': 128}, n_token=0, residual_length=128, attn_sink=8)['memory']
                xs.append(t_ / 2 ** 30); ys.append(100 * (t_ - w0) / t_)
            if xs:
                ax.plot(xs, ys, ls, marker='o' if ls == '-' else 's', ms=5, lw=2.2, color=CL[L_], label=f'{short(m)} {L_ // 1024}K'); top[m, L_] = max(ys)
    ax.set_xlabel('memory budget (GiB)', fontsize=12.5); ax.set_ylabel('KV cache share of memory (%)', fontsize=12.5); ax.tick_params(labelsize=11)
    ax.grid(alpha=0.3); spines(ax); ax.legend(fontsize=10.5, frameon=False, ncol=2, loc='upper left')
    ax.set_title(f'in memory (our finals): up to {max(top.values()):.0f}% at 128K', fontsize=13.5, loc='left')
    fig.tight_layout(); fig.savefig(f'{FIG}/d1101_kv_small.png', dpi=150); plt.close(fig)
    # ---- 5. selection headroom per budget box (headroom_split.py): members' RULER, the 4K pick S0, the box-best chosen on half A
    # of the examples and scored on half B (200 task-stratified splits; the same rng as the judge, so the gap equals its H)
    BOX = {}
    for m in MS:
        Mp = json.load(open(f'{AT}/2611010300_{m}_tiebreak/map.json')); U = Mp['U']
        J4 = {U[x_['u']]: np.array(x_['per_doc']) for f in glob.glob(f'{AT}/2611010300_{m}_tiebreak/obj4k/jsd_shard*.jsonl') for x_ in map(json.loads, open(f))}
        for L_, B in Mp['boxes'].items():
            for b, mem in sorted(B.items(), key=lambda z: float(z[0])):
                R = {k: s0(m, json.loads(k), int(L_)) for k in mem if k in J4}; R = {k: v for k, v in R.items() if v}
                if len(R) < 2: continue
                ks = list(R); ex = sorted(R[ks[0]]); X = np.array([[R[k][e] for e in ex] for k in ks]); task = np.array([e[0] for e in ex])
                i0 = ks.index(min(ks, key=lambda k: J4[k].mean())); rg = np.random.default_rng(0); hb, hs = [], []
                for _ in range(200):
                    A_ = np.zeros(len(ex), bool)
                    for t in np.unique(task):
                        ii = np.where(task == t)[0]; A_[rg.choice(ii, len(ii) // 2, replace=False)] = True
                    ia = int(np.argmax(X[:, A_].mean(1))); hb.append(100 * X[ia, ~A_].mean()); hs.append(100 * X[i0, ~A_].mean())
                ib = int(np.argmax(X.mean(1)))
                BOX[m, int(L_), b] = dict(all=100 * X.mean(1), s0=float(np.mean(hs)), best=float(np.mean(hb)), k0=ks[i0], kb=ks[ib], J4=J4, R=R)
    fig, axes = plt.subplots(2, 3, figsize=(12.8, 5.6)); HR = jl('headroom_split_judge.json')
    for r_, m in enumerate(MS):
        for c_, L_ in enumerate((16384, 32768, 65536)):
            ax = axes[r_, c_]; bs = sorted({b for (mm, ll, b) in BOX if mm == m and ll == L_}, key=float); xb = [float(b) for b in bs]
            for b in bs: ax.scatter([float(b)] * len(BOX[m, L_, b]['all']), BOX[m, L_, b]['all'], s=6, color='#c9c7c0', lw=0, zorder=1)
            ax.plot(xb, [BOX[m, L_, b]['s0'] for b in bs], '-s', color=C_O, lw=2, ms=5, zorder=3, label='4K pick (S0)')
            ax.plot(xb, [BOX[m, L_, b]['best'] for b in bs], '-D', color=C_B, lw=2, ms=5, zorder=3, label='box-best (chosen on half, scored on other half)')
            nh = sum(BOX[m, L_, b]['best'] - BOX[m, L_, b]['s0'] > 2 for b in bs)
            ax.set_title(f'{short(m)} {L_ // 1024}K: gap > 2 pts at {nh} of {len(bs)}', fontsize=12, loc='left', color=INK_ if nh else MUT_)
            ax.tick_params(labelsize=9.5); ax.grid(alpha=0.3); spines(ax); lo_ = min(min(BOX[m, L_, b]['s0'] for b in bs), min(BOX[m, L_, b]['best'] for b in bs))
            ax.set_ylim(max(0, lo_ - 12), 101)
            if c_ == 0: ax.set_ylabel('RULER seed 0 (%)', fontsize=11)
            if r_ == 1: ax.set_xlabel('memory budget (GiB)', fontsize=11)
            for b in bs:                                                  # consistency with the registered judge
                h_ = next((x_['H'] for x_ in HR[f'{m} {L_}']['rows'] if x_['budget'] == b), None)
                if h_ is not None and abs(h_ - (BOX[m, L_, b]['best'] - BOX[m, L_, b]['s0'])) > 0.05: print('headroom mismatch', m, L_, b, h_)
    h, l = axes[0, 0].get_legend_handles_labels(); h.append(matplotlib.lines.Line2D([], [], ls='', marker='o', ms=4, color='#c9c7c0')); l.append('every config in the box')
    fig.legend(h, l, fontsize=11.5, frameon=False, loc='upper center', ncol=3)
    fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(f'{FIG}/d1101_headroom.png', dpi=150); plt.close(fig)
    # ---- 6. the (78) boxes: S0 vs the box's RULER-best b on the 4K objective, RULER and HELMET (otherbench.py data)
    def hel(D, idx, L_):
        out = {}
        for f in glob.glob(f'{D}/m_rot_a100_helmet/helmet_{idx}_len{L_}/*.jsonl'):
            for x_ in map(json.loads, open(f)):
                if 'score' in x_: out[(x_.get('dataset', x_.get('task')), x_.get('_id', x_.get('id', x_.get('i'))))] = 100 * float(x_['score'])
        return out
    def macro(v, keys): T = sorted({t for t, _ in keys}); return np.mean([np.mean([v[k] for k in keys if k[0] == t]) for t in T])
    OB = []
    for D in sorted(glob.glob(f'{AT}/2611010900_*_otherbench')):
        m = next(x_ for x_ in MS if x_ in D); L_ = int(D.split('_t')[-1].split('_')[0]); R = list(csv.DictReader(open(f'{D}/archs.csv')))
        for b in sorted({r['budget'] for r in R}, key=float):
            kk = {r['kind']: r for r in R if r['budget'] == b}; v, w = hel(D, kk['s0']['idx'], L_), hel(D, kk['rbest']['idx'], L_)
            if not (v and w): continue
            bx = BOX[m, L_, b]; assert key(kk['s0']['arch_json']) == key(bx['k0']) and key(kk['rbest']['arch_json']) == key(bx['kb'])
            sh = sorted(set(v) & set(w)); rg = np.random.default_rng(0)       # otherbench.py mdiff: task macro, bootstrap within tasks
            per = [np.array([w[k] - v[k] for k in sh if k[0] == t]) for t in sorted({t for t, _ in sh})]
            hb_ = np.percentile([np.mean([d[rg.integers(len(d), size=len(d))].mean() for d in per]) for _ in range(2000)], [2.5, 97.5])
            j0, jb = bx['J4'][bx['k0']], bx['J4'][bx['kb']]; rg = np.random.default_rng(0); lr = np.log(jb / j0)
            jbs = np.percentile([np.log(jb[i].mean() / j0[i].mean()) for i in (rg.integers(len(j0), size=len(j0)) for _ in range(2000))], [2.5, 97.5])
            OB.append(dict(lab=f"{'Qwen' if m.startswith('Qwen') else 'Llama'}\n{L_ // 1024}K\n{float(b):.2f}", J=(j0.mean(), jb.mean(), jbs[0] > 0 or jbs[1] < 0),
                           RU=(accf(bx['R'][bx['k0']]), accf(bx['R'][bx['kb']]), sig(bx['R'][bx['kb']], bx['R'][bx['k0']])[1]),
                           HE=(macro(v, sh), macro(w, sh), bool(hb_[0] > 0 or hb_[1] < 0), len({t for t, _ in sh}))))
    OB.sort(key=lambda o: (not o['lab'].startswith('Qwen'), o['lab']))
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 5.2)); x = np.arange(len(OB))
    for ax, (k_, ttl, yl_) in zip(axes, (('J', '4K objective (JSD, lower = better)', 'our loss prefers S0'), ('RULER', 'RULER seed 0 (%)', 'b better'), ('HE', 'HELMET (%)', 'b better'))):
        kk_ = 'RU' if k_ == 'RULER' else k_
        for j, (col, mk, lab) in enumerate(((C_O, 's', 'S0 = our 4K pick'), (C_B, 'D', 'b = the RULER-best of the box'))):
            ax.scatter(x + (j - 0.5) * 0.24, [o[kk_][j] for o in OB], s=80, marker=mk, color=col, zorder=3, label=lab)
        vv = [v for o in OB for v in o[kk_][:2]]; lo_, hi_ = min(vv), max(vv)
        if k_ == 'J': ax.set_yscale('log'); logticks(ax); ax.set_ylim(lo_ / 1.08, hi_ * 1.2)
        else: ax.set_ylim(lo_ - 0.06 * (hi_ - lo_), hi_ + 0.16 * (hi_ - lo_))
        for i, o in enumerate(OB):
            ax.plot([i - 0.12, i + 0.12], o[kk_][:2], color=MUT_, lw=1, zorder=2)
            if o[kk_][2]: ax.text(i + 0.12, o[kk_][1] * 1.04 if k_ == 'J' else o[kk_][1] + 0.04 * (hi_ - lo_), '*', ha='center', va='bottom', fontsize=16, color=C_B)
        ax.set_xticks(x); ax.set_xticklabels([o['lab'] for o in OB], fontsize=10.5); ax.tick_params(axis='y', labelsize=10.5)
        ax.set_title(ttl, fontsize=13.5, loc='left'); ax.grid(alpha=0.3, axis='y'); spines(ax); ax.set_xlim(-0.6, len(OB) - 0.4)
    h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, fontsize=12.5, frameon=False, loc='upper center', ncol=2)
    nt = [f"{o['lab'].split(chr(10))[0]} {o['lab'].split(chr(10))[1]} {o['HE'][3]} of 10" for o in OB if o['HE'][3] < 10]
    fig.text(0.5, 0.01, 'the lowest-budget boxes with headroom (16K / 32K);  * = paired 95% CI excludes 0' + (f";  HELMET tasks done: {', '.join(nt)}" if nt else ''),
             ha='center', fontsize=11, color=MUT_)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.82, bottom=0.2, wspace=0.28); fig.savefig(f'{FIG}/d1101_disagree.png', dpi=150); plt.close(fig)
    print('disagree:', [(o['lab'].replace('\n', ' '), [round(float(v), 4 if k == 'J' else 1) for v in o[k][:2]]) for o in OB for k in ('J', 'RU', 'HE')])
    # ---- 7. which configs to benchmark (sel_design.py, (88)): held-out RULER of the pick after k runs = S0 + gain_k, per design
    SD = jl('sel_design_judge.json'); PICK = [('Qwen2.5-7B-Instruct', 16384, '4.025'), ('Qwen2.5-7B-Instruct', 16384, '4.207'), (LM, 65536, '4.747'), (LM, 65536, '5.025')]
    DS = (('JTOP', 'objective top-k (current)', C_O, '-', 's'), ('FPS', 'spread-out (farthest point)', C_V, '-', '^'), ('GPEI', 'GP expected improvement', C_Y, '-', 'D'),
          ('RAND', 'random', '#9a9a9a', '--', 'o'))
    fig, axes = plt.subplots(1, len(PICK), figsize=(12.8, 5.0), sharey=False)
    for ax, (m, L_, b) in zip(axes, PICK):
        e = SD[f'{m} {L_} {b}']; bx = BOX[m, L_, b]; kx = np.arange(1, len(e['gain']['JTOP']) + 1)
        for p, lab, col, ls, mk in DS: ax.plot(kx, [bx['s0'] + g for g in e['gain'][p]], ls, marker=mk, color=col, lw=2.2, ms=6, label=lab)
        ax.axhline(bx['best'], color=C_B, ls=':', lw=2, label='box-best (held-out)'); ax.axvline(3, color=MUT_, lw=0.8, ls=':')
        ax.set_title(f"{short(m)} {L_ // 1024}K {float(b):.2f}\n({e['n']} configs in the box)", fontsize=12.5, loc='left')
        ax.set_xticks(kx); ax.set_xlabel('benchmark runs per box (k)', fontsize=11.5); ax.tick_params(labelsize=10.5); ax.grid(alpha=0.3); spines(ax)
    axes[0].set_ylabel('RULER of the chosen config (%, held-out half)', fontsize=11.5)
    h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, fontsize=11.5, frameon=False, loc='upper center', ncol=5)
    fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(f'{FIG}/d1101_seldesign.png', dpi=150); plt.close(fig)


def _figs_core():
    """Deck SJ/ppt/261025, 11-01 core version (user: "the ppt seems peripheral to me"): the deck is rebuilt around the method,
    the main result and the one open gap; the diagnostics behind them stay in PROJECT.md. Same helpers as _figs_1025 / _figs_1101.
      d1101_core_method.png  the current pipeline on its own data (Llama): the three stage-1 sets (FP16 background), the stage-2
                             archive with two memory budgets as lines (16K, 64K) and our pick under each, the 64K pick bit by bit
      d1101_core_result.png  RULER seed 0 vs memory budget at 16K / 32K / 64K, both models: ours, MCKP-FP16, previous final;
                             budgets where ours and MCKP-FP16 differ (paired 95% CI) shaded
      d1101_core_fix.png     the stage-1 fix: cells where MCKP's layer pattern beats the stage-1 set (smargin vs JSD, profile_gap
                             judges) + the KV stage-1 front vs MCKP's KV parts (raw vs log-scale surrogate, latest iteration)
      d1101_core_p2.png      lowest budgets ((89)-(91)): within-box Spearman of the loss with RULER, raw vs with the attention / MLP
                             split held fixed + the boxes where the learned split (KOHC, k = 3) differs from JTOP (sel_design koh3 batch)"""
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle, Patch
    from collections import Counter
    TW_ = '/home1/leesangjun/cpu_jobs/actquant_twin'; sys.argv = ['x']; sys.path.insert(0, TW_); sys.path.insert(0, os.path.join(REPO, 'tests'))
    from labset import ruler_per_ex                                      # noqa: E402
    from utils.func import get_net_info                                  # noqa: E402
    os.chdir(REPO)
    NS = dict(json=json, glob=glob, csv=csv, os=os, re=re, np=np, ruler_per_ex=ruler_per_ex)
    src = open(f'{TW_}/token_why.py').read().replace("os.path.dirname(os.path.abspath(__file__))", repr(TW_))
    exec(src[src.index('AT = '):src.index("K = ['near-miss'")], NS)
    s0, picks, sig, TAG, OURS, PREV, BASE_ = (NS[k] for k in ('s0', 'picks', 'sig', 'TAG', 'OURS', 'PREV', 'BASE'))
    INK_, MUT_, C_O, C_M, C_P = '#222222', '#6b6a65', '#1f3f7a', '#d4682a', '#9a9a9a'
    accf = lambda p: 100 * np.mean(list(p.values())); short = lambda m: MODELS[m]['short'].split('-')[0]; MS = list(PREV); LM = MS[0]
    jl = lambda f: json.load(open(f'{TW_}/{f}')); CF_ = {m: json.load(open(f"config/{'llama' if m.startswith('Llama') else 'qwen2'}.json"))[m] for m in MS}
    LIN_ = ['self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj', 'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj']
    ld = lambda a: json.loads(a) if isinstance(a, str) else a
    GS = {'w': 128, 'k': 128, 'v': 128}; info = lambda m, a, L: get_net_info(ld(a), CF_[m], GS, n_token=L, residual_length=128, attn_sink=8)
    def spines(ax):
        for s_ in ('top', 'right'): ax.spines[s_].set_visible(False)
    csvd = lambda pat: {r['budget']: r['arch_json'] for g in glob.glob(f'{AT}/{pat}/archs.csv')[:1] for r in csv.DictReader(open(g))}
    Ls3 = (16384, 32768, 65536)
    GRID = {(m, L): sorted(csvd(f'2610150100_{m}_{TAG}_t{L}_mckpfp16'), key=float) for m in MS for L in Ls3}
    def basepicks(m, L, pat):                                            # as the d1025 board: a budget above the arm's top -> its top pick
        B = csvd(pat.format(m=m, L=L))
        for b in set(GRID[m, L]) - set(B) if B else ():
            if float(b) > max(map(float, B)): B[b] = B[max(B, key=float)]
        return B
    # ---- 1. method on its own data (Llama): stage 1 -> stage 2 -> pick per (length, memory)
    m = LM; cfg = CF_[m]; nu = {n: int(np.prod(cfg['linear_shape'][n])) for n in LIN_}
    gbits = lambda a, G: sum(nu[n] * sum(ld(a)['q']['w'][n]) for n in G) / (sum(nu[n] for n in G) * cfg['n_block'])
    ST = f'{AT}/bo3/{m}_eps_moo4_gbg16abs/iter_200.stats'; A2 = json.load(open(ST)); ea = A2['elite_search']
    fig = plt.figure(figsize=(12.8, 5.4)); gs = fig.add_gridspec(1, 5, width_ratios=[1, 1, 1, 1.3, 1.45], wspace=0.42)
    for c_, (sk, nm, col, xl, xf) in enumerate((('attn_stats', 'attention weights', '#2a78d6', 'attention bits', lambda e: gbits(e[0], LIN_[:4])),
                                                ('mlp_stats', 'MLP weights', '#4d4b46', 'MLP bits', lambda e: gbits(e[0], LIN_[4:])),
                                                ('kv_stats', 'KV cache', '#eb6834', 'effective KV bits', lambda e: e[2]))):
        S_ = json.load(open(ea[sk]))['archive']; ax = fig.add_subplot(gs[0, c_])
        x = np.array([xf(e) for e in S_]); y = np.array([e[1] for e in S_]); o = np.argsort(x)
        ax.scatter(x, y, s=3, color='#c9c7c0', lw=0); ax.plot(x[o], np.minimum.accumulate(y[o]), '-', color=col, lw=2.2)
        ax.set_yscale('log'); ax.set_xlabel(xl, fontsize=11); ax.tick_params(labelsize=9.5); ax.grid(alpha=0.3); spines(ax)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:.3g}')); ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_title(f'{nm}\n{len(S_):,} kept', fontsize=11.5)
        if c_ == 0: ax.set_ylabel('loss (rest of the model FP16)', fontsize=11)
    ax = fig.add_subplot(gs[0, 3]); R2 = np.array([(e[2], e[3], e[1]) for e in A2['archive'] if e[1] > 0])
    ax.scatter(R2[:, 0], R2[:, 1], c=np.log(R2[:, 2]), s=3, cmap='viridis_r', lw=0)
    si = np.random.default_rng(0).choice(len(A2['archive']), 40, replace=False)
    Xm = np.array([(1, A2['archive'][i][2], A2['archive'][i][3]) for i in si]); wl = np.linspace(R2[:, 0].min(), R2[:, 0].max(), 60); EX = {}
    for L, b, col in ((16384, '4.886', '#2a78d6'), (65536, '5.582', C_M)):
        c0, c1, c2 = np.linalg.lstsq(Xm, [info(m, A2['archive'][i][0], L)['memory'] / 2 ** 30 for i in si], rcond=None)[0]
        kv = (float(b) - c0 - c1 * wl) / c2; ok = (kv >= R2[:, 1].min()) & (kv <= R2[:, 1].max()); ax.plot(wl[ok], kv[ok], '-', color=col, lw=2.2)
        a = picks(m, L, OURS)[b]; ni = info(m, a, 0); EX[L] = (b, a)
        ax.plot(ni['wbits'], ni['eff_kvbits'], marker='*', ms=18, color=col, mec='white', mew=1.2, zorder=5)
        ax.text(ni['wbits'] + 0.05, ni['eff_kvbits'] + (0.15 if L == 16384 else -0.3), f'{float(b):.2f} GiB\nat {L // 1024}K', color=col, fontsize=10.5,
                weight='bold', bbox=dict(fc='white', ec='none', alpha=0.8, pad=1))
    ax.set_xlabel('weight bits', fontsize=11); ax.set_ylabel('effective KV bits', fontsize=11); ax.tick_params(labelsize=9.5); ax.grid(alpha=0.3)
    ax.set_title(f'{len(R2):,} combinations measured\n(yellow = lower loss)', fontsize=11.5)
    b, a = EX[65536]; a = ld(a); w = a['q']['w']; nL = len(w[LIN_[0]]); rows = [w[n] for n in LIN_] + [[k[0] for k in a['q']['k']], [v[0] for v in a['q']['v']]]
    ax = fig.add_subplot(gs[0, 4]); cmap = LinearSegmentedColormap.from_list('b', ['#dbe8f8', '#2a6fc4'])
    for r_, row in enumerate(rows):
        for l_, v in enumerate(row): ax.add_patch(Rectangle((l_, r_ + (0.35 if r_ >= 7 else 0)), 0.92, 0.88, color=cmap((v - 2) / 2), lw=0))
    ax.set_xlim(-0.3, nL); ax.set_ylim(10.4, -0.2); ax.set_yticks(np.array([0, 1, 2, 3, 4, 5, 6, 7.35, 8.35]) + 0.44)
    ax.set_yticklabels(['q', 'k', 'v', 'o', 'gate', 'up', 'down', 'K cache', 'V cache'], fontsize=9.5); ax.set_xticks([0, 8, 16, 24, nL - 1])
    ax.set_xlabel('layer', fontsize=11); ax.tick_params(length=0, labelsize=9.5)
    for s_ in ax.spines.values(): s_.set_visible(False)
    ax.set_title(f'our pick, 64K {float(b):.2f} GiB\nRULER@64K {accf(s0(m, a, 65536)):.1f}', fontsize=11.5)
    ax.set_ylim(9.6, -0.2)
    fig.legend([Patch(fc=cmap((bb - 2) / 2)) for bb in (2, 3, 4)], [f'{bb} bits' for bb in (2, 3, 4)], fontsize=10, frameon=False, ncol=3,
               loc='lower right', bbox_to_anchor=(0.995, 0.0), handlelength=1.2, columnspacing=1.0)
    fig.subplots_adjust(left=0.055, right=0.99, top=0.79, bottom=0.17); AX = fig.axes
    for i_, t in ((0, '1  STAGE 1: one search per part'), (3, '2  STAGE 2: one search'), (4, '3  PICK per budget')):
        fig.text(AX[i_].get_position().x0 - (0.03 if i_ == 0 else 0.0), 0.975, t, fontsize=12.5, color=INK_, weight='bold', va='top')
    fig.savefig(f'{FIG}/d1101_core_method.png', dpi=150); plt.close(fig)
    # ---- 2. main result: RULER vs budget, ours / MCKP-FP16 / previous final, verdict vs MCKP-FP16 shaded (same picks as the board)
    fig, axes = plt.subplots(2, 3, figsize=(12.8, 6.3)); TAL = Counter(); OTH = Counter()
    for r_, m in enumerate(MS):
        for c_, L in enumerate(Ls3):
            ax = axes[r_, c_]; G = GRID[m, L]; xs = np.array([float(b) for b in G]); hw = np.median(np.diff(xs)) / 2
            O, MK, PV = picks(m, L, OURS), basepicks(m, L, BASE_[0][1]), picks(m, L, PREV[m])
            V = {nm: {b: s0(m, D[b], L) if D.get(b) else None for b in G} for nm, D in (('o', O), ('m', MK), ('p', PV))}
            t = Counter(); tp = Counter()
            for b, x_ in zip(G, xs):
                if V['o'][b] and V['m'][b]:
                    d, s = sig(V['m'][b], V['o'][b])
                    if s: ax.axvspan(x_ - hw, x_ + hw, color='#d6e4f5' if d < 0 else '#f8dccb', lw=0, zorder=0); t['better' if d < 0 else 'worse'] += 1
                if V['o'][b] and V['p'][b]:
                    d, s = sig(V['p'][b], V['o'][b]); tp['better' if s and d < 0 else 'worse' if s else 'tie'] += 1
                for nm, pat, *_ in BASE_[1:]:
                    B_ = basepicks(m, L, pat)
                    if V['o'][b] and B_.get(b) and (vb := s0(m, B_[b], L)):
                        d, s = sig(vb, V['o'][b]); OTH[nm, 'better' if s and d < 0 else 'worse' if s else 'tie'] += 1
            for nm, col, ls, mk, lab in (('p', C_P, '--', 'o', 'previous final (4-bit ref.)'), ('m', C_M, '-.', 's', 'MCKP-FP16'), ('o', C_O, '-', 'o', 'ours')):
                y = [accf(V[nm][b]) if V[nm][b] else np.nan for b in G]
                ax.plot(xs, y, ls, marker=mk, color=col, lw=2.2 if nm == 'o' else 1.6, ms=5 if nm != 'o' else 6, label=lab, zorder=3 if nm == 'o' else 2)
            TAL[m, L] = t
            ax.set_title(f"{short(m)} {L // 1024}K: vs MCKP {t['better']} better / {t['worse']} worse\nvs previous final {tp['better']} / {tp['worse']}", fontsize=12, loc='left')
            ax.tick_params(labelsize=10); ax.grid(alpha=0.3); spines(ax); ax.set_xlim(xs[0] - hw, xs[-1] + hw)
            if c_ == 0: ax.set_ylabel(f'{short(m)}\nRULER seed 0 (%)', fontsize=12)
            if r_ == 1: ax.set_xlabel(f'memory budget (GiB at {L // 1024}K)', fontsize=11.5)
    h, l = axes[0, 0].get_legend_handles_labels(); h += [Patch(fc='#d6e4f5'), Patch(fc='#f8dccb')]; l += ['ours better (paired 95% CI)', 'MCKP-FP16 better']
    fig.legend(h[::-1][2:] + h[-2:], l[::-1][2:] + l[-2:], fontsize=11.5, frameon=False, loc='upper center', ncol=5)
    u, j = BASE_[1][0], BASE_[2][0]
    fig.text(0.5, 0.005, f"128K: our selection not run yet.  Not drawn: uniform (ours better at {OTH[u, 'better']}, worse at {OTH[u, 'worse']} of "
             f"{OTH[u, 'better'] + OTH[u, 'worse'] + OTH[u, 'tie']} budgets), joint NSGA-III without split ({OTH[j, 'better']} / {OTH[j, 'worse']} of "
             f"{OTH[j, 'better'] + OTH[j, 'worse'] + OTH[j, 'tie']})", ha='center', fontsize=10.5, color=MUT_)
    fig.tight_layout(rect=(0, 0.03, 1, 0.93)); fig.savefig(f'{FIG}/d1101_core_result.png', dpi=150); plt.close(fig)
    print('core result vs MCKP:', {f'{short(m)} {L // 1024}K': dict(t) for (m, L), t in TAL.items()}, 'others:', dict(OTH))
    # ---- 3. the stage-1 fix: weights (layer patterns, smargin vs JSD) and KV (raw vs log-scale surrogate)
    fig = plt.figure(figsize=(12.8, 5.2)); gs = fig.add_gridspec(1, 3, width_ratios=[0.9, 1, 1], wspace=0.32)
    ax = fig.add_subplot(gs[0, 0]); PG = (('smargin loss (before)', jl('profile_gap_judge.json'), '#9a9a9a'), ('JSD loss (now)', jl('profile_gap_judge_jsd.json'), C_O))
    GR_ = [(m, p) for m in MS for p in ('attn', 'mlp')]; yy = np.arange(len(GR_))
    for j, (nm, J, col) in enumerate(PG):
        f_ = [J[f'{m} {p}']['flagged'] for m, p in GR_]; n_ = [J[f'{m} {p}']['n'] for m, p in GR_]
        ax.barh(yy + (j - 0.5) * 0.38, f_, 0.36, color=col, label=f'{nm}: {sum(f_)} of {sum(n_)}')
        for i, (a_, b_) in enumerate(zip(f_, n_)): ax.text(a_ + 0.15, i + (j - 0.5) * 0.38, f'{a_} / {b_}', va='center', fontsize=11, color=col)
    ax.set_yticks(yy); ax.set_yticklabels([f"{short(m)}\n{'attention' if p == 'attn' else 'MLP'}" for m, p in GR_], fontsize=11.5); ax.invert_yaxis()
    ax.set_xlim(0, 12.5); ax.set_xticks([0, 4, 8, 12]); ax.tick_params(axis='x', labelsize=10.5); spines(ax)
    ax.legend(fontsize=11, frameon=False, loc='upper center', bbox_to_anchor=(0.4, -0.08), ncol=1)
    ax.set_title("WEIGHTS: budget cells where\nMCKP's layer pattern beats stage 1's", fontsize=12.5, loc='left')
    G = jl('kvjsd_gap.json'); KVG = {}
    for c_, m in enumerate(MS):
        ax = fig.add_subplot(gs[0, 1 + c_]); P = sorted({(round(p['c'], 6), p['J_mckp']) for p in G[m]}); md = {}
        for tag, pat, col, ls in (('log', f'save/search/think/2611010955_{m}_eff_kvbits_*_plogy_rbf', C_O, '-'), ('raw', f'save/search/think/2611010604_{m}_eff_kvbits_*_bg16', '#9a9a9a', '--')):
            d = sorted(glob.glob(pat))[-1]; it = max(int(f.split('_')[-1].split('.')[0]) for f in glob.glob(f'{d}/iter_*.stats'))
            A = np.array([[e[2], e[1]] for e in json.load(open(f'{d}/iter_{it}.stats'))['archive']]); o = np.argsort(A[:, 0]); fr = np.minimum.accumulate(A[o, 1])
            fa = lambda c: fr[np.searchsorted(A[o, 0], c + 1e-9, side='right') - 1]
            md[tag] = (it, float(np.median([100 * np.log(fa(c) / j_) for c, j_ in P])))
            ax.step(A[o, 0], fr, where='post', color=col, ls=ls, lw=2.4, zorder=3, label='log-scale surrogate (now)' if tag == 'log' else 'raw-scale surrogate (before)')
        ax.scatter([c for c, _ in P], [j_ for _, j_ in P], s=36, marker='s', color=C_M, zorder=4, label="MCKP-FP16's KV parts")
        ax.set_yscale('log'); ax.set_xlabel('effective KV bits', fontsize=11.5); ax.tick_params(labelsize=10); ax.grid(alpha=0.3); spines(ax)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:.3g}')); ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_title(f"KV {short(m)}: median gap to MCKP\nraw {md['raw'][1]:+.0f}% -> log {md['log'][1]:+.0f}% (iter. {md['log'][0]}/200)", fontsize=12.5, loc='left')
        if c_ == 0: ax.set_ylabel('KV stage-1 loss (JSD)', fontsize=11.5)
        KVG[m] = md
    ax.legend(fontsize=10.5, frameon=False, loc='upper right')
    fig.subplots_adjust(left=0.08, right=0.99, top=0.85, bottom=0.25); fig.savefig(f'{FIG}/d1101_core_fix.png', dpi=150); plt.close(fig)
    print('core fix kv gap:', KVG)
    # ---- 4. P2 at the lowest budgets ((89)-(91)): inside a budget box the 4K objective orders configs like RULER once the attention /
    # MLP split is held fixed, but not across splits; KOHC learns the split from k = 3 RULER runs per box (sel_design_koh3_batch_judge,
    # rounds in parallel). Held-out RULER of the pick = S0 + gain_k on the same 200 task-stratified half splits as headroom_split.py
    KJ = jl('sel_design_koh3_batch_judge.json'); CEL = [(m, L) for m in MS for L in Ls3]
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.3), gridspec_kw=dict(width_ratios=[1, 1.1]))
    ax = axes[0]; rg_ = np.random.default_rng(0)
    for i, (m, L) in enumerate(CEL):
        V = [v for k, v in KJ.items() if k.startswith(f'{m} {L} ')]
        for j, (fld, col, lab) in enumerate((('raw', '#a8a6a0', 'loss order as is'), ('partial2', C_O, 'with the attention / MLP split held fixed'))):
            x = [v[fld] for v in V]; y = i + (j - 0.5) * 0.36 + rg_.uniform(-0.08, 0.08, len(x))
            ax.scatter(x, y, s=26, color=col, lw=0, alpha=0.9, label=lab if i == 0 else None, zorder=3)
            ax.plot([np.median(x)] * 2, [i + (j - 0.5) * 0.36 - 0.16, i + (j - 0.5) * 0.36 + 0.16], color=col, lw=2.5, zorder=4)
    ax.axvline(0, color=MUT_, lw=1, ls=':'); ax.set_xlim(-1, 0.6); ax.set_yticks(range(len(CEL)))
    ax.set_yticklabels([f'{short(m)} {L // 1024}K' for m, L in CEL], fontsize=12); ax.invert_yaxis(); ax.tick_params(axis='x', labelsize=10.5)
    ax.set_xlabel('Spearman(loss, RULER) inside one budget box\n(-1 = the loss orders configs exactly like RULER)', fontsize=11.5); ax.grid(alpha=0.3, axis='x'); spines(ax)
    ax.legend(fontsize=11, frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=1)
    ax.set_title('the loss ranks configs right within a split,\nnot across splits (dot = box, bar = median)', fontsize=12.5, loc='left')
    SG = [(k.rsplit(' ', 2)[0], int(k.rsplit(' ', 2)[1]), k.rsplit(' ', 1)[1]) for k, v in KJ.items() if k != 'DECISION'
          and (v['diff3']['KOHC'][1] > 0 or v['diff3']['KOHC'][2] < 0)]
    SG.sort(key=lambda t: (not t[0].startswith('Qwen'), t[1], float(t[2]))); ax = axes[1]; x = np.arange(len(SG)); nb = Counter()
    for k, v in KJ.items():
        if k != 'DECISION': d = v['diff3']['KOHC']; nb['better' if d[1] > 0 else 'worse' if d[2] < 0 else 'tie'] += 1
    for i, (m, L, b) in enumerate(SG):
        Mp = json.load(open(f'{AT}/2611010300_{m}_tiebreak/map.json')); U = Mp['U']
        J4 = {U[x_['u']]: np.array(x_['per_doc']).mean() for f in glob.glob(f'{AT}/2611010300_{m}_tiebreak/obj4k/jsd_shard*.jsonl') for x_ in map(json.loads, open(f))}
        R = {k: s0(m, json.loads(k), L) for k in Mp['boxes'][str(L)][b] if k in J4}; R = {k: v for k, v in R.items() if v}
        ks = list(R); ex = sorted(R[ks[0]]); X = np.array([[R[k][e] for e in ex] for k in ks]); task = np.array([e[0] for e in ex])
        i0 = ks.index(min(ks, key=lambda k: J4[k])); rg = np.random.default_rng(0); hs, hb = [], []
        for _ in range(200):
            A_ = np.zeros(len(ex), bool)
            for t in np.unique(task):
                ii = np.where(task == t)[0]; A_[rg.choice(ii, len(ii) // 2, replace=False)] = True
            hs.append(100 * X[i0, ~A_].mean()); hb.append(100 * X[int(np.argmax(X[:, A_].mean(1))), ~A_].mean())
        g = KJ[f'{m} {L} {b}']['gain']; S0_ = float(np.mean(hs))
        for j, (lab, val, col, mk) in enumerate((('4K pick alone (k = 1)', S0_, '#a8a6a0', 'o'), ('current: loss top-3 (JTOP)', S0_ + g['JTOP'][2], C_P, 's'),
                                                  ('learned split (KOHC), 3 runs', S0_ + g['KOHC'][2], C_O, 'D'))):
            ax.scatter(i + (j - 1) * 0.2, val, s=90, marker=mk, color=col, zorder=3, label=lab if i == 0 else None)
        ax.plot([i - 0.35, i + 0.35], [np.mean(hb)] * 2, color=C_M, ls=':', lw=2, label='box-best (held-out)' if i == 0 else None)
        dd = KJ[f'{m} {L} {b}']['diff3']['KOHC']; ax.text(i + 0.2, S0_ + g['KOHC'][2] + 1.2, f'{dd[0]:+.1f}*', ha='center', fontsize=11, color=C_O)
    ax.set_xticks(x); ax.set_xticklabels([f'{short(m)}\n{L // 1024}K {float(b):.2f}' for m, L, b in SG], fontsize=11.5); ax.tick_params(axis='y', labelsize=10.5)
    ax.set_ylabel('RULER of the pick (%, held-out half)', fontsize=11.5); ax.grid(alpha=0.3, axis='y'); spines(ax); ax.set_xlim(-0.6, len(SG) - 0.4)
    ax.legend(fontsize=10.5, frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2)
    ax.set_title(f"pick the split with 3 RULER runs per box (offline, 58 boxes):\nKOHC better at {nb['better']} (shown), worse at {nb['worse']}", fontsize=12.5, loc='left')
    fig.subplots_adjust(left=0.1, right=0.99, top=0.86, bottom=0.33, wspace=0.28); fig.savefig(f'{FIG}/d1101_core_p2.png', dpi=150); plt.close(fig)
    print('core p2:', dict(nb), SG)


def _figs_1110():
    """Progress note SJ/ppt/261110 (11-02 .. 11-10; user: "compactly, easily, intuitively, with visualization, not just bar plots").
    Every value is read from the saved judges / generations; nothing is pasted except the axis labels.
      d1110_1_standing.png  scatter over every memory budget, ours / MCKP-FP16 / previous final: RULER (both models, 16K / 32K /
                            64K; p2sel_moo4_jsdlog judges) and the Llama 16K finals on nine HELMET / LongBench / LongProc families
                            (finals_otherbench.json); +/- = paired 95% CI vs the knapsack
      d1110_2_miss.png      the one large miss (Llama 16K 4.168): ours vs the previous final at the same memory and loss, layer by
                            layer (K / V channels and bits kept) + RULER when the previous final's KV cache replaces ours below layer c
                            (kvinswap pool) + the corrected-KV result (part_swap_newkv_judge.json)
      d1110_3_kpath.png     the K-path bug in chunked prefill (schematic) and what it did to the loss's prices (axis study before / after)
      d1110_4_metric.png    the metric hunt: share of clear equal-memory pairs each metric orders like RULER (*_box.json, same 4 cells
                            and pairs) + why the routing metric S was withdrawn (charge vs real damage by depth, save/vattr)"""
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Rectangle, Patch, FancyArrowPatch
    TW_ = '/home1/leesangjun/SJ/actquant/twin'; OUT_ = os.path.join(FIG, '261110'); os.makedirs(OUT_, exist_ok=True); os.chdir(REPO)
    C_B, C_W, C_N = '#2f6db3', '#d4682a', '#ececec'
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    def ex(p):
        return {(r['task'], r['sample_index']): r['score'] for r in map(json.loads, open(p))}
    # ---- 1. standing
    J = {}
    for f in ('p2sel_moo4_jsdlog_Llama', 'p2sel_moo4_jsdlog_t65536_Llama', 'p2sel_moo4_jsdlog_Qwen2', 'p2sel_moo4_jsdlog_t65536_Qwen2'):
        J.update(json.load(open(f'{TW_}/{f}_judge.json'))['cells'])
    rows = [('Llama 16K', 'Llama-3.1-8B  16K'), ('Llama 32K', 'Llama-3.1-8B  32K'), ('Llama 64K', 'Llama-3.1-8B  64K'),
            ('Qwen2 16K', 'Qwen2.5-7B  16K'), ('Qwen2 32K', 'Qwen2.5-7B  32K'), ('Qwen2 64K', 'Qwen2.5-7B  64K')]
    OB = json.load(open(f'{TW_}/finals_otherbench.json'))
    fams = ['HELMET recall', 'HELMET RAG', 'HELMET rerank', 'HELMET ICL', 'LongProc countdown', 'LB single-doc QA', 'LB summarization', 'LB few-shot', 'LB code']
    bl = sorted({k.rsplit(' ', 1)[1] for k in OB}, key=float)
    # scatter, every memory budget: x = memory (GiB), y = score; ours / knapsack / previous final side by side (user 11-11)
    C_K, C_P = '#7a7a7a', '#d4682a'
    # after the K-path fix (11-07): the full re-run (moo4_keep, Llama 16K / 32K), objective pick S0 judged by map_selector STEP=judge
    # (provisional: its seed-1 choice runs are incomplete) -> p2sel_moo4_keep_S0prov_Llama_judge.json
    JF = json.load(open(f'{TW_}/p2sel_moo4_keep_S0prov_Llama_judge.json'))['cells']
    C_F = '#123d73'
    sgn = lambda c: int(np.sign(c['mckp']['d'])) if c['mckp']['sig'] else 0
    panels = []
    for k, lab in rows:
        cs = sorted(J[k].items(), key=lambda t: float(t[0]))
        x = [float(b) for b, _ in cs]; o = [c['acc'] for _, c in cs]; sg = [sgn(c) for _, c in cs]
        fx = None
        if k in JF:
            fs = sorted(JF[k].items(), key=lambda t: float(t[0])); fx = ([float(b) for b, _ in fs], [c['acc'] for _, c in fs], [sgn(c) for _, c in fs], sg)
        panels.append((f'RULER  {lab}', x, o, [c['acc'] - c['mckp']['d'] for _, c in cs], [c['acc'] - c['prev']['d'] for _, c in cs], sg, fx))
    for e in fams:
        rs = [(float(b), OB[f'{e} {b}']) for b in bl if f'{e} {b}' in OB]
        sg = [1 if r['d_knap'][1] > 0 else (-1 if r['d_knap'][2] < 0 else 0) for _, r in rs]
        panels.append((e.replace('LB ', 'LongBench ').replace('LongProc countdown', 'LongProc (generation)') + '  (Llama 16K)',
                       [b for b, _ in rs], [r['ours'] for _, r in rs], [r['knap'] for _, r in rs], [r['prev'] for _, r in rs], sg, None))
    # Qwen3-8B finals (replaces Qwen2.5; 11-10 qwen3_finals.py, no previous final): RULER 16K from the per-example results (paired
    # bootstrap as map_selector's sig), the other families from finals_otherbench_qwen3.json
    sys.path.insert(0, TW_); from labset import ruler_per_ex
    QD = f'{AT}/2611101700_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_finals'
    QR = {}
    for r in csv.DictReader(open(f'{QD}/archs.csv')):
        b_, who = r['who'].split(':'); QR.setdefault(b_, {})[who] = ruler_per_ex(QD, 'm_ruler_a100', r['idx'], 16384, 0)
    def psig(p, q):
        ks = sorted(set(p) & set(q)); d = np.array([p[k] - q[k] for k in ks]) * 100; r_ = np.random.default_rng(0)
        lo, hi = np.percentile([d[r_.integers(len(d), size=len(d))].mean() for _ in range(2000)], [2.5, 97.5]); return 1 if lo > 0 else (-1 if hi < 0 else 0)
    qb = sorted((b_ for b_, v in QR.items() if v.get('ours') and v.get('knap')), key=float)
    panels.append(('RULER  Qwen3-8B  16K', [float(b_) for b_ in qb], [100 * np.mean(list(QR[b_]['ours'].values())) for b_ in qb],
                   [100 * np.mean(list(QR[b_]['knap'].values())) for b_ in qb], None, [psig(QR[b_]['ours'], QR[b_]['knap']) for b_ in qb], None))
    OQ = json.load(open(f'{TW_}/finals_otherbench_qwen3.json'))
    for e in ('HELMET recall', 'HELMET RAG', 'HELMET ICL', 'LB single-doc QA'):
        rs = sorted(((float(k.rsplit(' ', 1)[1]), v) for k, v in OQ.items() if k.rsplit(' ', 1)[0] == e), key=lambda t: t[0])
        panels.append((e.replace('LB ', 'LongBench ') + '  (Qwen3 16K)', [b_ for b_, _ in rs], [r['ours'] for _, r in rs], [r['knap'] for _, r in rs], None,
                       [1 if r['d_knap'][1] > 0 else (-1 if r['d_knap'][2] < 0 else 0) for _, r in rs], None))
    fig, ax = plt.subplots(4, 5, figsize=(22, 15))
    for a, (t, x, o, kn, pv, sg, fx) in zip(ax.flat, panels):
        a.plot(x, kn, '-', color=C_K, lw=1, alpha=0.5); a.scatter(x, kn, marker='s', s=34, color=C_K, zorder=3)
        if pv:
            a.plot(x, pv, '-', color=C_P, lw=1, alpha=0.5); a.scatter(x, pv, marker='^', s=40, color=C_P, zorder=3)
        else:
            pv = kn
        if fx:                                   # before the fix: hollow; after the fix: filled dark, and the +/- marks follow it
            a.plot(x, o, '-', color=C_B, lw=1, alpha=0.35); a.scatter(x, o, marker='o', s=46, facecolors='none', edgecolors=C_B, zorder=4)
            sg0 = sg; x, o, sg = fx[0], fx[1], fx[2]
            a.plot(x, o, '-', color=C_F, lw=1.6); a.scatter(x, o, marker='D', s=44, color=C_F, zorder=5)
            t = f'{t}\nafter fix: better {sum(v > 0 for v in sg)} / worse {sum(v < 0 for v in sg)};  before: {sum(v > 0 for v in sg0)} / {sum(v < 0 for v in sg0)}'
        else:
            a.plot(x, o, '-', color=C_B, lw=1.4, alpha=0.7); a.scatter(x, o, marker='o', s=46, color=C_B, zorder=4)
        top = max(max(o), max(kn), max(pv)); bot = min(min(o), min(kn), min(pv)); pad = 0.06 * (top - bot + 1e-9)
        for xi, oi, s in zip(x, o, sg):
            if s:
                a.text(xi, max(oi, top * 0 + oi) + pad, '+' if s > 0 else '−', ha='center', va='bottom', fontsize=13, fontweight='bold',
                       color=C_B if s > 0 else '#c0392b')
        a.set_ylim(bot - pad, top + 3 * pad)
        a.set_title(t if fx else f'{t}\nbetter {sum(s > 0 for s in sg)} / worse {sum(s < 0 for s in sg)} vs knapsack', fontsize=10, loc='left')
        a.grid(alpha=0.25); a.tick_params(labelsize=8.5)
    for a in ax[-1]:
        a.set_xlabel('memory (GiB)', fontsize=9.5)
    for a in ax[:, 0]:
        a.set_ylabel('score', fontsize=9.5)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], marker='o', color=C_B, ls='-', label='ours (hollow: before the K-path fix)'),
                        Line2D([], [], marker='D', color=C_F, ls='-', label='ours after the fix (Llama 16K / 32K re-run, provisional)'), Line2D([], [], marker='s', color=C_K, ls='-', label='knapsack (MCKP-FP16)'),
                        Line2D([], [], marker='^', color=C_P, ls='-', label='previous final'),
                        Line2D([], [], marker='$+$', color=C_B, ls='', ms=10, label='ours better than knapsack (paired 95% CI)'),
                        Line2D([], [], marker='$\u2212$', color='#c0392b', ls='', ms=10, label='ours worse')],
               loc='lower center', ncol=4, frameon=False, fontsize=10.5)
    fig.suptitle('Where we stand at every memory budget: Llama and Qwen3 win or tie most budgets; both lose HELMET recall at the tightest budget; Llama loses loose budgets (RULER 64K, LongBench code)',
                 fontsize=12.5, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0.045, 1, 0.97)); fig.savefig(f'{OUT_}/d1110_1_standing.png', dpi=150); plt.close(fig)

    # ---- 2. the one large miss
    m = 'Llama-3.1-8B-Instruct'; TG = 'awq_kivi_think_w234k234v234_g128r128_sk8'
    O = json.loads([r for r in csv.DictReader(open(f'{AT}/2611030000_{m}_{TG}_t16384_p2sel_moo4_jsdlog/archs.csv')) if r['idx'] == '0'][0]['arch_json'])
    T = json.loads([r for r in csv.DictReader(open(f'{AT}/2610120000_{m}_{TG}_t16384_gf3sel4_bo3_cov3_s128/archs.csv')) if r['idx'] == '1'][0]['arch_json'])
    PP = f'{AT}/2611072130_{m}_{TG}_t16384_pairswap/m_rot_a100'; KP = f'{AT}/2611080430_{m}_{TG}_t16384_kvinswap'
    sc = lambda p: 100 * np.mean(list(ex(p).values()))
    yO, yT, yOT = (sc(f'{PP}/ruler_{i}_len16384_s50/per_example_s0.jsonl') for i in (0, 7, 1))
    cuts = {int(r['part'].split('_')[-1]): sc(f"{KP}/m_rot_a100/ruler_{r['idx']}_len16384_s50/per_example_s0.jsonl")
            for r in csv.DictReader(open(f'{KP}/archs.csv')) if r['part'].startswith('KV_below')}
    NK = json.load(open(f'{TW_}/part_swap_newkv_judge.json'))['4.168']
    fig = plt.figure(figsize=(16, 5.6)); gs = fig.add_gridspec(1, 2, width_ratios=[1.5, 1], wspace=0.12)
    nl = len(O['p']['v']); a = fig.add_subplot(gs[:, 0]); cmk = plt.get_cmap('Greys')
    RW = [('v', O, 'ours', C_W), ('v', T, 'previous final', C_B), ('k', O, 'ours', C_W), ('k', T, 'previous final', C_B)]
    for i, (s_, h, lab, c) in enumerate(RW):
        y = 4.6 - i - (0.5 if i > 1 else 0); kept = 128 - np.array(h['p'][s_]); bits = [q[0] for q in h['q'][s_]]
        for l in range(nl):
            a.add_patch(Rectangle((l, y), 0.92, 0.85, color=cmk(0.05 + 0.75 * (128 - kept[l]) / 64), lw=0))
            a.text(l + 0.46, y + 0.42, str(bits[l]), ha='center', va='center', fontsize=7.5, color='white' if kept[l] <= 64 else '#222')
        a.text(-0.3, y + 0.42, f"{'value' if s_ == 'v' else 'key'} cache, {lab}", ha='right', va='center', fontsize=10, color=c)
    a.add_patch(Rectangle((15.95, 0.95), 5.05, 4.65, fill=False, ec='#b22', lw=1.5, ls='--')); a.text(18.5, 5.7, 'layers 16-20', ha='center', color='#b22', fontsize=9)
    for l in range(0, nl, 4):
        a.text(l + 0.46, 0.85, str(l), ha='center', va='top', fontsize=8, color='#666')
    a.text(nl / 2, 0.25, 'layer   (shade = channels kept: white 128, dark 64 of 128; number = cache bits)', ha='center', va='top', fontsize=9, color='#555')
    a.set_xlim(-9, nl + 0.2); a.set_ylim(-0.2, 6.0); a.axis('off')
    a.set_title(f'Same memory, same search loss (0.209 vs 0.211), RULER ours {yO:.1f} vs previous final {yT:.1f}:\nthe previous final keeps every value channel at layers 16, 18 (and 27); ours keeps half', loc='left', fontsize=10)
    a = fig.add_subplot(gs[:, 1]); cx = [0] + sorted(cuts) + [nl]; cy = [yO] + [cuts[c] for c in sorted(cuts)] + [yOT]
    a.plot(cx, cy, '-o', color='#444', ms=5); a.axvspan(16, 20, color='#999', alpha=0.15, lw=0)
    a.axhline(yO, color=C_W, ls=':', lw=1.2); a.axhline(yT, color=C_B, ls=':', lw=1.2)
    a.text(0.5, yO - 1.2, f'ours {yO:.1f}', color=C_W, va='top', fontsize=9); a.text(0.5, yT + 0.6, f'previous final {yT:.1f}', color=C_B, fontsize=9)
    a.plot([nl + 1.5], [NK['new']], marker='*', ms=15, color='#2a9d55'); a.text(nl + 2.4, NK['new'] - 1.0, f"ours, KV re-searched\nafter the fix: {NK['new']:.1f}", ha='right', va='top', fontsize=9, color='#2a9d55')
    a.set_xlim(-1, nl + 3); a.set_ylim(28, 50); a.set_xticks([0, 8, 16, 20, 24, 32])
    a.set_xlabel("previous final's KV cache used in layers 0 .. c-1 (weights stay ours)"); a.set_ylabel('RULER 16K (seed 0)')
    a.set_title('Swapping the cache layer by layer: the jump is at layers 16-20', loc='left', fontsize=10)
    fig.suptitle('The one large miss (Llama 16K, 4.168 GiB): ours drops value channels in middle layers; the cause was the K-path bug', fontsize=12, x=0.01, ha='left')
    fig.subplots_adjust(left=0.06, right=0.98, top=0.86, bottom=0.1); fig.savefig(f'{OUT_}/d1110_2_miss.png', dpi=150); plt.close(fig)

    # ---- 3. the K-path bug
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.6), gridspec_kw=dict(width_ratios=[1.5, 1]))
    a = ax[0]; a.axis('off'); a.set_xlim(-3.2, 9.2); a.set_ylim(-0.6, 3.5)
    for r_, (lab, own) in enumerate((('deployment\n(decode)', 'fp'), ('chunked prefill,\nbefore the fix', 'q'), ('chunked prefill,\nafter the fix', 'fp'))):
        y = 2.4 - r_ * 1.15
        a.text(-0.25, y + 0.3, lab, ha='right', va='center', fontsize=10)
        for b in range(6):
            q = b < 5 or own == 'q'
            a.add_patch(Rectangle((b * 1.25, y), 1.15, 0.6, color='#c9c9c9' if q else '#ffffff', ec='#555', lw=1, hatch='///' if (b == 5 and q) else None))
            a.text(b * 1.25 + 0.575, y + 0.3, '2-bit' if q else 'FP16', ha='center', va='center', fontsize=8.5, color='#b22' if (b == 5 and q) else '#333', bbox=dict(fc='white', ec='none', pad=0.5) if (b == 5 and q) else None)
        a.text(7.75, y + 0.3, 'as deployed' if own == 'fp' else 'keys look\ntoo costly', ha='left', va='center', fontsize=9, color='#2a9d55' if own == 'fp' else '#b22')
    a.text(2.5 * 1.25 + 0.575, 3.25, 'older key groups (128 tokens each)', ha='center', fontsize=9, color='#555')
    a.text(5 * 1.25 + 0.575, 3.25, 'current\nchunk', ha='center', fontsize=9, color='#555')
    a.set_title('Which keys the attention reads: before the fix, every chunk quantized its own keys before attending to them', loc='left', fontsize=10)
    a = ax[1]
    R = [('K 2-bit vs attention 3-bit', 2.17, 0.51, None), ('K pruned 64 vs V pruned 64', 3.30, 0.62, 0.61)]
    for i, (lab, b_, f_, r_) in enumerate(R):
        y = len(R) - 1 - i; a.plot([b_, f_], [y, y], color='#bbb', lw=2, zorder=1)
        a.scatter([b_], [y], s=70, color='#b22', zorder=2, label='loss before the fix' if i == 0 else None)
        a.scatter([f_], [y], s=70, color='#2a9d55', zorder=2, label='loss after the fix' if i == 0 else None)
        a.text(b_, y + 0.18, f'{b_:.2f}', ha='center', fontsize=9, color='#b22'); a.text(f_, y + 0.18, f'{f_:.2f}', ha='center', fontsize=9, color='#2a9d55')
        if r_:
            a.scatter([r_], [y - 0.12], marker='|', s=200, color='#333', zorder=3, label='RULER 16K'); a.text(r_ + 0.06, y - 0.4, f'RULER {r_:.2f}', fontsize=9)
    a.axvline(1, color='#999', ls=':', lw=1); a.set_yticks(range(len(R))); a.set_yticklabels([r[0] for r in R][::-1]); a.set_ylim(-0.7, len(R) - 0.4)
    a.set_xlabel('price ratio (damage per GB saved, first over second); 1 = equal'); a.legend(frameon=False, loc='lower right', fontsize=9)
    a.set_title('So the loss over-priced keys, and the search\npruned values instead', loc='left', fontsize=10)
    fig.suptitle('The K-path bug (found 11-07): chunked evaluation charged key compression about 4x too much (K 2-bit: 34.0 -> 8.0 x1e-3 of loss)', fontsize=12, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(f'{OUT_}/d1110_3_kpath.png', dpi=150); plt.close(fig)

    # ---- 4. the metric hunt
    MET = [('lens_box', 'J', 'current loss: output JSD to FP16'), ('lens_box', 'G', 'logit lens (every layer read out)'),
           ('route_box', 'G', 'attention routing change'), ('routeC_box', 'G', 'loss + routing'),
           ('routeW_box', 'G', 'routing, head-Fisher weighted (S)'), ('value_box', 'G', 'value-side change'), ('fmat_box', 'G', 'value side, Fisher matrix')]
    CELLS = [('Llama-3.1-8B-Instruct 16384', 'Llama\n16K'), ('Llama-3.1-8B-Instruct 32768', 'Llama\n32K'), ('Qwen2.5-7B-Instruct 16384', 'Qwen2.5\n16K'), ('Qwen2.5-7B-Instruct 32768', 'Qwen2.5\n32K')]
    fig, ax = plt.subplots(1, 3, figsize=(22, 5.6), gridspec_kw=dict(width_ratios=[1.15, 1, 0.8]))
    a = ax[0]; a.axis('off'); a.set_xlim(-4.6, len(CELLS) + 0.2); a.set_ylim(-0.4, len(MET) + 1.0)
    cm = plt.get_cmap('Blues'); base = json.load(open(f'{TW_}/lens_box.json'))
    for i, (f, k, lab) in enumerate(MET):
        d = json.load(open(f'{TW_}/{f}.json')); y = len(MET) - 1 - i
        a.text(-0.15, y + 0.45, lab, ha='right', va='center', fontsize=10, fontweight='bold' if i in (0, 4) else 'normal')
        for j, (c, _) in enumerate(CELLS):
            v = d[c][k]; j0 = base[c]['J']; col = cm(0.15 + 0.8 * (v - 0.35) / 0.6)
            a.add_patch(Rectangle((j, y), 0.94, 0.9, color=col, lw=0))
            a.text(j + 0.47, y + 0.45, f'{v:.2f}', ha='center', va='center', fontsize=10, color='white' if v > 0.7 else '#222',
                   fontweight='bold' if (i and v > j0) else 'normal')
    for j, (_, lab) in enumerate(CELLS):
        a.text(j + 0.47, len(MET) + 0.1, lab, ha='center', va='bottom', fontsize=9.5)
    a.set_title('Share of clear equal-memory pairs a metric orders like RULER (0.5 = coin flip; bold = above the current loss)', loc='left', fontsize=10)
    a = ax[1]; P = [json.loads(l) for l in open(f'save/vattr/{m}_path.jsonl')]; G = [r for r in P if r['label'].startswith('gov')]
    TV = np.mean([r['TV'] for r in G], 0); SV = np.mean([r['SV'] for r in G], 0); xl = np.arange(len(TV))
    a.plot(xl, TV / TV[0], '-o', ms=3, color='#333', label='real damage to the answers (KL to FP16)')
    a.plot(xl[:-1], (SV / SV[0])[:-1], '-o', ms=3, color=C_W, label='what metric S charges for it')
    a.set_yscale('log'); a.axhline(1, color='#999', lw=0.8, ls=':')
    a.set_xlabel('layer whose dropped value channels are removed (one at a time)'); a.set_ylabel('relative to layer 0 (log)')
    a.legend(frameon=False, loc='lower left', fontsize=9)
    a.set_title(f'Why S was withdrawn: real damage stays level with depth,\nthe charge falls about {SV[0] / SV[-2]:.0f}-fold (Llama, search documents)', loc='left', fontsize=10)
    # (c) metric R (copy selectivity, 11-11): gate F = share of decided finals cells whose winner the metric picks (twin/copysel_an.json)
    a = ax[2]; CS = json.load(open(f'{TW_}/copysel_an.json'))
    ROWS = [('Llama-3.1-8B-Instruct', 'F_all', 'Llama, all families'), ('Llama-3.1-8B-Instruct', 'F_primary', 'Llama, without LB code'),
            ('Qwen3-8B', 'F_primary', 'Qwen3, without LB code')]
    for i, (m, f, lab) in enumerate(ROWS):
        y = len(ROWS) - 1 - i; F = CS[m][f]
        a.plot([F['J']['share']], [y + 0.12], 'o', ms=10, color='#333', label='current loss J' if i == 0 else None)
        a.plot([F['Rl']['share']], [y - 0.12], 'D', ms=9, color=C_F, label='metric R (copy selectivity)' if i == 0 else None)
        a.text(0.02, y + 0.33, lab, fontsize=9.5)
    a.axvline(0.5, color='#999', lw=0.8, ls=':'); a.set_xlim(0, 1); a.set_ylim(-0.6, len(ROWS) - 0.3); a.set_yticks([])
    a.set_xlabel('share of decided finals cells where the metric picks the winner'); a.legend(frameon=False, loc='lower right', fontsize=9)
    g = {m: CS[m]['G']['knap+oursattn Rl'] for m in CS}
    a.set_title('Metric R (11-11): sees the recall damage J misses\n(knap + our attention: R up, CI ' + ', '.join(f'{k.split("-")[0]} [{v[1]:+.3f}, {v[2]:+.3f}]' for k, v in g.items())
                + '),\nbut picks finals winners worse than J -> dropped', loc='left', fontsize=10)
    fig.suptitle('The metric hunt (11-06 .. 11-11): 10+ readings tried; S withdrawn (blind to deep layers), R dropped (fails the finals test)', fontsize=12, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(f'{OUT_}/d1110_4_metric.png', dpi=150); plt.close(fig)

    # ---- 5. why we lose recall at the tightest budget (11-11): causal swap (Qwen3, HELMET json_kv, kv_anatomy.json), where the retrieval
    # heads look (tests/far_read.py copy, save/awq_table/2611111400_copy, copy_an.py's 16 heads and later answer tokens), real outputs
    KA = json.load(open(f'{TW_}/kv_anatomy.json')); CB = f'{AT}/2611111400_copy'
    fig = plt.figure(figsize=(17, 8.6)); gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.35], height_ratios=[1, 0.62])
    a = fig.add_subplot(gs[0, 0])
    arms = [('knap', 'knapsack'), ('knap+oursV', 'knapsack + our V cache'), ('ours+knapK', 'ours + knapsack K cache'),
            ('knap+oursattn', 'knapsack + our attention weights'), ('ours', 'ours'), ('ours+knapmlp', 'ours + knapsack MLP weights')]
    for i, (k, lab) in enumerate(arms):
        v = sum(r['score'] >= 1 for r in KA[f'Qwen3 4.548:{k}']); y = len(arms) - 1 - i
        col = C_B if k == 'ours' else C_K if k == 'knap' else (C_W if k == 'knap+oursattn' else '#9db8d9')
        a.hlines(y, 0, v, color='#dddddd', lw=1); a.scatter(v, y, s=110, color=col, zorder=3); a.text(v + 1, y, f'{v}', va='center', fontsize=10)
    a.set_yticks(range(len(arms))); a.set_yticklabels([l for _, l in arms][::-1], fontsize=10); a.set_xlim(0, 50)
    a.set_xlabel('HELMET key-value recall: answers right (of 50)')
    a.set_title('Swap one part at a time (Qwen3, 4.55 GiB):\nonly our ATTENTION WEIGHTS bring the knapsack down to ours', loc='left', fontsize=10.5)
    a = fig.add_subplot(gs[0, 1])
    def comp(m, i):
        z = np.load(f'{CB}/{m}/{i}.npz'); R_ = json.loads(str(z['rows'])); n = np.array([len(r['lp']) for r in R_])
        return (z['Mm'] * n[:, None, None, None] - z['M0']) / np.maximum(n - 1, 1)[:, None, None, None]
    yl = []; y = 0
    for m, b_, nm in [('Qwen3-8B', '4.548', 'Qwen3'), ('Llama-3.1-8B-Instruct', '4.168', 'Llama')]:
        ref = np.load(f'{CB}/{m}/reference.npz')['Mm']; tvm = ref[..., 1].mean(0)
        top = np.dstack(np.unravel_index(np.argsort(-tvm, None)[:16], tvm.shape))[0]
        for i, lab in [('reference', 'FP16'), (f'{b_}_knap', 'knapsack'), (f'{b_}_knap+oursattn', 'knapsack + our attention W'), (f'{b_}_ours', 'ours')]:
            Ml = comp(m, i); h = lambda c: Ml[:, top[:, 0], top[:, 1], c].mean()
            part = [h(1), h(3), h(2) + h(4) + h(5)]; part.append(1 - sum(part)); x0 = 0
            for v, col in zip(part, ['#2e8b57', '#d1495b', '#8aa1b1', '#e6e6e6']):
                a.barh(y, v, left=x0, color=col, height=0.72, edgecolor='white', lw=1.5); x0 += v
            a.text(part[0] / 2, y, f'{part[0]:.2f}', ha='center', va='center', color='white', fontsize=9.5, fontweight='bold')
            a.text(part[0] + part[1] / 2, y, f'{part[1]:.2f}', ha='center', va='center', color='white', fontsize=9.5)
            yl.append((y, f'{nm}  {lab}')); y -= 1
        y -= 0.6
    a.set_yticks([t[0] for t in yl]); a.set_yticklabels([t[1] for t in yl], fontsize=10); a.set_xlim(0, 1)
    a.set_xlabel('share of attention of the 16 retrieval heads while the answer is copied')
    a.legend(handles=[Patch(color='#2e8b57', label='the asked value'), Patch(color='#d1495b', label="other entries' values"),
                      Patch(color='#8aa1b1', label='keys'), Patch(color='#e6e6e6', label='rest')], ncol=4, frameon=False, fontsize=9.5,
             loc='upper center', bbox_to_anchor=(0.5, -0.12))
    a.set_title('Mechanism: the retrieval heads lose SELECTIVITY: attention drifts from the asked value\nto look-alike values (our q / o projections at 2 bits)', loc='left', fontsize=10.5)
    a = fig.add_subplot(gs[1, :]); a.axis('off')
    a.text(0, 0.97, 'Real outputs (same prompt; green = matches the right value, red = wrong):', fontsize=10.5, va='top')
    yy = 0.74
    for mm, b_ in [('Qwen3', '4.548'), ('Llama', '4.168')]:
        o_, k_ = KA[f'{mm} {b_}:ours'], KA[f'{mm} {b_}:knap']
        cand = [j for j, (x, z) in enumerate(zip(o_, k_)) if z['k'] == 'right' and x['k'] != 'right' and x['pre'] >= 8]
        j = max(cand, key=lambda j: sum(c != g for c, g in zip(o_[j]['text'][:36], k_[j]['text'][:36])))   # the clearest drift
        gold = k_[j]['text'][:36]
        for lab, t in [('right value', gold), ('ours', o_[j]['text'].split('\n')[0][:36])]:
            a.text(0, yy, f'{mm} {lab:>11s}', fontsize=10, family='monospace', va='center', color='#555')
            for c_i, ch in enumerate(t):
                ok = c_i < len(gold) and ch == gold[c_i]
                a.text(0.12 + c_i * 0.0085, yy, ch, fontsize=10.5, family='monospace', va='center', color='#2e8b57' if ok else '#c0392b',
                       fontweight='normal' if ok else 'bold')
            yy -= 0.15
        yy -= 0.07
    a.text(0.6, 0.62, 'The model finds the right entry\n(the first characters are right), then the copy\ndrifts into invented or repeated characters.\n'
           'Swapping only the K / V cache does not fix it\n(Qwen3 +5 / +2 of 15 items; Llama not causal either).', fontsize=10, va='top', color='#333')
    fig.suptitle('Why we lose recall at the tightest budget, on both models: our search puts too many query / output projections at 2 bits', fontsize=12.5, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(f'{OUT_}/d1110_5_recall.png', dpi=150); plt.close(fig)
    # ---- 6. keep / above-teacher split (11-12 04:42, twin/keepfix.json): (a) Qwen3 4.953 trec_coarse items by FP16's own answer,
    # (b) every significant finals difference (16K, both models, both baselines) by family and kind
    fig = plt.figure(figsize=(17, 6.2)); gs = fig.add_gridspec(1, 2, width_ratios=[0.8, 1.2])
    a = fig.add_subplot(gs[0, 0])
    FQ = 'save/awq_table/2611101700_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_finals'
    hl = lambda p: {x['input_sha256']: x['score'] >= 1 for x in map(json.loads, open(p))}
    fp = hl('save/awq_table/2611050500_Qwen3-8B_axis_impact/m_helmet16k_a5000/helmet_0_len16384/icl_trec_coarse.jsonl')
    idx = {r['who']: r['idx'] for r in csv.DictReader(open(f'{FQ}/archs.csv'))}
    arms = [('FP16 (no quantization)', fp)] + [(lab, hl(f"{FQ}/m_helmet50_a100/helmet_{idx['4.953:' + w]}_len16384/icl_trec_coarse.jsonl"))
                                               for w, lab in (('ours', 'ours'), ('knap', 'knapsack'))]
    for y, (lab, S) in enumerate(arms[::-1]):
        ix = [k for k in S if k in fp]; kept = sum(S[k] and fp[k] for k in ix); fixed = sum(S[k] and not fp[k] for k in ix)
        a.barh(y, kept, color=C_B, height=0.6, edgecolor='white', lw=2); a.barh(y, fixed, left=kept, color='#f2b134', height=0.6, edgecolor='white', lw=2)
        a.text(kept / 2, y, f'{kept}', ha='center', va='center', color='white', fontweight='bold')
        if fixed: a.text(kept + fixed / 2, y, f'{fixed}', ha='center', va='center', color='#222', fontweight='bold')
        a.text(kept + fixed + 0.6, y, f'{kept + fixed} / {len(ix)}', va='center', fontsize=10)
    a.set_yticks(range(3)); a.set_yticklabels([l for l, _ in arms][::-1], fontsize=10.5); a.set_xlim(0, 55)
    a.set_xlabel('HELMET trec_coarse (Qwen3, 4.95 GiB): answers right (of 50)')
    a.legend(handles=[Patch(color=C_B, label="right where FP16 is right (KEEP)"), Patch(color='#f2b134', label="right where FP16 is WRONG (ABOVE the teacher)")],
             frameon=False, fontsize=9.5, loc='upper center', bbox_to_anchor=(0.5, -0.13), ncol=1)
    a.set_title('The ICL "loss" at 4.95 GiB is the knapsack beating FP16:\nboth keep FP16\'s right answers; the knapsack also fixes its errors', loc='left', fontsize=10.5)
    a = fig.add_subplot(gs[0, 1])
    KF = [r for r in json.load(open(f'{TW_}/keepfix.json')) if r['kind']]
    fl = ['Recall', 'Re-rank', 'RAG', 'ICL', 'Single-doc QA', 'Few-shot', 'Summarization', 'Code']
    yl = []; y = 0
    for m, nm in (('Llama', 'Llama'), ('Qwen3', 'Qwen3')):
        for f in fl:
            c = {k: sum(r['model'].startswith(m) and r['family'] == f and r['kind'] == k for r in KF)
                 for k in ('FIDELITY loss', 'ABOVE-TEACHER loss', 'FIDELITY win', 'ABOVE-TEACHER win')}
            if not sum(c.values()): continue
            a.barh(y, -c['FIDELITY loss'], color='#c0392b', height=0.7, edgecolor='white')
            a.barh(y, -c['ABOVE-TEACHER loss'], left=-c['FIDELITY loss'], color='#f1a9a0', height=0.7, edgecolor='white', hatch='//')
            a.barh(y, c['FIDELITY win'], color='#1b8a5a', height=0.7, edgecolor='white')
            a.barh(y, c['ABOVE-TEACHER win'], left=c['FIDELITY win'], color='#a8dbc2', height=0.7, edgecolor='white', hatch='//')
            yl.append((y, f'{nm}  {f}')); y -= 1
        y -= 0.7
    a.axvline(0, color='#555', lw=1)
    a.set_yticks([t[0] for t in yl]); a.set_yticklabels([t[1] for t in yl], fontsize=10)
    a.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{abs(int(v))}'))
    a.set_xlabel('significant cells (budget x baseline, paired 95% CI):  <- ours loses    |    ours wins ->')
    nl = {m: (sum(r['model'].startswith(m) and r['kind'] == 'FIDELITY loss' for r in KF), sum(r['model'].startswith(m) and r['kind'].endswith('loss') for r in KF)) for m in ('Llama', 'Qwen3')}
    a.legend(handles=[Patch(color='#c0392b', label='loss in KEEP (fidelity: the method target)'), Patch(facecolor='#f1a9a0', hatch='//', label='loss only ABOVE the teacher'),
                      Patch(color='#1b8a5a', label='win in KEEP'), Patch(facecolor='#a8dbc2', hatch='//', label='win only above the teacher')],
             frameon=False, fontsize=9.5, loc='lower left', ncol=1)
    a.set_title(f"Every significant finals difference, split: fidelity losses Llama {nl['Llama'][0]} of {nl['Llama'][1]}, "
                f"Qwen3 {nl['Qwen3'][0]} of {nl['Qwen3'][1]}\n(the rest no FP16-fidelity search loss can target)", loc='left', fontsize=10.5)
    fig.suptitle('About a third of our losses are the baseline beating the unquantized model; the method target narrows to code and lowest-budget recall',
                 fontsize=12.5, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(f'{OUT_}/d1110_6_keep.png', dpi=150); plt.close(fig)
    # ---- 7. allocation pattern of the finals (11-12 09:09): numel-weighted W bits per depth third, ours vs knapsack, every budget;
    # attention (q / k / v / o) over all layers, MLP (gate / up / down) in the first and last third
    fig, ax = plt.subplots(2, 3, figsize=(16, 7.6), sharex='row')
    FL_ = 'save/awq_table/2611061620_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_finals'
    for row, (nm, F_, I_) in enumerate((('Llama-3.1-8B', FL_, 14336), ('Qwen3-8B', FQ, 12288))):
        ne = {'self_attn.q_proj': 4096 * 4096, 'self_attn.k_proj': 4096 * 1024, 'self_attn.v_proj': 4096 * 1024, 'self_attn.o_proj': 4096 * 4096,
              'mlp.gate_proj': 4096 * I_, 'mlp.up_proj': 4096 * I_, 'mlp.down_proj': 4096 * I_}
        P = {}
        for r in csv.DictReader(open(f'{F_}/archs.csv')):
            b, w = r['who'].split(':')
            if w not in ('ours', 'knap'): continue
            W = json.loads(r['arch_json'])['q']['w']; th = np.array_split(np.arange(len(W['mlp.up_proj'])), 3)
            avg = lambda ks, ix: sum(ne[k] * W[k][i] for k in ks for i in ix) / sum(ne[k] for k in ks for i in ix)
            at, ml = [k for k in ne if 'attn' in k], [k for k in ne if 'mlp' in k]
            P[(float(b), w)] = (avg(at, range(len(W['mlp.up_proj']))), avg(ml, th[0]), avg(ml, th[2]))
        bs = sorted({b for b, _ in P})
        for col, t in enumerate(('attention W, all layers', 'MLP W, first third of layers', 'MLP W, last third of layers')):
            a = ax[row, col]
            for w, c, mk, lab in (('ours', C_B, 'o', 'ours'), ('knap', C_K, 's', 'knapsack (MCKP-FP16)')):
                a.plot(bs, [P[(b, w)][col] for b in bs], '-', marker=mk, color=c, lw=1.6, ms=6, label=lab)
            n_lo = sum(P[(b, 'ours')][col] < P[(b, 'knap')][col] - 1e-9 for b in bs)
            a.set_title(f'{nm}: {t}\nours lower at {n_lo} / {len(bs)} budgets', loc='left', fontsize=10.5)
            a.set_ylabel('mean weight bits' if col == 0 else ''); a.grid(alpha=0.25)
            if row == 1: a.set_xlabel('memory budget (GiB)')
    ax[0, 0].legend(frameon=False, fontsize=10, loc='upper left')
    fig.suptitle('Our search spends fewer bits on attention on both models, and moves MLP bits from late to early layers (Llama at every budget, Qwen3 below 5.4 GiB)',
                 fontsize=12.5, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(f'{OUT_}/d1110_7_alloc.png', dpi=150); plt.close(fig)
    # ---- 8. MLP-placement swap (11-12 10:17 / 11:18, jobs 1389540-): Llama HELMET 50 per task, the four arms at each budget, absolute scores
    SW_ = 'save/awq_table/2611120900_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_swapmlp'
    R8 = {}
    for r in csv.DictReader(open(f'{SW_}/archs.csv')):
        f = f"{SW_}/m_helmet50_a100/helmet_{r['idx']}_len16384/result.json"
        if os.path.exists(f): R8[tuple(r['who'].split(':'))] = json.load(open(f))
    bs = sorted({float(b) for b, _ in R8}); bk = {float(b): b for b, _ in R8}
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.2))
    ARM8 = (('ours', C_B, 'o', '-', 'ours'), ('ours+knapmlp', C_B, 'o', ':', "ours with knapsack's MLP bits"),
            ('knap', C_K, 's', '-', 'knapsack (MCKP-FP16)'), ('knap+oursmlp', C_K, 's', ':', "knapsack with ours' MLP bits"))
    for a, (key, t) in zip(ax, (('json_kv', 'Recall (json_kv): right answers of 50'), ('ICL', 'ICL (4 tasks): mean score'))):
        for j, (w, c, mk, ls, lab) in enumerate(ARM8):
            xs = [b for b in bs if (bk[b], w) in R8]
            ys = [R8[(bk[b], w)][key] / (2 if key == 'json_kv' else 1) for b in xs]
            a.plot([x + (j - 1.5) * 0.012 for x in xs], ys, ls, marker=mk, color=c, mfc=c if ls == '-' else 'white', mew=1.6, lw=1.5, ms=7, label=lab)
        a.set_xticks(bs); a.set_xticklabels([bk[b] for b in bs]); a.set_xlabel('memory budget (GiB)'); a.grid(alpha=0.25)
        a.set_title(f'Llama-3.1-8B, HELMET 16K: {t}', loc='left', fontsize=10.5)
    ax[0].legend(frameon=False, fontsize=9.5, loc='lower right')
    fig.suptitle("Swapping only the MLP bits moves the recall win: ours' MLP placement carries it at 4.347 and 4.527 GiB, not the 4.168 loss",
                 fontsize=12.5, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig(f'{OUT_}/d1110_8_swapmlp.png', dpi=150); plt.close(fig)
    # ---- 9. the two K paths (11-12 20:10, pathJ jobs pJold / pJnew): mean log J of ours and the knapsack at every budget,
    # measured in one job per path on the same 16 documents (A100); absolute values per arm, no differences
    PJ_ = 'save/awq_table/2611121700_pathJ'
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.2))
    for a, (m_, nm) in zip(ax, (('Llama-3.1-8B-Instruct', 'Llama-3.1-8B'), ('Qwen3-8B', 'Qwen3-8B'))):
        Jp = {p: {x['id']: float(np.log(np.array(x['J'])).mean()) for f in glob.glob(f'{PJ_}/{m_}_{p}/shard*.jsonl') for x in map(json.loads, open(f))}
              for p in ('old', 'new')}
        key = lambda i: i.split(':')[1]
        bs = sorted({key(i) for i in Jp['new'] if i.split(':')[0] in ('fin', 'swap') and i.endswith(':ours')}, key=float)
        get = lambda p, b, w: Jp[p].get(f'fin:{b}:{w}', Jp[p].get(f'swap:{b}:{w}'))
        for p, ls, pl in (('old', ':', 'old K path (ours was chosen on it)'), ('new', '-', 'corrected K path')):
            for w, c, mk, wl in (('ours', C_B, 'o', 'ours'), ('knap', C_K, 's', 'knapsack')):
                a.plot([float(b) for b in bs], [get(p, b, w) for b in bs], ls, marker=mk, color=c, mfc=c if p == 'new' else 'white',
                       mew=1.5, lw=1.6, ms=6, label=f'{wl}, {pl}')
        a.set_xlabel('memory budget (GiB)'); a.set_ylabel('search loss J (mean log JSD, 16 documents)' if a is ax[0] else ''); a.grid(alpha=0.25)
        a.set_title(f'{nm}', loc='left', fontsize=11)
    ax[0].legend(frameon=False, fontsize=9.5, loc='upper right')
    fig.suptitle('Ours was optimised on the old K path: there it beats the knapsack by a wide margin on Qwen3; on the corrected path the gap shrinks or vanishes',
                 fontsize=12, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig(f'{OUT_}/d1110_9_kpaths.png', dpi=150); plt.close(fig)
    # ---- 10. K bits (11-12 21:15 / 22:17): RULER multikey_3 against the number of 2-bit K layers (Llama, every RULER row of the two
    # archive selections + the K-swap arms), and per-token JSD by how far back the label last occurred (tokc 1397177/78) — absolute values
    T_ = 'save/awq_table/2611030000_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_'
    SRC10 = (('old-path selection (ours)', f'{T_}p2sel_moo4_jsdlog', C_B, 'o'), ('corrected-path selection', f'{T_}p2sel_moo4_keep', '#d95f02', 'D'),
             ('K-swap arms (4.168 / 4.347)', 'save/awq_table/2611121800_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_kswap', C_K, 's'))
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.2), gridspec_kw=dict(width_ratios=(1.3, 1, 1)))
    for lab, d, c, mk in SRC10:
        pts = []
        for r in csv.DictReader(open(f'{d}/archs.csv')):
            f = f"{d}/m_rot_a100/ruler_{r['idx']}_len16384_s50/per_example_s0.jsonl"
            if not os.path.exists(f): continue
            n2 = sum(x[0] == 2 for x in json.loads(r['arch_json'])['q']['k'])
            xs = [x['score'] for x in map(json.loads, open(f)) if x['task'] == 'niah_multikey_3']
            pts.append((n2, 100 * np.mean(xs)))
        pts = np.array(pts)
        ax[0].scatter(pts[:, 0], pts[:, 1], marker=mk, s=60, color=c, edgecolor='white', lw=0.8, alpha=0.85, label=f'{lab} ({len(pts)})')
    ax[0].set_xlabel('number of K-cache layers at 2 bits (of 32)'); ax[0].set_ylabel('RULER 16K niah_multikey_3 (% right)')
    ax[0].set_title('Llama-3.1-8B: exact copy collapses once many K layers are 2-bit', loc='left', fontsize=10.5)
    ax[0].legend(frameon=False, fontsize=9, loc='upper right'); ax[0].grid(alpha=0.25)
    TT = {}
    for f in glob.glob('save/awq_table/2611122130_tokclass_J/Llama-3.1-8B-Instruct/shard*.jsonl'):
        for x in map(json.loads, open(f)): TT[x['id'].split(':', 1)[1]] = np.array(x['T'])
    CL10 = ('never seen', '1-128 back', '129-2048 back', '> 2048 back')
    for a, arms, t in ((ax[1], (('4.347:corr', '#d95f02', 'D', 'corrected pick (K 2.09 bits)'), ('4.347:corr+oldqk', C_B, 'o', '+ old K bits (RULER multikey_3 14 -> 36)')),
                        'K bits at 4.347: J improves every token class alike'),
                       (ax[2], (('5.065:ours', C_B, 'o', 'ours'), ('5.065:ours+knapmlp', C_K, 's', "+ knapsack's MLP (code +4.7 on LongBench)")),
                        'MLP placement at 5.065: J worsens every class alike')):
        for k, c, mk, lab in arms:
            if k not in TT: continue
            v = TT[k][:, :, 1].sum(0) / TT[k][:, :, 0].sum(0)
            a.plot(range(4), v, '-', marker=mk, color=c, lw=1.6, ms=7, label=lab)
        a.set_xticks(range(4)); a.set_xticklabels(CL10, fontsize=9); a.set_xlabel('where the token last occurred in the document')
        a.set_ylabel('JSD per token (16 search documents)' if a is ax[1] else ''); a.grid(alpha=0.25)
        a.set_title(t, loc='left', fontsize=10.5); a.legend(frameon=False, fontsize=9, loc='lower right')
    fig.suptitle('Benchmarks pay sharply for 2-bit K layers, but no class of prose token in the search loss sees it: J is blind, not diluted',
                 fontsize=12.5, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig(f'{OUT_}/d1110_10_kbits.png', dpi=150); plt.close(fig)
    # ---- 11. Above FP16 / drops with more memory (11-12 23:41-23:47): finals' family macro (HELMET + LongBench 16K) per budget
    # against the FP16 line (twin/nonmono.json, twin/above_fp16.json) — absolute values per method; hollow = significant drop end
    NM_, AB_ = json.load(open(f'{TW_}/nonmono.json')), json.load(open(f'{TW_}/above_fp16.json'))
    P11 = (('Llama-3.1-8B-Instruct', 'ICL'), ('Llama-3.1-8B-Instruct', 'Code'), ('Qwen3-8B', 'ICL'), ('Qwen3-8B', 'Re-rank'))
    fig, ax = plt.subplots(1, 4, figsize=(19, 4.8))
    for a, (m_, fam) in zip(ax, P11):
        for w, c, mk, wl in (('ours', C_B, 'o', 'ours'), ('knap', C_K, 's', 'knapsack'), ('prev', '#2ca25f', '^', 'previous final')):
            r = NM_[m_].get(f'{w}:{fam}')
            if not r: continue
            x, y = [float(b) for b in r['budgets']], r['score']
            a.plot(x, y, '-', marker=mk, color=c, lw=1.4, ms=6, label=wl)
            ends = {d[1] for d in r['drops']}
            for xi, yi, b in zip(x, y, r['budgets']):
                if b in ends: a.plot(xi, yi, marker=mk, ms=11, mfc='none', mec='#c0392b', mew=1.6)
        a.axhline(AB_[m_][fam]['fp16'], color='k', ls='--', lw=1.2, label='FP16 (unquantized)')
        a.set_title(f"{m_.split('-Instruct')[0]} — {fam}", loc='left', fontsize=11); a.set_xlabel('memory budget (GiB)'); a.grid(alpha=0.25)
    ax[0].set_ylabel('family score (HELMET + LongBench 16K)'); ax[0].legend(frameon=False, fontsize=9, loc='lower right')
    fig.suptitle('ICL / Llama code: above about 4.9 GiB every method scatters around FP16, often above it, and "more memory, lower score" (red rings) hits all methods; Qwen3 re-rank stays below FP16',
                 fontsize=12.5, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(f'{OUT_}/d1110_11_fp16.png', dpi=150); plt.close(fig)

    # 12 — search-metric scorecard (11-13 03:25-05:59): every candidate on the registered mixed-config checks
    # (sign of the paired effect: right = CI below 0, wrong = CI above 0) + finals keep / fix sign agreement
    LP_ = json.load(open(f'{TW_}/logitP_read.json')); JC_ = json.load(open(f'{TW_}/jp_combo.json'))
    JW_, GR_, C3_, EC_, PD_, E2_ = (json.load(open(f'{TW_}/{f}.json')) for f in ('jw_combo', 'gold_read', 'combo3b', 'e_combo', 'priorD_read', 'e2_combo'))
    rows_ = [('J (current: prose JSD)', LP_['J'], LP_['J']['agree'][0]), ('P (attention-logit precision)', LP_['snr'], LP_['snr']['agree'][0]),
             (f"J + P (w = {JC_['wstar']})", JC_['C'], JC_['C']['agree'][0]), (f"J_W + P (J weights only, w = {JW_['wstar']})", JW_['C'], JW_['C']['agree'][0]),
             ('G (gold-answer NLL on tasks)', GR_['G'], GR_['G']['agree'][0]),
             (f"P + G ({C3_['P+G']['w'][1]:.1f} / {C3_['P+G']['w'][2]:.1f}, best combination)", C3_['P+G'], C3_['P+G']['agree']),
             ('D (context-information loss)', PD_['rel'], PD_['rel']['agree'][0]),
             ('E (P + code-onset NLL, 0.5 / 0.5)', EC_, EC_['agree']), ("E' (P + D, 0.5 / 0.5)", E2_, E2_['agree'])]
    # SV on a real stage-2 archive box (PROJECT.md 11-13 18:06 registered, 19:11 interim; same reading as the other
    # session's boxfront.py): every config's corrected J (16 documents) and logit P, both memory-adjusted by the in-box
    # slope; the (adj ln J, adj P) Pareto front is what SV would score with G (selection cost = front size x 7 min)
    def _psnr(x): return float(np.mean([np.mean([np.log(max(np.array(s)[0].sum(), 1e-12) / max(np.array(s)[1].sum(), 1e-12)) for s in d if s is not None]) for d in x['LG']]))
    BX_ = {}
    for mb_ in ('Llama-3.1-8B-Instruct', 'Qwen3-8B'):
        C_ = {c['id']: c for c in json.load(open(f'{TW_}/boxP_plan_{mb_}.json'))['configs']}; R_ = {}
        for f_ in glob.glob(f'save/awq_table/2611131800_boxP/{mb_}/shard*.jsonl'):
            for l_ in open(f_):
                x_ = json.loads(l_); R_[x_['id']] = (C_[x_['id']]['mem'], float(np.mean(np.log(np.clip(x_['J'], 1e-6, None)))), _psnr(x_), int(x_['id'].split(':')[2]))
        M_, J_, P_, rk_ = (np.array(v) for v in zip(*R_.values()))
        aj_ = J_ - np.polyfit(M_, J_, 1)[0] * (M_ - M_.mean()); ap_ = P_ - np.polyfit(M_, P_, 1)[0] * (M_ - M_.mean())
        fr_ = [a for a in range(len(M_)) if not any((aj_[b] <= aj_[a]) and (ap_[b] <= ap_[a]) and ((aj_[b] < aj_[a]) or (ap_[b] < ap_[a])) for b in range(len(M_)))]
        BX_[mb_] = dict(aj=aj_, ap=ap_, rk=rk_, fr=fr_, n=len(M_), N=len(C_), box=list(C_)[0].split(':')[1])
    fig, ax = plt.subplots(1, 4, figsize=(25, 6.6), gridspec_kw={'width_ratios': [1, 1, 0.9, 1.05]})
    for a_, (mb_, B_) in zip(ax[:2], BX_.items()):
        a_.scatter(B_['aj'], B_['ap'], s=14, color='#bdbab3', label=f"archive configs ({B_['n']} / {B_['N']} read)")
        fo_ = sorted(B_['fr'], key=lambda i: B_['aj'][i])
        a_.plot(B_['aj'][fo_], B_['ap'][fo_], '-o', color=C_B, ms=9, mec='w', mew=2, lw=2, label=f"(J, P) front: {len(fo_)} configs = what SV scores with G")
        i0_ = int(np.where(B_['rk'] == 0)[0][0])
        a_.scatter(B_['aj'][i0_], B_['ap'][i0_], s=140, marker='*', color='#d1495b', ec='w', lw=1.2, zorder=5, label="current final's pick (search rank 0, old-path J)")
        # SV pick = lowest adjusted P + G on the front (PROJECT.md 11-13 20:45, other session's boxsv.py): Llama rank 1, Qwen3 rank 88
        isv_ = int(np.where(B_['rk'] == {'Llama-3.1-8B-Instruct': 1, 'Qwen3-8B': 88}[mb_])[0][0])
        a_.scatter(B_['aj'][isv_], B_['ap'][isv_], s=260, facecolor='none', ec='#2a9d8f', lw=2.5, zorder=6, label='SV pick (lowest P + G on the front)')
        for i_ in fo_: a_.annotate(f"rank {B_['rk'][i_]}", (B_['aj'][i_], B_['ap'][i_]), xytext=(6, 6), textcoords='offset points', fontsize=9)
        a_.set_xlabel('ln J re-read on the corrected path (memory-adjusted; lower = better)'); a_.set_ylabel('attention-logit noise P (memory-adjusted; lower = better)')
        a_.set_title(f"{mb_.split('-Instruct')[0]}, archive box {B_['box']} GiB", loc='left', fontsize=11); a_.grid(alpha=0.25)
        a_.legend(frameon=False, fontsize=9, loc='upper right')
    ax = ax[1:]
    # search cost per reading (PROJECT.md 11-13 15:43: measured s / config on A5000, model load excluded, x 10,000 evaluations
    # of a 50 x 200 search); readings above 2 x (J + P) may enter only the selection step (~0.5 % of the search)
    CS_ = [('J (+ D)', 65, '#8d8b85'), ('J + P', 150, C_B), ('O_code, 128 items', 750, '#2a9d8f'), ('G (gold-answer NLL)', 1200, '#6a4c93')]
    yc_ = np.arange(len(CS_))
    ax[1].barh(yc_, [c[1] for c in CS_], color=[c[2] for c in CS_], height=0.6); ax[1].set_xscale('log'); ax[1].set_xlim(30, 4000)
    for i_, c_ in enumerate(CS_): ax[1].text(c_[1] * 1.08, i_, f'~{c_[1]:,} GPU-h', va='center', fontsize=10)
    ax[1].axvline(300, color='k', ls='--', lw=1); ax[1].text(320, -0.55, 'search cap (2 x J + P)', fontsize=9, va='top')
    ax[1].set_yticks(yc_); ax[1].set_yticklabels([c[0] for c in CS_]); ax[1].set_ylim(len(CS_) - 0.5, -0.6)
    ax[1].set_xlabel('GPU-hours for one 50 x 200 search (10,000 evaluations)')
    ax[1].set_title('Search cost of each reading (right of the cap: selection only)', loc='left', fontsize=11)
    # held-out top-5 pools, INTERIM share of clear within-budget pair-families ordered right (PROJECT.md 11-13 13:41:
    # Llama 76 configs / 112 pairs, Qwen3 27 configs / 37 pairs; Qwen3 P not reported); absolute share per model, J = dashed
    HO_ = {'Llama-3.1-8B': {'J': 0.562, 'G': 0.767, 'P + G': 0.747, 'PV2': 0.630, 'PV3': 0.466},
           'Qwen3-8B': {'J': 0.757, 'G': 0.703, 'P + G': 0.703, 'PV2': 0.703, 'PV3': 0.459, 'E': 0.459, 'E128': 0.405, "E'": 0.432}}
    hk_ = ['J', 'G', 'P + G', 'PV2', 'PV3', 'E', 'E128', "E'"]; yh_ = np.arange(len(hk_))
    for o_, (mh_, c_) in zip((-0.19, 0.19), (('Llama-3.1-8B', C_B), ('Qwen3-8B', '#e08a2c'))):
        v_ = [HO_[mh_].get(k, np.nan) for k in hk_]
        ax[2].barh(yh_ + o_, v_, height=0.36, color=c_, label=mh_)
        for i_, x_ in enumerate(v_):
            if not np.isnan(x_): ax[2].text(x_ + 0.01, i_ + o_, f'{x_:.2f}', va='center', fontsize=9)
        ax[2].axvline(HO_[mh_]['J'], color=c_, ls='--', lw=1)
    ax[2].set_yticks(yh_); ax[2].set_yticklabels(hk_); ax[2].set_ylim(len(hk_) - 0.5, -0.6); ax[2].set_xlim(0, 0.95)
    ax[2].set_xlabel('share of unseen config pairs ordered like HELMET / LongBench')
    ax[2].legend(frameon=False, fontsize=9, loc='lower right')
    ax[2].set_title('Held-out top-5 pools (INTERIM: Llama 15:24, 85 configs;\nQwen3 13:41 + PV 18:06, 27 configs); dashed = J; blank = not read', loc='left', fontsize=11)
    fig.suptitle("SV — search by the cheap (J, P) vector, let the costly gold-answer reading G pick inside its front — passes on both models at interim and is affordable:\n"
                 f"on a real archive box the front holds only {len(BX_['Llama-3.1-8B-Instruct']['fr'])} (Llama) / {len(BX_['Qwen3-8B']['fr'])} (Qwen3) configs (selection < 1% of a search), and SV's pick (green ring) differs from the current final's pick (red star) on both models;\nthose two picks now run on HELMET + LongBench, paired per family. Pairwise mixes (E, PV2, PV3) fail; G alone costs ~17x J",
                 fontsize=12.5, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(f'{OUT_}/d1110_12_metricP.png', dpi=150); plt.close(fig)

    # 13 — first post-fix (corrected K path) Llama standing (PROJECT.md 11-13 21:22 / 23:11; same files and pairing as the other
    # session's standing.py): corrected stage-2 picks (moo4_keep idx 0-9) vs the corrected knapsack (mckpfp16keep) vs the old-path
    # finals (top-5 pool rank 1) and FP16 (axis_impact idx 0), all A100, HELMET 50 rows (+ LongBench 16K families once every arm has them);
    # family macro = mean over families every arm has at that budget; * = paired bootstrap 95% CI of (ours - knapsack) excludes 0
    A_ = 'save/awq_table/'; T_ = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; ml_ = 'Llama-3.1-8B-Instruct'
    FAM_ = {'Recall': ['H:json_kv'], 'RAG': ['H:kilt_nq', 'H:kilt_triviaqa', 'H:kilt_hotpotqa', 'H:kilt_popqa'], 'Re-rank': ['H:msmarco_rerank_psg'],
            'ICL': ['H:icl_trec_coarse', 'H:icl_trec_fine', 'H:icl_banking77', 'H:icl_clinic150'], 'Single-doc QA': ['L:qasper'],
            'Few-shot': ['L:trec', 'L:triviaqa', 'L:samsum'], 'Summarization': ['L:qmsum', 'L:multi_news'], 'Code': ['L:lcc', 'L:repobench-p']}
    def _ld(D, idx, hs='m_helmet50_a100', ls='m_lb16k_a100'):
        o = {}
        for ts in FAM_.values():
            for t in ts:
                f = f'{D}/{hs}/helmet_{idx}_len16384/{t[2:]}.jsonl' if t[0] == 'H' else f'{D}/{ls}/longbench_{idx}/pred/{t[2:]}.jsonl'
                if not os.path.exists(f): continue
                R = [json.loads(l) for l in open(f)]
                if R and all('score' in x for x in R):
                    o[t] = {x['input_sha256']: 100 * float(x['score']) / (100 if t == 'H:msmarco_rerank_psg' and float(x['score']) > 1 else 1) for x in R}
        return o
    # all 8 families once every arm (ours, knapsack, FP16) has them; the old-path finals are drawn only where they have the same families
    def _fams(arms): return [fn for fn, ts in FAM_.items() if all(all(t in a for t in ts) for a in arms)]
    def _fv(a, fn): return float(np.mean([np.mean(list(a[t].values())) for t in FAM_[fn]]))
    rg_ = np.random.default_rng(0)
    def _pci(a, b, fs, n=2000):
        P = [[np.array([a[t][i] - b[t][i] for i in sorted(set(a[t]) & set(b[t]))]) for t in FAM_[fn]] for fn in fs]
        bs = [np.mean([np.mean([p[rg_.integers(len(p), size=len(p))].mean() for p in Q]) for Q in P]) for _ in range(n)]
        return np.percentile(bs, [2.5, 97.5])
    # 11-14: the same panel pair for Qwen3 (corrected stage 2 finished 13:49): ours = new min-J picks (moo4_keep idx 0-9, as the
    # registered sr_judge.py), knapsack = the corrected finals pool (idx 2i+1), SR = J-tied copy-selectivity pick (srpick pool, by
    # budget); right panel = the family that blocks the model (Llama code, Qwen3 ICL)
    MOD_ = [dict(m='Llama-3.1-8B-Instruct', short='Llama', fam='Code', famlab='code family (LongBench lcc + repobench-p)',
                 B=['4.168', '4.347', '4.527', '4.706', '4.886', '5.065', '5.245', '5.424', '5.603', '5.783'],
                 knap=lambda i: _ld(f'{A_}2610150100_Llama-3.1-8B-Instruct_{T_}_mckpfp16keep', i), out='d1110_13_postfix.png'),
            dict(m='Qwen3-8B', short='Qwen3', fam='ICL', famlab='ICL family (HELMET trec coarse / fine, banking77, clinic150)',
                 B=['4.548', '4.750', '4.953', '5.155', '5.357', '5.559', '5.762', '5.964', '6.165', '6.368'],
                 knap=lambda i: _ld(f'{A_}2611101700_Qwen3-8B_{T_}_finals', 2 * i + 1), out='d1110_14_qwen3.png')]
    for M_ in MOD_:
        ml_ = M_['m']; FM_ = M_['fam']
        pool_ = {r['who']: int(r['idx']) for r in csv.DictReader(open(f'{A_}2611130100_{ml_}_{T_}_top5/archs.csv'))}
        srf_ = f'{A_}2611140600_{ml_}_{T_}_srpick'
        srx_ = {r['budget']: int(r['idx']) for r in csv.DictReader(open(f'{srf_}/archs.csv'))} if M_['short'] == 'Qwen3' else {}
        fp_ = _ld(f'{A_}2611050500_{ml_}_axis_impact', 0); ST_ = []
        for i_, b_ in enumerate(M_['B']):
            ar_ = {'ours': _ld(f'{A_}2611030000_{ml_}_{T_}_p2sel_moo4_keep', i_), 'knap': M_['knap'](i_)}
            old_ = _ld(f'{A_}2611130100_{ml_}_{T_}_top5', pool_[b_ + ':ours:1'])
            sr_ = _ld(srf_, srx_[b_]) if b_ in srx_ else {}
            fs_ = _fams(list(ar_.values()) + [fp_])
            if len(fs_) < 4: continue
            lo_, hi_ = _pci(ar_['ours'], ar_['knap'], fs_); print(ml_, b_, 'macro CI', round(lo_, 2), round(hi_, 2))
            # registered verdict: WIN iff macro CI lower > 0 and no family significantly worse; LOSS iff macro CI upper < 0 and no family significantly better
            fsig_ = {fn: _pci(ar_['ours'], ar_['knap'], [fn]) for fn in fs_}
            worse_ = [fn for fn, (l, h) in fsig_.items() if h < 0]; better_ = [fn for fn, (l, h) in fsig_.items() if l > 0]
            v_ = 'WIN' if lo_ > 0 and not worse_ else ('LOSS' if hi_ < 0 and not better_ else 'not different')
            hsr_ = all(all(t in sr_ for t in FAM_[fn]) for fn in fs_) if sr_ else False
            cd_ = None
            if FM_ in fs_:
                cd_ = {k: _fv(v, FM_) for k, v in list(ar_.items()) + [('fp', fp_)]}
                if hsr_: cd_['sr'] = _fv(sr_, FM_)
                _pci(ar_['ours'], ar_['knap'], [FM_])  # kept: same bootstrap stream as the registered 05:35 rendering
                for k in ('ours', 'knap'):
                    l2_, h2_ = _pci(ar_[k], fp_, [FM_]); cd_[k + '_fp'] = '+' if l2_ > 0 else ('-' if h2_ < 0 else '')
            ST_.append(dict(b=float(b_), fs=fs_, v=v_, worse=worse_, code=cd_, ours=np.mean([_fv(ar_['ours'], fn) for fn in fs_]),
                            knap=np.mean([_fv(ar_['knap'], fn) for fn in fs_]), fp=np.mean([_fv(fp_, fn) for fn in fs_]),
                            sr=np.mean([_fv(sr_, fn) for fn in fs_]) if hsr_ else np.nan,
                            old=np.mean([_fv(old_, fn) for fn in fs_]) if all(all(t in old_ for t in FAM_[fn]) for fn in fs_) else np.nan))
        if not ST_: continue
        fig, ax = plt.subplots(1, 2, figsize=(17, 6.2), gridspec_kw={'width_ratios': [1.25, 1]})
        x_ = [r['b'] for r in ST_]
        ax[0].plot(x_, [r['fp'] for r in ST_], '--', color='k', lw=1.2, label='FP16 (unquantized), same families')
        if not all(np.isnan(r['old']) for r in ST_): ax[0].plot(x_, [r['old'] for r in ST_], 'o:', color='#9a978f', mfc='w', ms=7, label='ours before the fix')
        ax[0].plot(x_, [r['knap'] for r in ST_], 's-', color=C_W, ms=8, lw=2, label='knapsack, corrected')
        ax[0].plot(x_, [r['ours'] for r in ST_], 'o-', color=C_B, ms=9, lw=2.2, label='ours, corrected (min J)')
        if not all(np.isnan(r['sr']) for r in ST_): ax[0].plot(x_, [r['sr'] for r in ST_], 'D', color='#7b3fa0', ms=8, mfc='w', mew=2, label='SR pick (J-tied, best copy selectivity)')
        for r in ST_:
            if r['v'] != 'not different':
                ax[0].annotate(r['v'], (r['b'], r['ours']), xytext=(0, 10 if r['v'] == 'WIN' else -18), textcoords='offset points', ha='center', fontsize=10.5, color=C_B if r['v'] == 'WIN' else '#d1495b', weight='bold')
        nf_ = sorted({len(r['fs']) for r in ST_})
        ax[0].set_xlabel('memory budget (GiB, 16K context)'); ax[0].set_ylabel(f"family-macro score ({' / '.join(map(str, nf_))} families, HELMET + LongBench)")
        ax[0].set_title(f"{ml_}: registered verdict per budget (WIN = macro CI > 0 and no family significantly worse)", loc='left', fontsize=11)
        ax[0].grid(alpha=0.25); ax[0].legend(frameon=False, fontsize=9.5, loc='lower right')
        # right panel: the blocking family per budget, absolute, with FP16
        SC_ = [r for r in ST_ if r['code']]
        xc_ = [r['b'] for r in SC_]
        ax[1].plot(xc_, [r['code']['fp'] for r in SC_], '--', color='k', lw=1.2, label='FP16')
        ax[1].plot(xc_, [r['code']['knap'] for r in SC_], 's-', color=C_W, ms=8, lw=2, label='knapsack, corrected')
        ax[1].plot(xc_, [r['code']['ours'] for r in SC_], 'o-', color=C_B, ms=9, lw=2.2, label='ours, corrected (min J)')
        XS_ = [r for r in SC_ if 'sr' in r['code']]
        if XS_: ax[1].plot([r['b'] for r in XS_], [r['code']['sr'] for r in XS_], 'D', color='#7b3fa0', ms=8, mfc='w', mew=2, label='SR pick')
        for r in SC_:
            for k, c, dy in (('ours', C_B, -16), ('knap', C_W, 9)):
                if r['code'][k + '_fp']: ax[1].annotate('▲' if r['code'][k + '_fp'] == '+' else '▼', (r['b'], r['code'][k]), xytext=(0, dy), textcoords='offset points', ha='center', fontsize=9, color=c)
        ax[1].set_xlabel('memory budget (GiB)'); ax[1].set_ylabel(M_['famlab'])
        ax[1].set_title(f'{FM_}: ▲ / ▼ = significantly above / below FP16 (paired 95% CI)', loc='left', fontsize=11)
        ax[1].grid(alpha=0.25); ax[1].legend(frameon=False, fontsize=9.5, loc='lower right')
        nw_ = sum(r['v'] == 'WIN' for r in ST_); nl_ = sum(r['v'] == 'LOSS' for r in ST_)
        if M_['short'] == 'Llama':
            na_ = sum(r['code']['knap_fp'] == '+' for r in SC_); nb_ = sum(r['code']['ours_fp'] == '-' for r in SC_)
            r45_ = SC_[[r['b'] for r in SC_].index(4.527)]['code']
            st_ = (f"Llama after the K-path fix, {len(ST_)} budgets, {max(nf_)} families: ours WINS at {nw_}, LOSES at {nl_}, is not different at {len(ST_) - nw_ - nl_} — the success criterion holds.\n"
                   f"Right: the code family that blocks more wins. The knapsack is significantly ABOVE FP16 at {na_} budgets (it drifts into chat prose less than FP16 itself);\n"
                   f"ours is below FP16 at {nb_}, by ~2 points above 4.6 GiB and by {r45_['fp'] - r45_['ours']:.0f} at 4.527 GiB")
        else:
            n8_ = sum(len(r['fs']) == 8 for r in ST_); gi_ = [r for r in SC_ if r['code']['ours'] < r['code']['knap']]
            st_ = (f"Qwen3 after the K-path fix, {len(ST_)} budgets ({'all 8 families' if n8_ == len(ST_) else f'{n8_} with all 8 families, the rest HELMET only'}): ours WINS at {nw_}, LOSES at {nl_}, is not different at {len(ST_) - nw_ - nl_}.\n"
                   f"Right: ICL, the family the corrected picks keep losing — below the knapsack at {len(gi_)} of {len(SC_)} budgets (wrong in-context label binding on trec_coarse).\n"
                   f"Purple: the SR pick — same J, attention bits near the knapsack's — recovers part of ICL (and pays in code, see §3)")
        fig.suptitle(st_, fontsize=12.5, x=0.01, ha='left')
        fig.tight_layout(rect=(0, 0, 1, 0.89)); fig.savefig(f"{OUT_}/{M_['out']}", dpi=150); plt.close(fig)
        print('postfix', ml_, [(r['b'], round(r['ours'], 1), round(r['knap'], 1), round(r['fp'], 1), round(r['sr'], 1), r['v'], r['worse'], {k: (round(v, 1) if isinstance(v, float) else v) for k, v in (r['code'] or {}).items()}) for r in ST_])
    # 15 — Qwen3 single-part swaps: J's change vs the benchmark's change (PROJECT.md 11-15 02:21 kvswap_judge / 02:31
    # mlpswap_judge, registered reads; values as logged there, * = paired item CI excludes 0). Upper-right = J calls the swap
    # worse while the benchmark gains = J inverted. MLP swaps: knapsack MLP slice into SR, code family (lcc + repobench-p);
    # 5.762 swaps: knapsack KV or weights into S0, 8-family macro. gate at 4.750 has no logged J -> omitted.
    SW_ = [('down_proj', 4.750, 9.1, 4.72, 1), ('early MLP 0-11', 4.750, 21.0, 3.62, 1), ('up_proj', 4.750, 7.4, 1.27, 0),
           ('middle MLP', 4.750, 7.4, -0.64, 0), ('late MLP', 4.750, 2.5, 0.44, 0),
           ('down_proj', 5.155, 0.5, 2.50, 1), ('early MLP 0-11', 5.155, 6.9, 2.68, 1), ('gate_proj', 5.155, 4.3, -4.93, 1),
           ('up_proj', 5.155, -4.3, 1.66, 1), ('middle MLP', 5.155, -1.7, 1.38, 1), ('late MLP', 5.155, -3.2, 2.29, 1)]
    KS_ = [('knapsack KV into ours', 100 * (0.01612 / 0.01620 - 1), 0.43, 0), ('knapsack weights into ours', 100 * (0.01768 / 0.01620 - 1), 1.11, 0)]
    # 03:31 wswap_judge: knapsack weight slice into S0 at 5.762, ICL + single-doc QA macro (only MLP / middle have a logged J)
    WS_ = [('knapsack MLP into ours', 6.6, 4.05, 1), ('knapsack middle-third weights into ours', 1.8, 3.32, 1)]
    # 11-17 H16 (PROJECT.md 15:45): Llama code factorial at 4.527 — knapsack MLP into ours, code +8.5 [+7.0, +10.2], J +13 %
    LS_ = [('Llama 4.527: knapsack MLP into ours (code)', 13.0, 8.5, 1)]
    fig, ax = plt.subplots(figsize=(13, 7.5))
    ax.axhline(0, color='k', lw=0.8); ax.axvline(0, color='k', lw=0.8)
    ax.fill_between([0, 25], 0, 10, color='#d1495b', alpha=0.07, lw=0)
    ax.text(24.5, 9.6, 'J says WORSE,\nbenchmark says BETTER\n= J inverted', ha='right', va='top', fontsize=11, color='#d1495b', weight='bold')
    ax.text(-5.7, 9.6, 'J says better,\nbenchmark says better\n= J agrees', ha='left', va='top', fontsize=10, color='#1b8a5a')
    for nm, b, dj, dc, sg in SW_:
        c = C_B if b == 4.750 else '#7b3fa0'
        ax.plot(dj, dc, 'o', ms=10, color=c, mfc=c if sg else 'w', mew=2)
        ax.annotate(nm, (dj, dc), xytext=(6, 4), textcoords='offset points', fontsize=8.5, color=c)
    for nm, dj, dc, sg in KS_:
        ax.plot(dj, dc, 's', ms=10, color=C_W, mfc=C_W if sg else 'w', mew=2)
        ax.annotate(nm + ' (5.762)', (dj, dc), xytext=(6, -12), textcoords='offset points', fontsize=8.5, color=C_W)
    for nm, dj, dc, sg in WS_:
        ax.plot(dj, dc, 'D', ms=10, color='#d1495b', mfc='#d1495b' if sg else 'w', mew=2)
        ax.annotate(nm + ' (5.762)', (dj, dc), xytext=(6, 4), textcoords='offset points', fontsize=8.5, color='#d1495b')
    for nm, dj, dc, sg in LS_:
        ax.plot(dj, dc, '*', ms=17, color='#222222', mfc='#222222' if sg else 'w', mew=1.5)
        ax.annotate(nm, (dj, dc), xytext=(-8, 8), textcoords='offset points', fontsize=9.5, color='#222222', ha='right', weight='bold')
    ax.plot([], [], 'o', color=C_B, ms=9, label='Qwen3 4.750: knapsack MLP slice into ours (code)')
    ax.plot([], [], 'o', color='#7b3fa0', ms=9, label='Qwen3 5.155: knapsack MLP slice into ours (code)')
    ax.plot([], [], 'D', color='#d1495b', ms=9, label='Qwen3 5.762: knapsack weight slice into ours (ICL + single-doc QA)')
    ax.plot([], [], 's', color=C_W, ms=9, mfc='w', mew=2, label='Qwen3 5.762: knapsack KV or all weights into ours (8 families)')
    ax.plot([], [], '*', color='#222222', ms=13, label='Llama 4.527: knapsack MLP into ours (code)')
    ax.plot([], [], 'o', color='#888', ms=9, label='filled = benchmark change significant'); ax.plot([], [], 'o', color='#888', mfc='w', mew=2, ms=9, label='hollow = not significant')
    ax.set_xlabel("J's verdict on the swap (% change of J; > 0 = J says worse)", fontsize=11.5); ax.set_ylabel("benchmark's verdict (points; > 0 = better)", fontsize=11.5)
    ax.set_xlim(-6, 25); ax.set_ylim(-6, 10); ax.grid(alpha=0.25); ax.legend(frameon=False, fontsize=9, loc='lower right')
    ninv_ = sum(1 for _, _, dj, dc, sg in SW_ if sg and dj > 0 and dc > 0) + sum(1 for _, dj, dc, sg in WS_ if sg and dj > 0 and dc > 0) + sum(1 for _, dj, dc, sg in LS_ if sg and dj > 0 and dc > 0)
    fig.suptitle(f"Moving the knapsack's MLP bits into our config helps the benchmarks, yet our search score J calls the move worse — on both models.\n"
                 f"Each point = one part swapped in at the same memory. {ninv_} of the significant benchmark gains sit in the red area, where J calls them worse.",
                 fontsize=12.5, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(f'{OUT_}/d1110_15_swapJ.png', dpi=150); plt.close(fig)

    # 16 — every selection reading / rule tried 11-14 -> 11-17 (PROJECT.md ledger; held-out top-5 pool pair test): share of clear
    # within-budget config pairs the reading orders like the 8 families, per model, absolute, J dashed. Colour = why it was not
    # adopted; right text = benchmark outcome where the rule's picks were benchmarked (Qwen3 LOSS budgets / Llama verdict change).
    R16_ = [  # name, Qwen3 share, Llama share, group, benchmark note
        ('J (current score)', 0.55, 0.57, 'cur', 'Qwen3 LOSS 5.155, 5.762 | Llama 2 WIN'),
        ('E: erosion of FP16 top-1 only', 0.67, 0.59, 'bench', 'own picks: Qwen3 LOSS 5.155, 5.762'),
        ('JC+: J, then sharpening in its tie', 0.64, 0.63, 'bench', 'Qwen3 LOSS 5.762 | Llama ICL -6'),
        ('H4b-J: per-model reading, own J', 0.65, 0.59, 'bench', 'Qwen3 LOSS 5.762, NEW 5.964'),
        ('H6: J at 16K, then sharpening', 0.65, 0.62, 'bench', 'Qwen3 LOSS 5.762, NEW 5.964'),
        ('H12: J, then attention error in tie', 0.67, 0.64, 'bench', 'Qwen3 LOSS 5.762, NEW 5.964 | Llama 4.168 WIN lost'),
        ('H8: propagated attention error', 0.70, 0.66, 'harm', 'Llama RAG / single-doc QA pairs flip (3)'),
        ('H11: attention error, then J', 0.72, 0.64, 'harm', 'Llama single-doc QA pairs flip (2)'),
        ('H10: H8 at 16K', 0.69, 0.59, 'harm', ''),
        ('H9: propagated residual error', 0.60, 0.64, 'harm', ''),
        ('H4: per-model reading choice', 0.65, 0.68, 'harm', ''),
        ('H7: attention error, teacher-forced', 0.67, 0.45, 'harm', ''),
        ('axis prices from FP16', 0.62, 0.43, 'harm', ''),
        ('H3: additive price', 0.69, 0.44, 'flat', ''),
        ('axis prices at operating point', 0.59, 0.52, 'flat', ''),
        ('H4b: H4 + harm rule', 0.63, 0.59, 'flat', ''),
        ('H17: H4b-J + propagated readings', 0.67, 0.59, 'flat', ''),
        ('H5: J at 16K context', 0.59, 0.61, 'flat', ''),
        ('H19: J + MLP price fitted on swaps', 0.568, 0.650, 'harm', 'Qwen3 code / RAG / single-doc QA pairs worse; Llama RAG harmed'),
        ('H21: penalise error cancellation', 0.670, 0.417, 'harm', 'Llama worse overall; RAG / single-doc QA harmed'),
        ('H22: J on the prefill pass (JPRE)', 0.634, 0.565, 'bench', 'own picks: Qwen3 LOSS 5.155, 5.762, NEW 4.750, 4.953'),
        ('A1: benchmark-fitted family prices', 0.631, 0.509, 'harm', 'within ours 0.62 vs J 0.69; Llama single-doc QA harmed'),
        ('SQ: self-question onset flips', 0.626, 0.704, 'harm', 'Llama RAG harmed; Qwen3 within ours 0.51 vs J 0.67'),
        ('H27: J + SQ (equal weights)', 0.657, 0.731, 'pass', 'PASSES pool rule on both; Qwen3 within ours 0.57 vs J 0.67')]
    GC_ = {'cur': ('#222222', 'current search score'), 'bench': ('#d1495b', 'passed pairs, but its picks still LOSE Qwen3 budgets'),
           'harm': ('#e8a33d', 'makes a Llama family worse'), 'flat': ('#8a8a8a', 'no gain on Llama (or worse)'),
           'pass': ('#1b8a5a', 'better than J on both, no family harmed')}
    fig, axs = plt.subplots(1, 2, figsize=(14.5, 8.6), sharey=True)
    y_ = np.arange(len(R16_))[::-1]
    for k_, (ax, mn, j0) in enumerate(zip(axs, ('Qwen3-8B', 'Llama-3.1-8B'), (0.55, 0.57))):
        ax.axvline(j0, color='#222222', ls='--', lw=1.2); ax.text(j0, len(R16_) - 0.35, ' J', fontsize=10, va='bottom')
        for yy, r in zip(y_, R16_):
            c = GC_[r[3]][0]; v = r[1 + k_]
            ax.plot([j0, v], [yy, yy], color=c, lw=1.5, alpha=0.5); ax.plot(v, yy, 'o', ms=9, color=c, mec='w', mew=1.5)
            ax.text(v + 0.006, yy, f'{v:.2f}', va='center', fontsize=8.5, color='#444')
        ax.set_xlim(0.40, 0.80); ax.set_title(mn, fontsize=13, loc='left', weight='bold'); ax.grid(axis='x', alpha=0.25)
        ax.set_xlabel('pair share (higher = better)', fontsize=10.5)
    axs[0].set_yticks(y_); axs[0].set_yticklabels([r[0] for r in R16_], fontsize=10)
    for yy, r in zip(y_, R16_):
        if r[4]: axs[1].text(1.03, yy, r[4], va='center', fontsize=8.8, color=GC_[r[3]][0], transform=axs[1].get_yaxis_transform(), clip_on=False)
    for g, (c, lab) in GC_.items(): axs[1].plot([], [], 'o', color=c, ms=9, label=lab)
    fig.legend(*axs[1].get_legend_handles_labels(), frameon=False, fontsize=10, loc='lower left', ncol=3, bbox_to_anchor=(0.01, 0.0))
    fig.suptitle(f"{len(R16_) - 1} ways to choose among configs, tried since 11-14. Pair share = how often a reading orders two held-out configs at the same memory\n"
                 "like the 8 benchmark families do. Most beat J on one model but harm a Llama family or still lose Qwen3 budgets (text at right).\n"
                 "The first to beat J on BOTH models with no family harmed: J + SQ (green, bottom) — it still ranks Qwen3's own configs worse than J.",
                 fontsize=12.5, x=0.01, ha='left')
    fig.subplots_adjust(left=0.20, right=0.66, top=0.86, bottom=0.13, wspace=0.08); fig.savefig(f'{OUT_}/d1110_16_tried.png', dpi=150); plt.close(fig)

    # 17 — Qwen3's two losing budgets: one part of the knapsack's config moved into our pick (S0), 8-family macro, absolute
    # (wswap 1482586 at 5.762: MLP / middle third with LongBench; wswap5155 1484958/9 at 5.155: six parts). Error bar = knapsack
    # macro + paired 95% CI of (arm - knapsack), same bootstrap as the standing; colour = registered verdict vs the knapsack.
    W57_ = f'{A_}2611150300_Qwen3-8B_{T_}_wswap'; W51_ = f'{A_}2611172000_Qwen3-8B_{T_}_wswap5155'
    GU_ = f'{A_}2611172300_Qwen3-8B_{T_}_gusort'  # H20 (11-18 02:0x): our pick with each layer's (gate, up) bits sorted, memory-neutral
    PN_ = [('5.155 GiB', 3, [('ours + knapsack attention', W51_, 0), ('ours + knapsack MLP', W51_, 1), ('ours + knapsack KV', W51_, 2),
                            ('ours + knapsack early third', W51_, 3), ('ours + knapsack middle third', W51_, 4), ('ours + knapsack late third', W51_, 5),
                            ('ours, gate <= up per layer (H20)', GU_, 3)]),
           ('5.762 GiB', 6, [('ours + knapsack MLP', W57_, 1), ('ours + knapsack middle third', W57_, 3), ('ours, gate <= up per layer (H20)', GU_, 6)])]
    fig, axs = plt.subplots(1, 2, figsize=(14, 6.2), gridspec_kw={'width_ratios': [8, 5]})
    VC_ = {'LOSS': '#d1495b', 'tie': '#8a8a8a', 'WIN': '#1b8a5a'}
    for ax, (ttl, bi, sw) in zip(axs, PN_):
        kn = _ld(f'{A_}2611101700_Qwen3-8B_{T_}_finals', 2 * bi + 1)
        rows = [('our pick (J)', _ld(f'{A_}2611030000_Qwen3-8B_{T_}_p2sel_moo4_keep', bi))] + [(n, _ld(d, k)) for n, d, k in sw]
        fs = list(FAM_); kv_ = float(np.mean([_fv(kn, f) for f in fs]))
        ax.axvline(kv_, color='#e8692e', ls='--', lw=1.8); ax.text(kv_, 1.01, f'knapsack {kv_:.1f}', color='#e8692e', fontsize=10.5, va='bottom', ha='center', transform=ax.get_xaxis_transform())
        for j, (n, a) in enumerate(rows):
            yy = len(rows) - 1 - j; v = float(np.mean([_fv(a, f) for f in fs])); lo, hi = _pci(a, kn, fs)
            fsig = {f: _pci(a, kn, [f]) for f in fs}; wo = [f for f, (l, h) in fsig.items() if h < 0]
            vd = 'WIN' if lo > 0 and not wo else ('LOSS' if hi < 0 else 'tie'); c = '#222222' if j == 0 and vd != 'LOSS' else VC_[vd]
            ax.errorbar(v, yy, xerr=[[v - (kv_ + lo)], [(kv_ + hi) - v]], fmt='o', ms=10, color=c, ecolor=c, elinewidth=2, capsize=4)
            ax.text(kv_ + hi + 0.15, yy, vd + (f" ({', '.join(wo)} worse)" if wo and vd != 'LOSS' else ''), va='center', fontsize=9.5, color=c, weight='bold' if vd != 'tie' else 'normal')
            print('fig17', ttl, n, round(v, 2), round(lo, 2), round(hi, 2), vd, wo)
        ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=10.5)
        ax.set_xlim(kv_ - 4.6, kv_ + 3.6); ax.grid(axis='x', alpha=0.25); ax.set_title(f'Qwen3 {ttl}', loc='left', fontsize=13, weight='bold', pad=18)
        ax.set_xlabel('8-family macro score', fontsize=10.5)
    fig.suptitle("Both Qwen3 losses disappear when ONE part of the knapsack's config — its middle-third weights (layers 12-23) — is moved into our pick.\n"
                 "Every other single part leaves a loss (or a tie with a family significantly worse), and so does the gate <= up rule (H20, bottom rows).\n"
                 "Bars = paired 95% CI vs the knapsack (dashed).",
                 fontsize=12.5, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.87)); fig.savefig(f'{OUT_}/d1110_17_onemove.png', dpi=150); plt.close(fig)

    # 18 — where the answer breaks (PROJECT.md 11-18 07:3x benchtok read; 2611180700_benchtok, teacher-forced on FP16's answer):
    # per answer position, mean JSD to FP16 over the qasper items FP16 answers confidently (first-token p1 >= 0.8), Qwen3 ours (S0)
    # vs knapsack at both losing budgets; absolute per arm. (HELMET ICL breaks are single label-token flips, not position 0 -> text.)
    BT_ = f'{A_}2611180700_benchtok/Qwen3-8B'; BTA_ = {}
    for i_ in range(4):
        r_ = json.loads(open(f'{BT_}/shard{i_}.jsonl').readline()); BTA_[r_['id']] = r_['rows']
    fig, axs = plt.subplots(1, 2, figsize=(14, 5.6), sharey=True); NP_ = 12
    for ax, b_ in zip(axs, ('5.155', '5.762')):
        for who, col, lab in (('S0', C_B, 'ours (J pick)'), ('knap', '#e8692e', 'knapsack')):
            rows = [x for x in BTA_[f'{who}:{b_}'] if x['task'] == 'qasper' and x['p1'][0] >= 0.8]
            M = np.full((len(rows), NP_), np.nan)
            for j, x in enumerate(rows):
                v = x['jsd_t'][:NP_]; M[j, :len(v)] = v
            mu = np.nanmean(M, 0)
            ax.plot(range(NP_), mu, '-o', ms=6, color=col, lw=2.2, label=lab)
            ax.annotate(f'{mu[0]:.2f}', (0, mu[0]), xytext=(8, 0 if who == 'S0' else -12), textcoords='offset points', color=col, fontsize=11, weight='bold')
            print('fig18', b_, who, len(rows), 'first', round(mu[0], 3), 'rest', round(float(np.nanmean(M[:, 1:])), 3))
        ax.set_xticks(range(NP_)); ax.set_xticklabels(['1st'] + [str(i + 1) for i in range(1, NP_)])
        ax.set_xlabel("answer token position (teacher-forced on FP16's answer)", fontsize=10.5)
        ax.set_title(f'Qwen3 {b_} GiB  ·  qasper, {len(rows)} items FP16 is confident on', loc='left', fontsize=12, weight='bold')
        ax.grid(alpha=0.25); ax.legend(frameon=False, fontsize=10.5)
    axs[0].set_ylabel('mean JSD to FP16 at that position', fontsize=10.5)
    fig.suptitle("Answers break at the FIRST answer token: it carries most of the damage, and ours damages it more than the knapsack at both losing budgets\n"
                 "(later tokens are equal). The first token comes from the prefill pass (weights quantized, KV cache not yet read back), while J scores\n"
                 "512 decode tokens through the quantized cache.", fontsize=12, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.84)); fig.savefig(f'{OUT_}/d1110_18_firsttoken.png', dpi=150); plt.close(fig)

    # 19 — selection gap vs reach gap (PROJECT.md 11-18 15:2x REACH read; 2611181300_reach): the 3 archive configs nearest the
    # knapsack's weights at each Qwen3 losing budget, plus our pick and the H23 JPRE pick (5.762; 5.155 HELMET pending), 8-family
    # macro absolute, bar = knapsack + paired 95% CI of (arm - knapsack), colour = registered verdict. Same loaders / bootstrap as 17.
    RC_ = f'{A_}2611181300_Qwen3-8B_{T_}_reach'; H23_ = f'{A_}2611181100_Qwen3-8B_{T_}_h23pick'
    PR_ = [('5.155 GiB: SELECTION gap', 3, [('archive config nearest knapsack #1', RC_, 0), ('archive config nearest knapsack #2', RC_, 1), ('archive config nearest knapsack #3', RC_, 2), ('H23 pick (lowest JPRE)', H23_, 0)]),
           ('5.762 GiB: REACH gap', 6, [('archive config nearest knapsack #1', RC_, 3), ('archive config nearest knapsack #2', RC_, 4), ('archive config nearest knapsack #3', RC_, 5), ('H23 pick (lowest JPRE)', H23_, 1)])]
    fig, axs = plt.subplots(1, 2, figsize=(14, 5.4))
    for ax, (ttl, bi, sw) in zip(axs, PR_):
        kn = _ld(f'{A_}2611101700_Qwen3-8B_{T_}_finals', 2 * bi + 1)
        rows = [('our pick (J)', _ld(f'{A_}2611030000_Qwen3-8B_{T_}_p2sel_moo4_keep', bi))] + [(n, _ld(d, k)) for n, d, k in sw]
        fs = list(FAM_); kv_ = float(np.mean([_fv(kn, f) for f in fs]))
        ax.axvline(kv_, color='#e8692e', ls='--', lw=1.8); ax.text(kv_, 1.01, f'knapsack {kv_:.1f}', color='#e8692e', fontsize=10.5, va='bottom', ha='center', transform=ax.get_xaxis_transform())
        for j, (n, a) in enumerate(rows):
            if not all(all(t in a for t in FAM_[f]) for f in fs): print('fig19 skip', ttl, n); continue
            yy = len(rows) - 1 - j; v = float(np.mean([_fv(a, f) for f in fs])); lo, hi = _pci(a, kn, fs)
            fsig = {f: _pci(a, kn, [f]) for f in fs}; wo = [f for f, (l, h) in fsig.items() if h < 0]
            vd = 'WIN' if lo > 0 and not wo else ('LOSS' if hi < 0 else 'tie'); c = VC_[vd]
            ax.errorbar(v, yy, xerr=[[v - (kv_ + lo)], [(kv_ + hi) - v]], fmt='o', ms=10, color=c, ecolor=c, elinewidth=2, capsize=4)
            ax.text(kv_ + hi + 0.15, yy, vd, va='center', fontsize=10, color=c, weight='bold' if vd != 'tie' else 'normal')
            print('fig19', ttl, n, round(v, 2), round(lo, 2), round(hi, 2), vd, wo)
        ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=10.5)
        ax.set_xlim(kv_ - 4.6, kv_ + 3.6); ax.grid(axis='x', alpha=0.25); ax.set_title(f'Qwen3 {ttl}', loc='left', fontsize=13, weight='bold', pad=18)
        ax.set_xlabel('8-family macro score', fontsize=10.5)
    fig.suptitle("The two Qwen3 losses are different problems. At 5.155 our search archive already holds configs that tie the knapsack (gray), and the lowest-JPRE pick finds one.\n"
                 "At 5.762 even the archive configs nearest the knapsack still lose (red): the search never reached the knapsack's config. Bars = paired 95% CI vs the knapsack.",
                 fontsize=12, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.88)); fig.savefig(f'{OUT_}/d1110_19_reach.png', dpi=150); plt.close(fig)

    # 20 — length transfer (PROJECT.md 11-20 length read): our 16K picks vs the knapsack's 16K configs re-run on HELMET 50 at 32K,
    # 4 HELMET families (recall, RAG, re-rank, ICL), family macro absolute per arm and length; filled marker = paired CI of
    # (ours - knapsack) excludes 0 at that length (same bootstrap as the standing).
    HF_ = ['Recall', 'RAG', 'Re-rank', 'ICL']
    def _ldL(D, idx, hs):
        Ln = 65536 if '65536' in hs else (32768 if '32768' in hs else 16384); o = {}
        for f in HF_:
            for t in FAM_[f]:
                fp = f'{D}/{hs}/helmet_{idx}_len{Ln}/{t[2:]}.jsonl'
                if not os.path.exists(fp): continue
                R = [json.loads(l) for l in open(fp)]
                if R and all('score' in x for x in R):
                    o[t] = {x['input_sha256']: 100 * float(x['score']) / (100 if t == 'H:msmarco_rerank_psg' and float(x['score']) > 1 else 1) for x in R}
        return o
    def _hm(a): return float(np.mean([_fv(a, f) for f in HF_]))
    LT_ = [('Llama-3.1-8B', ['4.168', '4.347', '4.527', '4.706', '4.886', '5.065', '5.245', '5.424', '5.603', '5.783'],
            lambda i, hs: _ldL(f'{A_}2611030000_Llama-3.1-8B-Instruct_{T_}_p2sel_moo4_keep', i, hs),
            lambda i, hs: _ldL(f'{A_}2610150100_Llama-3.1-8B-Instruct_{T_}_mckpfp16keep', i, hs)),
           ('Qwen3-8B', ['4.548', '4.750', '4.953', '5.155', '5.357', '5.559', '5.762', '5.964', '6.165', '6.368'],
            lambda i, hs: _ldL(f'{A_}2611030000_Qwen3-8B_{T_}_p2sel_moo4_keep', i, hs),
            lambda i, hs: _ldL(f'{A_}2611101700_Qwen3-8B_{T_}_finals', 2 * i + 1, hs))]
    fig, axs = plt.subplots(1, 2, figsize=(14, 5.6))
    for ax, (mn, B, fo, fk) in zip(axs, LT_):
        for hs, L, ls_ in (('m_helmet50_a100', '16K', '-'), ('m_helmet50_32768_a100', '32K', '--'), ('m_helmet50_65536_a100', '64K', ':')):
            xo, yo, yk, so = [], [], [], []
            for i, b in enumerate(B):
                o, k = fo(i, hs), fk(i, hs)
                if not all(t in o and t in k for f in HF_ for t in FAM_[f]): continue
                lo, hi = _pci(o, k, HF_); xo.append(float(b)); yo.append(_hm(o)); yk.append(_hm(k)); so.append(1 if lo > 0 else (-1 if hi < 0 else 0))
            if not xo: continue
            ax.plot(xo, yk, ls_, color='#e8692e', lw=1.8, label=f'knapsack {L}')
            ax.plot(xo, yo, ls_, color=C_B, lw=2.2, label=f'ours {L}')
            for x, y, sg in zip(xo, yo, so):
                ax.plot(x, y, 'o', ms=8, color=C_B if sg >= 0 else '#d1495b', mfc=('#1b8a5a' if sg > 0 else ('#d1495b' if sg < 0 else 'w')), mew=1.5)
            print('fig20', mn, L, [(x, round(a, 1), round(c, 1), sg) for x, a, c, sg in zip(xo, yo, yk, so)])
        ax.set_title(mn, loc='left', fontsize=13, weight='bold'); ax.set_xlabel('memory budget (GiB)'); ax.grid(alpha=0.25)
        ax.set_ylabel('HELMET macro (recall, RAG, re-rank, ICL)'); ax.legend(frameon=False, fontsize=9.5)
    fig.suptitle("Do 16K picks keep their standing at longer contexts? Solid = 16K, dashed = 32K, dotted = 64K (Llama only; Qwen3's native context is ~40K).\n"
                 "Blue = ours, orange = knapsack; marker on ours: green = significantly better, red = significantly worse, hollow = tie.\n"
                 "Llama's lead grows with length (16K +1.3, 32K +2.8, 64K +3.2); Qwen3's deficit grows at 32K (recall).",
                 fontsize=12, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.85)); fig.savefig(f'{OUT_}/d1110_20_length.png', dpi=150); plt.close(fig)

    # 21. Decisive-row mechanism (tests/analysis/plen2_an.py, registered 11-20 13:2x): per budget, margin erosion per decisive
    # retrieval row (FP16 far-key margin > 2; early + middle thirds; PG19 8 books at 32K) for ours and the knapsack (top), and
    # the HELMET 32K macro of the same two configs (bottom). Absolute values per arm, no differences plotted.
    def _rdP(m, L):
        o = {}
        for f in glob.glob(f'{A_}2611201330_plen2/{m}/L{L}/shard*.jsonl'):
            for x in map(json.loads, open(f)): o[x['id']] = x
        return o
    def _stP(x, layers, num, den):
        a = b = 0.0
        for d in x['LG']:
            for l in layers:
                if d[l] is None: continue
                s = np.array(d[l]); a += s[num].sum(); b += s[den].sum()
        return a / max(b, 1e-9)
    PM_ = {'Llama-3.1-8B': 'Llama-3.1-8B-Instruct', 'Qwen3-8B': 'Qwen3-8B'}
    fig, axs = plt.subplots(2, 2, figsize=(14, 9.0), sharex='col')
    for c, (mn, B, fo, fk) in enumerate(LT_):
        R = _rdP(PM_[mn], 32768)
        if not R: continue
        nl = len(R['FP16']['LG'][0]); EM = range(0, 2 * nl // 3)
        sh = _stP(R['FP16'], range(nl), 8, 5)
        xs, eo, ek, ho, hk, sg = [], [], [], [], [], []
        for i, b in enumerate(B):
            if f'S0:{b}' not in R or f'knap:{b}' not in R: continue
            o, k = fo(i, 'm_helmet50_32768_a100'), fk(i, 'm_helmet50_32768_a100')
            if not all(t in o and t in k for f in HF_ for t in FAM_[f]): continue
            lo, hi = _pci(o, k, HF_)
            xs.append(float(b)); eo.append(_stP(R[f'S0:{b}'], EM, 7, 8)); ek.append(_stP(R[f'knap:{b}'], EM, 7, 8))
            ho.append(_hm(o)); hk.append(_hm(k)); sg.append(1 if lo > 0 else (-1 if hi < 0 else 0))
        from scipy.stats import spearmanr; rho = spearmanr(np.subtract(eo, ek), np.subtract(ho, hk))[0]
        print('fig21', mn, f'decisive share {sh:.3f}', [(x, round(a, 2), round(b_, 2), round(p, 1), round(q, 1), s) for x, a, b_, p, q, s in zip(xs, eo, ek, ho, hk, sg)], f'rho {rho:+.2f}')
        a1, a2 = axs[0, c], axs[1, c]
        for ax in (a1, a2):
            for x, a, b_ in zip(xs, eo, ek):
                ax.axvspan(x - 0.045, x + 0.045, color=('#d1495b' if a > b_ else '#1b8a5a'), alpha=0.08, lw=0)
        a1.plot(xs, ek, '-o', color='#e8692e', lw=1.8, ms=5, label='knapsack')
        a1.plot(xs, eo, '-o', color=C_B, lw=2.2, ms=5, label='ours')
        a1.set_title(f'{mn}: decisive-row damage at 32K\n(decisive = {100 * sh:.1f}% of far rows)', loc='left', fontsize=11.5, weight='bold')
        a1.set_ylabel('margin lost per decisive row (logits)\nlower = matching kept'); a1.grid(alpha=0.25); a1.legend(frameon=False, fontsize=9.5)
        a2.plot(xs, hk, '-', color='#e8692e', lw=1.8, label='knapsack')
        a2.plot(xs, ho, '-', color=C_B, lw=2.2, label='ours')
        for x, y, s in zip(xs, ho, sg):
            a2.plot(x, y, 'o', ms=8, color=C_B if s >= 0 else '#d1495b', mfc=('#1b8a5a' if s > 0 else ('#d1495b' if s < 0 else 'w')), mew=1.5)
        a2.set_title(f'{mn}: HELMET at 32K, same configs\n(rank corr. of the two gaps over budgets = {rho:+.2f})', loc='left', fontsize=11.5, weight='bold')
        a2.set_ylabel('HELMET macro at 32K'); a2.set_xlabel('memory budget (GiB)'); a2.grid(alpha=0.25)
    fig.suptitle("Red band = our pick damages decisive retrieval rows more than the knapsack; green band = less. Llama's big 32K wins (4.527, 4.706) sit where ours\n"
                 "damages them much less; all 3 Qwen3 losses (4.750-5.155) where ours damages them more. Above ~5.2 GiB HELMET saturates.\n"
                 "Decisive row = an attention row whose FP16 top far key beats the rest by > 2 logits (PG19, 8 books, early + middle layers).\n"
                 "Bottom markers on ours: green = significantly better than the knapsack, red = significantly worse, hollow = tie.",
                 fontsize=12, x=0.01, ha='left')
    fig.subplots_adjust(left=0.07, right=0.98, top=0.80, bottom=0.07, hspace=0.42, wspace=0.18); fig.savefig(f'{OUT_}/d1110_21_decisive.png', dpi=150); plt.close(fig)

    # 22. Retrieval vs long generation on Qwen3 (tests/analysis/lg_an.py data, lgv2 50 items; HELMET 32K as fig 21):
    # absolute score per arm at the 4 budgets where the long-generation comparison ran. * = paired 95% CI excludes 0.
    rgT = np.random.default_rng(0)
    def _lgr(d, i, s):
        if s == 'lgb_30':                                     # LongGenBench rows (existence test, H200; 20 items)
            f = glob.glob(f'{A_}{d}/m_lgb_h200/longgen_{i}/lgb_30*.jsonl')
            if not f: return None
            R = {x['input_sha256']: x for x in map(json.loads, open(f[0]))}
            return R if len(R) >= 20 else None
        f = glob.glob(f'{A_}{d}/m_lgv2_a100/longgen_{i}/{s}_s0_n50.jsonl')
        if not f: return None
        R = {x['input_sha256']: x for x in map(json.loads, open(f[0]))}
        return R if len(R) >= 50 else None
    QB_ = [(1, 3, '4.750'), (2, 5, '4.953'), (3, 7, '5.155'), (6, 13, '5.762')]
    QO_, QK_ = f'2611030000_Qwen3-8B_{T_}_p2sel_moo4_keep', f'2611101700_Qwen3-8B_{T_}_finals'
    _, Bq, foq, fkq = LT_[1]
    panels = []
    hv = []
    for io, ik, b in QB_:
        o, k = foq(io, 'm_helmet50_32768_a100'), fkq(io, 'm_helmet50_32768_a100'); lo, hi = _pci(o, k, HF_)
        hv.append((_hm(o), _hm(k), lo > 0 or hi < 0, None, None))
    panels.append(('HELMET at 32K (retrieval-heavy macro)', hv))
    for s, nm in (('math500', 'MATH-500, thinking (long reasoning)'), ('lgb_30', 'LongGenBench (30 answers in one output)'),
                  ('lp_tom_tracking_0.5k', 'LongProc tom_tracking (state tracking)')):
        v = []
        for io, ik, b in QB_:
            a, c = _lgr(QO_, io, s), _lgr(QK_, ik, s)
            if a is None or c is None: v.append(None); continue
            ks = sorted(set(a) & set(c)); d = np.array([100 * (a[q]['score'] - c[q]['score']) for q in ks])
            bs = [d[rgT.integers(len(d), size=len(d))].mean() for _ in range(4000)]; lo, hi = np.percentile(bs, [2.5, 97.5])
            stk = s == 'math500'                              # cut-off outputs are never correct only on MATH-500 (checked); elsewhere they score partially
            v.append((100 * np.mean([a[q]['score'] for q in ks]), 100 * np.mean([c[q]['score'] for q in ks]), lo > 0 or hi < 0,
                      100 * np.mean([a[q]['truncated'] for q in ks]) if stk else None, 100 * np.mean([c[q]['truncated'] for q in ks]) if stk else None))
        panels.append((nm, v))
    print('fig22', [(nm, [None if x is None else tuple(round(float(y), 1) if isinstance(y, (float, np.floating)) else y for y in x) for x in v]) for nm, v in panels])
    fig, axs = plt.subplots(1, 4, figsize=(19, 5.2))
    xb = np.arange(len(QB_)); w = 0.38
    for ax, (nm, v) in zip(axs, panels):
        for j, x in enumerate(v):
            if x is None: ax.text(xb[j], 3, 'not run', ha='center', fontsize=9, color='#7a7a7a'); continue
            ax.bar(xb[j] - w / 2, x[0], w, color=C_B, label='ours' if j == 0 else None)
            ax.bar(xb[j] + w / 2, x[1], w, color='#e8692e', label='knapsack' if j == 0 else None)
            tops = [x[0], x[1]]
            if x[3] is not None and max(x[3], x[4]) >= 5:      # truncated outputs are never correct (checked): stack them on top, hatched
                for dx, y0, h_, c_ in ((-w / 2, x[0], x[3], C_B), (w / 2, x[1], x[4], '#e8692e')):
                    if h_ > 0: ax.bar(xb[j] + dx, h_, w, bottom=y0, facecolor='white', edgecolor=c_, hatch='///', lw=0.8,
                                      label='cut off at the output cap (looping; never correct)' if (j == 0 and dx < 0) else None)
                tops = [x[0] + x[3], x[1] + x[4]]
            if x[2]: ax.text(xb[j], max(tops) + 2, '*', ha='center', fontsize=16, weight='bold')
            for dx, y in ((-w / 2, x[0]), (w / 2, x[1])):
                if y >= 10: ax.text(xb[j] + dx, y / 2, f'{y:.0f}', ha='center', va='center', fontsize=9, color='white', weight='bold')
                else: ax.text(xb[j] + dx, 1.0, f'{y:.0f}', ha='center', va='bottom', fontsize=9, color='#222222', weight='bold')
        ax.set_xticks(xb); ax.set_xticklabels([b + (' GiB' if j == 0 else '') for j, (_, _, b) in enumerate(QB_)])
        ax.set_ylim(0, 108); ax.set_xlim(-0.6, len(QB_) - 0.4); ax.set_title(nm, loc='left', fontsize=11.5, weight='bold'); ax.grid(axis='y', alpha=0.25)
    axs[0].set_ylabel('score (%)'); axs[0].legend(frameon=False, fontsize=10, loc='upper left')
    from matplotlib.patches import Patch as _Pt
    axs[2].legend(handles=[_Pt(color=C_B, label='ours'), _Pt(color='#e8692e', label='knapsack'),
                           _Pt(facecolor='white', edgecolor='#555555', hatch='///', label='MATH-500: cut off at the cap (looping; never correct)')],
                  frameon=False, fontsize=9.5, loc='upper left')
    fig.suptitle("Qwen3: at 4.750 / 4.953 our picks trade 7 HELMET points for 16-20 MATH-500 points (the knapsack's outputs loop until the cap, hatched).\n"
                 "At 5.155 / 5.762 - the two budgets we LOSE - the knapsack is as good or better on long generation too: those losses are a search deficit.  * = paired 95% CI excludes 0.",
                 fontsize=12, x=0.01, ha='left')
    fig.subplots_adjust(left=0.05, right=0.99, top=0.82, bottom=0.08, wspace=0.15); fig.savefig(f'{OUT_}/d1110_22_tradeoff.png', dpi=150); plt.close(fig)

    # 23. Axis-alone map at 32K (tests/analysis/ax_bench.py, registered 11-21 01:3x): 21 configs per model, one axis x depth third
    # degraded, the rest FP16. Left: HELMET 32K macro damage vs FP16 (points); right: J increase vs FP16 for the same configs.
    AXF_ = {'Recall': ['json_kv'], 'RAG': ['kilt_nq', 'kilt_triviaqa', 'kilt_hotpotqa', 'kilt_popqa'], 'Re-rank': ['msmarco_rerank_psg'],
            'ICL': ['icl_trec_coarse', 'icl_trec_fine', 'icl_banking77', 'icl_clinic150']}
    def _axl(D, idx):
        o = {}
        for ts in AXF_.values():
            for t in ts:
                fp = f'{D}/m_helmet50_32768_h200/helmet_{idx}_len32768/{t}.jsonl'
                if not os.path.exists(fp): continue
                R = [json.loads(l) for l in open(fp)]
                if R and all('score' in x for x in R): o[t] = np.mean([100 * float(x['score']) / (100 if t == 'msmarco_rerank_psg' and float(x['score']) > 1 else 1) for x in R])
        return {f: np.mean([o[t] for t in ts]) for f, ts in AXF_.items() if all(t in o for t in ts)}
    AXR_ = [('qk2', 'q / k weights, 2-bit'), ('vo2', 'v / o weights, 2-bit'), ('mlp2', 'MLP weights, 2-bit'), ('kc2', 'K cache, 2-bit'),
            ('vc2', 'V cache, 2-bit'), ('kp64', 'K: 64 channels pruned'), ('vp64', 'V: 64 channels pruned')]
    MAPS_ = []
    for mn, mdir in (('Qwen3-8B', 'Qwen3-8B'), ('Llama-3.1-8B', 'Llama-3.1-8B-Instruct')):
        D = f'{A_}2611210130_{mdir}_{T_}_axisalone'
        if not os.path.exists(D + '/archs.csv'): continue
        AA = list(csv.DictReader(open(D + '/archs.csv'))); H = {r['who']: _axl(D, int(r['idx'])) for r in AA}
        RJ = {}
        for fp in glob.glob(f'{A_}2611210100_axis32/{mdir}/L32768/shard*.jsonl'):
            for x in map(json.loads, open(fp)): RJ[x['id']] = float(np.mean(x['J']))
        if 'FP16' not in H or len(H['FP16']) < 4 or 'FP16' not in RJ: continue
        F = np.mean(list(H['FP16'].values()))
        dm = np.full((7, 3), np.nan); dj = np.full((7, 3), np.nan)
        for i, (a, _) in enumerate(AXR_):
            for j, t in enumerate('EML'):
                c = f'{a}_{t}'
                if c in H and len(H[c]) == 4: dm[i, j] = F - np.mean(list(H[c].values()))
                if c in RJ: dj[i, j] = RJ[c] - RJ['FP16']
        if np.isnan(dm).any(): print('fig23', mn, 'incomplete', int(np.isnan(dm).sum())); continue
        print('fig23', mn, f'FP16 {F:.1f}', np.round(dm, 1).tolist(), np.round(dj, 4).tolist())
        MAPS_.append((mn, F, dm, dj))
    if MAPS_:
        fig, axs = plt.subplots(len(MAPS_), 2, figsize=(12.5, 5.0 * len(MAPS_)), squeeze=False)
        for r, (mn, F, dm, dj) in enumerate(MAPS_):
            for ax, M, ttl, fmt in ((axs[r, 0], dm, f'{mn} - HELMET 32K: points lost vs FP16 ({F:.1f})', '{:.1f}'),
                                    (axs[r, 1], dj, f'{mn} - J (our search score): increase vs FP16', '{:.3f}')):
                ax.imshow(np.clip(M, 0, None), cmap='Blues', aspect='auto', vmin=0, vmax=np.nanmax(M))
                for i in range(7):
                    for j in range(3):
                        v = M[i, j]; ax.text(j, i, fmt.format(0.0 if abs(v) < (0.05 if fmt == '{:.1f}' else 5e-4) else v), ha='center', va='center', fontsize=10.5, color='white' if v > 0.55 * np.nanmax(M) else '#222222')
                ax.set_xticks(range(3)); ax.set_xticklabels(['early third', 'middle third', 'late third']); ax.set_yticks(range(7))
                ax.set_yticklabels([n for _, n in AXR_] if ax is axs[r, 0] else []); ax.set_title(ttl, loc='left', fontsize=11.5, weight='bold')
                for sp in ax.spines.values(): sp.set_visible(False)
        fig.suptitle("Each part degraded alone at 32K (everything else FP16). Where the benchmark loses points differs by model: Qwen3 in middle-third\n"
                     "attention (q / k, v / o, K cache); Llama in early q / k and early MLP. J reacts most to early MLP on both - right for Llama, wrong for Qwen3.",
                     fontsize=12, x=0.01, ha='left')
        fig.subplots_adjust(left=0.17, right=0.99, top=0.90 if len(MAPS_) > 1 else 0.83, bottom=0.05, wspace=0.08, hspace=0.28)
        fig.savefig(f'{OUT_}/d1110_23_axisalone.png', dpi=150); plt.close(fig)

    # 25. Same single-part configs on long generation (tests/analysis/ax_gen.py, registered 11-21 21:0x; LongGenBench lgb:30):
    # points lost PER GiB SAVED, HELMET 32K vs LongGenBench, mean over the 3 depth thirds per part. A model is drawn once >= 18 / 21
    # generation cells exist. Absolute per-benchmark values side by side (no differences drawn).
    sys.path.insert(0, REPO)
    from utils.func import get_net_info as _gni
    def _lgbrows(D, i):
        for x in ('m_lgb_h200', 'm_lgb_pro'):
            f = glob.glob(f'{D}/{x}/longgen_{i}/lgb_30*.jsonl')
            if f: return [json.loads(l) for l in open(f[0])]
        return None
    GEN_ = []
    for mn, mdir, cf in (('Qwen3-8B', 'Qwen3-8B', 'qwen3'), ('Llama-3.1-8B', 'Llama-3.1-8B-Instruct', 'llama')):
        D = f'{A_}2611210130_{mdir}_{T_}_axisalone'; mp = [m for m in MAPS_ if m[0] == mn]
        if not os.path.exists(D + '/archs.csv') or not mp: continue
        cfg = json.load(open(f'config/{cf}.json'))[mdir]
        gib = lambda a: _gni(a, cfg, {'w': 128, 'k': 128, 'v': 128}, n_token=16384, residual_length=128, attn_sink=8)['memory'] / 2 ** 30
        AA = list(csv.DictReader(open(D + '/archs.csv'))); F = _lgbrows(D, int(AA[0]['idx']))
        if not F: continue
        fa = 100 * np.mean([r['score'] for r in F]); g0 = gib(json.loads(AA[0]['arch_json']))
        hel, gen, n = {}, {}, 0
        for r in AA[1:]:
            a, t = r['who'].rsplit('_', 1); g = g0 - gib(json.loads(r['arch_json']))
            i_ = [k for k, _ in AXR_].index(a); j_ = 'EML'.index(t)
            hel.setdefault(a, []).append(mp[0][2][i_, j_] / g)
            R = _lgbrows(D, int(r['idx']))
            if R is not None: gen.setdefault(a, []).append((fa - 100 * np.mean([x['score'] for x in R])) / g); n += 1
        print('fig25', mn, f'gen cells {n}/21', {a: (round(float(np.mean(hel[a])), 1), round(float(np.mean(gen[a])), 1) if a in gen else None) for a in hel})
        if n >= 18: GEN_.append((mn, fa, hel, gen))
    if GEN_:
        fig, axs = plt.subplots(1, len(GEN_), figsize=(11.5 if len(GEN_) == 1 else 15, 5.4), squeeze=False)
        for ax, (mn, fa, hel, gen) in zip(axs[0], GEN_):
            xs = np.arange(len(AXR_)); w = 0.38
            hv = [np.mean(hel[a]) for a, _ in AXR_]; gv = [np.mean(gen[a]) if a in gen else np.nan for a, _ in AXR_]
            ax.bar(xs - w / 2, hv, w, color='#5b8fd0', label='HELMET 32K (retrieval)')
            ax.bar(xs + w / 2, gv, w, color='#9b59b6', label=f'LongGenBench (long output; FP16 {fa:.0f}%)')
            off = 0.015 * np.nanmax(hv + gv)
            for x, y in zip(xs - w / 2, hv): ax.text(x, max(y, 0) + off, f'{y:.0f}', ha='center', fontsize=8.5)
            for x, y in zip(xs + w / 2, gv):
                if not np.isnan(y): ax.text(x, max(y, 0) + off, f'{y:.0f}', ha='center', fontsize=8.5)
            ax.set_xticks(xs); ax.set_xticklabels(['q / k weights\n2-bit', 'v / o weights\n2-bit', 'MLP weights\n2-bit', 'K cache\n2-bit', 'V cache\n2-bit', 'K: 64 ch.\npruned', 'V: 64 ch.\npruned'], fontsize=9)
            ax.set_title(f'{mn}: points lost per GiB saved (mean of 3 depth thirds)', loc='left', fontsize=11, weight='bold')
            ax.axhline(0, color='#999999', lw=0.8); ax.grid(axis='y', alpha=0.25); ax.legend(frameon=False, fontsize=9.5)
        fig.suptitle("Per GiB saved, retrieval and long generation both lose far more to attention parts than to MLP weights, on both models:\n"
                     "the two task types do NOT price MLP vs attention in opposite directions. Long generation is also very sensitive to K / V channel pruning.",
                     fontsize=12, x=0.01, ha='left')
        fig.subplots_adjust(left=0.06, right=0.99, top=0.80, bottom=0.16, wspace=0.15)
        fig.savefig(f'{OUT_}/d1110_25_genmap.png', dpi=150); plt.close(fig)

    # 26. Reliability ceiling of the single-part maps (tests/analysis/map_ceiling.py, 11-22): Spearman over the 21 cells (damage per GiB)
    # of each benchmark map with the mean rank of the OTHER two benchmark maps (the ceiling one benchmark reaches for another), vs the
    # generic-text readings J / C / dCE. Values parsed from the analysis script's own output (no hand-copied numbers).
    import subprocess as _sp
    _out = _sp.run([sys.executable, 'tests/analysis/map_ceiling.py'], capture_output=True, text=True, cwd=REPO).stdout
    CEIL_, _m = {}, None
    for ln in _out.splitlines():
        if ln.startswith('== '): _m = ln.split()[1].rstrip(':'); CEIL_[_m] = {}
        mm = re.match(r'\s+(\S+): mean rank of the OTHER two benchmarks ([+-][\d.]+) \| J ([+-][\d.]+) \| C ([+-][\d.]+) \| dCE ([+-][\d.]+)', ln)
        if mm and _m: CEIL_[_m][mm.group(1)] = [float(mm.group(k)) for k in range(2, 6)]
    print('fig26', CEIL_)
    if len(CEIL_) == 2 and all(len(v) == 3 for v in CEIL_.values()):
        fig, axs = plt.subplots(1, 2, figsize=(14.5, 5.0), sharey=True)
        lab = {'HELMET32K': 'HELMET 32K\n(retrieval)', 'LongBench16K': 'LongBench 16K\n(understanding)', 'LongGen': 'LongGenBench\n(long output)'}
        cols = [('the other two benchmarks', '#9a9890'), ('J (our search score)', C_B), ('C (far-context part of J)', '#2ca25f'), ('dCE (loss on true tokens)', '#9b59b6')]
        for ax, (mn, D) in zip(axs, (('Qwen3-8B', CEIL_.get('Qwen3-8B')), ('Llama-3.1-8B', CEIL_.get('Llama-3.1-8B-Instruct')))):
            ks = list(D); xs = np.arange(len(ks)); w = 0.2
            for j, (nm, c) in enumerate(cols):
                ys = [D[k][j] for k in ks]
                ax.bar(xs + (j - 1.5) * w, ys, w, color=c, label=nm)
                for x, y in zip(xs + (j - 1.5) * w, ys): ax.text(x, y + 0.015, f'{y:.2f}', ha='center', fontsize=8)
            ax.set_xticks(xs); ax.set_xticklabels([lab[k] for k in ks]); ax.set_ylim(0, 1.12); ax.grid(axis='y', alpha=0.25)
            ax.set_title(f'{mn}: how well each ranks the 21 single-part configs', loc='left', fontsize=11, weight='bold')
        axs[0].set_ylabel('Spearman with that benchmark (damage per GiB)'); axs[1].legend(frameon=False, fontsize=9.5, loc='upper center', ncol=2)
        fig.suptitle("On Qwen3, HELMET and LongBench agree with each other far better than any prose-based score agrees with them (grey vs colours);\n"
                     "on Llama, J already matches or beats the agreement between benchmarks - there is no headroom for a better generic score.",
                     fontsize=12, x=0.01, ha='left')
        fig.subplots_adjust(left=0.06, right=0.99, top=0.83, bottom=0.14, wspace=0.05)
        fig.savefig(f'{OUT_}/d1110_26_ceiling.png', dpi=150); plt.close(fig)

    # 24. Selection by the benchmark price map (registered 11-21 15:5x, tests/analysis/sel_dn.py + dnsel_verdict.py): per budget the
    # in-box shortlist's argmin D_n (HELMET 32K axis-alone map) vs our J pick (S0) and the knapsack, HELMET 50 @16K + LongBench 16K.
    # Absolute 4-family macro per arm on each benchmark (items common to all three arms); red ring = 8-family LOSS vs the knapsack.
    import io as _io, contextlib as _cl
    sys.path.insert(0, TW_)
    with _cl.redirect_stdout(_io.StringIO()): from keepfix import FAM as FAM_, load as load_
    def _per(a, b): return {f: [np.array([a[t][k] - b[t][k] for k in sorted(set(a[t]) & set(b[t]))]) for t in ts] for f, ts in FAM_.items() if all(t in a and t in b for t in ts)}
    def _mac(P, idx=None): return np.mean([np.mean([(p if idx is None else p[idx[f][j]]).mean() for j, p in enumerate(Pp)]) for f, Pp in P.items()])
    def _loss(a, b):
        r_ = np.random.default_rng(0); P = _per(a, b)
        if len(P) < 8: return None
        bad = any(np.percentile([np.mean([p[r_.integers(len(p), size=len(p))].mean() for p in Pp]) for _ in range(2000)], 97.5) < 0 for Pp in P.values())
        hi = np.percentile([_mac(P, {f: [r_.integers(len(p), size=len(p)) for p in Pp] for f, Pp in P.items()}) for _ in range(2000)], 97.5)
        return bad and hi < 0
    def _fam(arms, fs):
        out = []
        for a in arms:
            v = []
            for f in fs:
                ts = FAM_[f]
                if not all(all(t in x for x in arms) for t in ts): return None
                v.append(np.mean([np.mean([a[t][k] for k in set.intersection(*[set(x[t]) for x in arms])]) for t in ts]))
            out.append(np.mean(v))
        return out
    HF4_, LF4_ = ['Recall', 'RAG', 'Re-rank', 'ICL'], ['Single-doc QA', 'Few-shot', 'Summarization', 'Code']
    SEL_ = []
    for mn, mdir, KN, kf in (('Qwen3-8B', 'Qwen3-8B', f'2611101700_Qwen3-8B_{T_}_finals', lambda i: 2 * i + 1),
                             ('Llama-3.1-8B', 'Llama-3.1-8B-Instruct', f'2610150100_Llama-3.1-8B-Instruct_{T_}_mckpfp16keep', lambda i: i)):
        OD, KD, DD = f'{A_}2611030000_{mdir}_{T_}_p2sel_moo4_keep', f'{A_}{KN}', f'{A_}2611211600_{mdir}_{T_}_dnpick'
        if not os.path.exists(DD + '/archs.csv'): continue
        S0r, DPr = list(csv.DictReader(open(OD + '/archs.csv'))), list(csv.DictReader(open(DD + '/archs.csv')))
        rowsS = []
        for i in range(10):
            same = json.loads(DPr[i]['arch_json']) == json.loads(S0r[i]['arch_json'])
            with _cl.redirect_stdout(_io.StringIO()):
                s, k = load_(OD, 'm_helmet50_a100', 'm_lb16k_a100', i), load_(KD, 'm_helmet50_a100', 'm_lb16k_a100', kf(i))
                d = s if same else load_(DD, 'm_helmet50_a100', 'm_lb16k_a100', i)
            rowsS.append((S0r[i]['budget'], _fam([k, s, d], HF4_), _fam([k, s, d], LF4_), _loss(d, k), _loss(s, k)))
        print('fig24', mn, [(b, None if h is None else np.round(h, 1).tolist(), None if l is None else np.round(l, 1).tolist(), ld, ls) for b, h, l, ld, ls in rowsS])
        SEL_.append((mn, rowsS))
    if SEL_:
        fig, axs = plt.subplots(2, len(SEL_), figsize=(7.2 * len(SEL_), 8.4), squeeze=False)
        for c, (mn, rowsS) in enumerate(SEL_):
            xs = np.arange(10)
            for r, (gi, gn) in enumerate(((1, 'HELMET 16K (the families the map was built from)'), (2, 'LongBench 16K (families the map never saw)'))):
                ax = axs[r, c]
                for j, (lab, col, mk) in enumerate((('knapsack', '#e8692e', 's'), ('ours (J pick)', C_B, 'o'), ('pick by the price map', '#2ca25f', '^'))):
                    xv = [x for x, rw in zip(xs, rowsS) if rw[gi] is not None]; yv = [rw[gi][j] for rw in rowsS if rw[gi] is not None]
                    ax.plot(xv, yv, '-', marker=mk, color=col, lw=1.8, ms=7, label=lab)
                    if j == 2:
                        for x, rw in zip(xs, rowsS):
                            if rw[3] and rw[gi] is not None: ax.scatter([x], [rw[gi][2]], s=260, facecolors='none', edgecolors='#c0392b', lw=2.2, zorder=5)
                ax.set_xticks(xs); ax.set_xticklabels([rw[0] for rw in rowsS], fontsize=8.5, rotation=30)
                ax.set_title(f'{mn} - {gn}', loc='left', fontsize=11, weight='bold'); ax.grid(axis='y', alpha=0.25)
                if c == 0: ax.set_ylabel('4-family macro (points)')
                if r == 1: ax.set_xlabel('memory budget (GiB); gaps = LongBench not run (stopped after the decision)', fontsize=9.5)
        axs[0, 0].legend(frameon=False, fontsize=9.5, loc='lower right')
        axs[0, 0].scatter([], [], s=200, facecolors='none', edgecolors='#c0392b', lw=2.2, label='map pick LOSES to the knapsack (8 families)')
        axs[0, 0].legend(frameon=False, fontsize=9.5, loc='lower right')
        nl = sum(bool(rw[3]) for _, R in SEL_ for rw in R); nl0 = sum(bool(rw[4]) for _, R in SEL_ for rw in R)
        fig.suptitle(f"Picking configs by the benchmark price map (it ranks held-out pairs better than J) selects WORSE: {nl} losses to the knapsack\n"
                     f"vs {nl0} for our J picks. It moves bits into attention and the K cache; gains sit on HELMET, losses on LongBench code / summarization.",
                     fontsize=12, x=0.01, ha='left')
        fig.subplots_adjust(left=0.07, right=0.99, top=0.88, bottom=0.10, hspace=0.42, wspace=0.12)
        fig.savefig(f'{OUT_}/d1110_24_mapselect.png', dpi=150); plt.close(fig)
    print('wrote', sorted(os.listdir(OUT_)))


def _figs_1122():
    """11-22 problem-centred report (SJ/ppt/261110/261110_actquant_progress.md): one figure per problem, absolute values per arm.
      d1122_1_regret.png     regret per budget, ours vs knapsack, both models at 16K / 32K (tests/analysis/regret.py logic)
      d1122_2_prices.png     P1: J's price vs the benchmark's price of each part x depth (21 single-part configs, per GiB, share)
      d1122_3_silent.png     P1/P2: J per arm per budget on held-out documents (jcurse) - J prefers ours even where we lose
      d1122_4_resolution.png P3: 8-family macro per arm with per-arm item-bootstrap CI, both models
      d1122_5_timeline.png   P4: what was tried 11-14 .. 11-22 and how it ended (from the PROJECT.md log)"""
    import io as _io, contextlib as _cl, subprocess as _sp
    from scipy.stats import spearmanr
    OUT_ = os.path.join(FIG, '261110'); os.makedirs(OUT_, exist_ok=True); os.chdir(REPO)
    A_ = 'save/awq_table/'; T_ = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'
    C_O, C_K, C_G = '#2f6db3', '#e8692e', '#8a8a8a'
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    MODS = [('Qwen3-8B', 'Qwen3-8B', 'qwen3', f'2611101700_Qwen3-8B_{T_}_finals', lambda i: 2 * i + 1),
            ('Llama-3.1-8B', 'Llama-3.1-8B-Instruct', 'llama', f'2610150100_Llama-3.1-8B-Instruct_{T_}_mckpfp16keep', lambda i: i)]
    VERD = {'Qwen3-8B': {'5.155': 'LOSS', '5.762': 'LOSS'}, 'Llama-3.1-8B': {'4.168': 'WIN', '4.347': 'WIN'}}   # registered 16K 8-family verdict (11-14)

    # ---- 1. regret per budget (same definition as tests/analysis/regret.py: best known config chosen on half the items, read on the other half)
    HF = {'Recall': ['json_kv'], 'RAG': ['kilt_nq', 'kilt_triviaqa', 'kilt_hotpotqa', 'kilt_popqa'], 'Re-rank': ['msmarco_rerank_psg'],
          'ICL': ['icl_trec_coarse', 'icl_trec_fine', 'icl_banking77', 'icl_clinic150']}
    def _lh(D, sub, idx, L):
        o = {}
        for ts in HF.values():
            for t in ts:
                f = f'{D}/{sub}/helmet_{idx}_len{L}/{t}.jsonl'
                if not os.path.exists(f): return None
                R = [json.loads(l) for l in open(f)]
                if not (R and all('score' in x for x in R)): return None
                o[t] = {x['input_sha256']: 100 * float(x['score']) / (100 if t == 'msmarco_rerank_psg' and float(x['score']) > 1 else 1) for x in R}
        return o
    def _mac(X, keys): return np.mean([np.mean([np.mean([X[t][k] for k in keys[t]]) for t in ts]) for ts in HF.values()])
    rg = np.random.default_rng(0); REG = {}
    for mn, md, cf, KN, kf in MODS:
        OD = f'{A_}2611030000_{md}_{T_}_p2sel_moo4_keep'; KD = f'{A_}{KN}'; PD = f'{A_}2611130100_{md}_{T_}_top5'
        S0 = list(csv.DictReader(open(OD + '/archs.csv'))); P5 = list(csv.DictReader(open(PD + '/archs.csv')))
        for L, sub in ((16384, 'm_helmet50_a100'), (32768, 'm_helmet50_32768_a100')):
            rows = []
            for i in range(10):
                b = S0[i]['budget']; C = {'ours': _lh(OD, sub, i, L), 'knap': _lh(KD, sub, kf(i), L)}
                for r in P5:
                    if r['budget'] == b: C[r['who']] = _lh(PD, sub, int(r['idx']), L)
                C = {k: v for k, v in C.items() if v}
                if 'ours' not in C or 'knap' not in C: continue
                k0 = {t: sorted(set.intersection(*[set(v[t]) for v in C.values()])) for t in C['ours']}
                reg = {'ours': [], 'knap': []}
                for _ in range(300):
                    Ah = {t: [k for k in ks if rg.random() < .5] for t, ks in k0.items()}; Bh = {t: [k for k in ks if k not in set(Ah[t])] for t, ks in k0.items()}
                    best = max(C, key=lambda c: _mac(C[c], Ah)); bv = _mac(C[best], Bh)
                    for a in reg: reg[a].append(bv - _mac(C[a], Bh))
                rows.append((b, np.mean(reg['ours']), np.mean(reg['knap'])))
            REG[(mn, L)] = rows
    print('d1122 regret', {k: [(b, round(o, 2), round(q, 2)) for b, o, q in v] for k, v in REG.items()})
    fig, axs = plt.subplots(2, 2, figsize=(14, 7.6), sharey='row')
    for r, (mn, *_r) in enumerate(MODS):
        for c, L in enumerate((16384, 32768)):
            ax = axs[r, c]; R = REG.get((mn, L), [])
            if not R: continue
            xs = np.arange(len(R)); o = [x[1] for x in R]; q = [x[2] for x in R]
            ax.plot(xs, o, '-o', color=C_O, lw=2.2, ms=6, label=f'ours (mean {np.mean(o):.2f})')
            ax.plot(xs, q, '-s', color=C_K, lw=2.2, ms=6, label=f'knapsack (mean {np.mean(q):.2f})')
            ax.axhline(0, color='#999999', lw=0.8)
            for j, (b, _, _) in enumerate(R):
                v = VERD[mn].get(b) if L == 16384 else None
                if v: ax.axvspan(j - 0.4, j + 0.4, color='#d1495b' if v == 'LOSS' else '#1b8a5a', alpha=0.12, lw=0)
            ax.set_xticks(xs); ax.set_xticklabels([x[0] for x in R], fontsize=8.5, rotation=30)
            ax.set_title(f'{mn} at {L // 1024}K', loc='left', fontsize=11.5, weight='bold'); ax.grid(axis='y', alpha=0.25)
            ax.legend(frameon=False, fontsize=9.5, loc='upper right')
        axs[r, 0].set_ylabel('regret (HELMET points below\nthe best known config)')
    for ax in axs[1]: ax.set_xlabel('memory budget (GiB); shaded = registered 16K verdict (red LOSS, green WIN)', fontsize=9.5)
    fig.suptitle("How far each method's pick is from the best config anyone has found (lower = better). Llama: ours is at the best known, the knapsack is not.\n"
                 "Qwen3: ours falls behind, and further at 32K - the gap the two Qwen3 losses come from.", fontsize=12, x=0.01, ha='left')
    fig.subplots_adjust(left=0.08, right=0.99, top=0.86, bottom=0.1, hspace=0.5, wspace=0.06)
    fig.savefig(f'{OUT_}/d1122_1_regret.png', dpi=150); plt.close(fig)

    # ---- 2. J's price vs the benchmark's price per part x depth (21 single-part configs, damage per GiB saved, as a share of the total)
    from utils.func import get_net_info as _gni
    AXR = [('qk2', 'q/k'), ('vo2', 'v/o'), ('mlp2', 'MLP'), ('kc2', 'K cache'), ('vc2', 'V cache'), ('kp64', 'K prune'), ('vp64', 'V prune')]
    TH = {'E': 'early', 'M': 'mid', 'L': 'late'}
    def _hel(D, idx):
        o = {}
        for ts in HF.values():
            for t in ts:
                fp = f'{D}/m_helmet50_32768_h200/helmet_{idx}_len32768/{t}.jsonl'
                if not os.path.exists(fp): return None
                R = [json.loads(l) for l in open(fp)]
                o[t] = np.mean([100 * float(x['score']) / (100 if t == 'msmarco_rerank_psg' and float(x['score']) > 1 else 1) for x in R])
        return np.mean([np.mean([o[t] for t in ts]) for ts in HF.values()])
    PR = []
    for mn, md, cf, KN, kf in MODS:
        D = f'{A_}2611210130_{md}_{T_}_axisalone'; AA = list(csv.DictReader(open(D + '/archs.csv')))
        cfg = json.load(open(f'config/{cf}.json'))[md]
        gib = lambda a: _gni(a, cfg, {'w': 128, 'k': 128, 'v': 128}, n_token=32768, residual_length=128, attn_sink=8)['memory'] / 2 ** 30
        RJ = {}
        for fp in glob.glob(f'{A_}2611210100_axis32/{md}/L32768/shard*.jsonl'):
            for x in map(json.loads, open(fp)): RJ[x['id']] = float(np.mean(x['J']))
        F = _hel(D, int(AA[0]['idx'])); g0 = gib(json.loads(AA[0]['arch_json'])); cells = []
        for r in AA[1:]:
            h = _hel(D, int(r['idx']))
            if h is None or r['who'] not in RJ: continue
            g = g0 - gib(json.loads(r['arch_json'])); a, t = r['who'].rsplit('_', 1)
            cells.append((f"{dict(AXR)[a]} {TH[t]}", max(F - h, 0) / g, max(RJ[r['who']] - RJ['FP16'], 0) / g))
        hb = sum(c[1] for c in cells); jb = sum(c[2] for c in cells)
        PR.append((mn, [(n, 100 * h / hb, 100 * j / jb) for n, h, j in cells]))
        print('d1122 prices', mn, len(cells), [(n, round(100 * h / hb, 1), round(100 * j / jb, 1)) for n, h, j in cells])
    fig, axs = plt.subplots(1, 2, figsize=(14.5, 6.4))
    for ax, (mn, cells) in zip(axs, PR):
        mx = max(max(c[1], c[2]) for c in cells) * 1.12
        ax.plot([0, mx], [0, mx], color='#999999', ls='--', lw=1)
        ax.fill_between([0, mx], [0, mx], [mx, mx], color='#d1495b', alpha=0.05)
        ax.text(mx * 0.03, mx * 0.93, 'benchmark pays MORE than J thinks', color='#b03040', fontsize=9.5)
        ax.text(mx * 0.55, mx * 0.04, 'J over-prices', color='#555555', fontsize=9.5)
        for n, h, j in cells:
            col = '#d1495b' if h > 1.6 * j and h > 4 else (C_O if j > 1.6 * h and j > 4 else C_G)
            ax.scatter(j, h, s=55, color=col, zorder=3)
            if h > 4 or j > 5: ax.annotate(n, (j, h), xytext=(5, 3 if col != C_O else -11), textcoords='offset points', fontsize=9, color=col)
        ax.set_xlim(0, mx); ax.set_ylim(0, mx)
        ax.set_xlabel("J's price: share of J's increase per GiB saved (%)"); ax.set_ylabel('HELMET 32K price: share of points lost per GiB saved (%)')
        rho = spearmanr([c[1] for c in cells], [c[2] for c in cells])[0]
        ax.set_title(f'{mn}: 21 single-part configs (Spearman {rho:+.2f})', loc='left', fontsize=11.5, weight='bold'); ax.grid(alpha=0.2)
    fig.suptitle("P1. Each dot is one part in one depth third, degraded alone. On Qwen3 the benchmark pays most for MIDDLE-layer attention (red, above the line),\n"
                 "which J barely prices, while J's largest prices go to early layers the benchmark hardly charges (blue). On Llama the two agree far better.",
                 fontsize=12, x=0.01, ha='left')
    fig.subplots_adjust(left=0.06, right=0.99, top=0.86, bottom=0.1, wspace=0.18)
    fig.savefig(f'{OUT_}/d1122_2_prices.png', dpi=150); plt.close(fig)

    # ---- 3. J per arm per budget on held-out documents (tests/analysis/jcurse_an.py data), absolute, log scale; verdict shaded
    def _rd(p):
        o = {}
        for f in glob.glob(p):
            for x in map(json.loads, open(f)): o[x['id']] = np.array(x['J'])
        return o
    fig, axs = plt.subplots(1, 2, figsize=(14.5, 5.2))
    rgJ = np.random.default_rng(0)
    for ax, (mn, md, *_r) in zip(axs, MODS):
        Hd = _rd(f'{A_}2611220450_jcurse/{md}/held/shard*.jsonl')
        B = sorted({k.split(':')[1] for k in Hd}, key=float); xs = np.arange(len(B))
        for who, col, mk, lab in (('S0', C_O, 'o', 'ours (J pick)'), ('knap', C_K, 's', 'knapsack')):
            mu, lo, hi = [], [], []
            for b in B:
                a = Hd[f'{who}:{b}']; bs = [a[rgJ.integers(len(a), size=len(a))].mean() for _ in range(1000)]
                mu.append(a.mean()); lo.append(np.percentile(bs, 2.5)); hi.append(np.percentile(bs, 97.5))
            ax.errorbar(xs + (-0.08 if who == 'S0' else 0.08), mu, yerr=[np.array(mu) - lo, np.array(hi) - mu], fmt=mk + '-', color=col, lw=2, ms=6, capsize=3, label=lab)
        for j, b in enumerate(B):
            v = VERD[mn].get(b)
            if v: ax.axvspan(j - 0.4, j + 0.4, color='#d1495b' if v == 'LOSS' else '#1b8a5a', alpha=0.13, lw=0)
            if v == 'LOSS': ax.text(j, 1.01, 'we LOSE', transform=ax.get_xaxis_transform(), ha='center', color='#b03040', fontsize=9, weight='bold')
        ax.set_yscale('log'); ax.set_xticks(xs); ax.set_xticklabels(B, fontsize=8.5, rotation=30)
        ax.set_title(f'{mn}: J on 32 held-out documents (lower = J prefers it)', loc='left', fontsize=11.5, weight='bold', pad=16)
        ax.set_xlabel('memory budget (GiB)'); ax.grid(alpha=0.2, which='both'); ax.legend(frameon=False, fontsize=9.5)
    axs[0].set_ylabel('J (JSD to FP16), log scale; bars = 95% CI over documents')
    fig.suptitle("P1/P2. J prefers our pick at EVERY budget, including the two where the benchmarks say we lose (red). From ~5.4 GiB up the two curves\n"
                 "merge inside J's own noise (the 'silent zone'): there no change of prices can rank the two configs.", fontsize=12, x=0.01, ha='left')
    fig.subplots_adjust(left=0.07, right=0.99, top=0.82, bottom=0.14, wspace=0.15)
    fig.savefig(f'{OUT_}/d1122_3_silent.png', dpi=150); plt.close(fig)

    # ---- 4. resolution of the verdict: 8-family macro per arm, per-arm item-bootstrap 95% CI
    sys.path.insert(0, '/home1/leesangjun/SJ/actquant/twin')
    with _cl.redirect_stdout(_io.StringIO()): from keepfix import FAM as FAM8, load as load8
    def _macro(X): return np.mean([np.mean([np.mean(list(X[t].values())) for t in ts]) for ts in FAM8.values()])
    def _bci(X, n=600):
        r_ = np.random.default_rng(1); out = []
        for _ in range(n):
            out.append(np.mean([np.mean([np.mean(np.array(list(X[t].values()))[r_.integers(len(X[t]), size=len(X[t]))]) for t in ts]) for ts in FAM8.values()]))
        return np.percentile(out, [2.5, 97.5])
    fig, axs = plt.subplots(1, 2, figsize=(14.5, 5.4))
    for ax, (mn, md, cf, KN, kf) in zip(axs, MODS):
        OD = f'{A_}2611030000_{md}_{T_}_p2sel_moo4_keep'; KD = f'{A_}{KN}'; S0 = list(csv.DictReader(open(OD + '/archs.csv')))
        B = [S0[i]['budget'] for i in range(10)]; xs = np.arange(10); res = []
        for i in range(10):
            with _cl.redirect_stdout(_io.StringIO()):
                o, k = load8(OD, 'm_helmet50_a100', 'm_lb16k_a100', i), load8(KD, 'm_helmet50_a100', 'm_lb16k_a100', kf(i))
            if not all(t in o and t in k for ts in FAM8.values() for t in ts): res.append(None); continue
            res.append((_macro(o), *_bci(o), _macro(k), *_bci(k)))
        for j, r in enumerate(res):
            if r is None: continue
            ax.errorbar(j - 0.1, r[0], yerr=[[r[0] - r[1]], [r[2] - r[0]]], fmt='o', color=C_O, ms=6, capsize=3, label='ours' if j == 0 else None)
            ax.errorbar(j + 0.1, r[3], yerr=[[r[3] - r[4]], [r[5] - r[3]]], fmt='s', color=C_K, ms=6, capsize=3, label='knapsack' if j == 0 else None)
            v = VERD[mn].get(B[j])
            if v: ax.axvspan(j - 0.4, j + 0.4, color='#d1495b' if v == 'LOSS' else '#1b8a5a', alpha=0.13, lw=0)
        print('d1122 resolution', mn, [None if r is None else tuple(round(x, 1) for x in r) for r in res])
        ax.set_xticks(xs); ax.set_xticklabels(B, fontsize=8.5, rotation=30); ax.grid(axis='y', alpha=0.25)
        ax.set_title(f'{mn}: 8-family macro at 16K, per-arm 95% CI', loc='left', fontsize=11.5, weight='bold')
        ax.set_xlabel('memory budget (GiB); shaded = registered verdict (red LOSS, green WIN, unshaded = tie)'); ax.legend(frameon=False, fontsize=9.5)
    axs[0].set_ylabel('8-family macro score')
    fig.suptitle("P3. The verdict's resolution: at 16 of 20 budgets the two methods are within each other's item noise (ties). Every decision since 11-21 that was\n"
                 "scored by 'sign agreement on all 20 budgets' was mostly counting these ties; only the 4 shaded budgets carry information.", fontsize=12, x=0.01, ha='left')
    fig.subplots_adjust(left=0.06, right=0.99, top=0.84, bottom=0.16, wspace=0.15)
    fig.savefig(f'{OUT_}/d1122_4_resolution.png', dpi=150); plt.close(fig)

    # ---- 5. timeline of what was tried (dates from the PROJECT.md log; outcome as registered there)
    EV = [('fidelity readings H12-H21', 14.0, 16.5, 'fail'), ('JC+ selection rule', 15.0, 15.4, 'fail'), ('JPRE score / selector H22-H24', 17.0, 18.6, 'fail'),
          ('first-token prices, flip model', 19.0, 19.5, 'fail'), ('self-written states SQ / A', 19.4, 20.6, 'fail'), ('decisive-row erosion E', 20.7, 21.2, 'fail'),
          ('single-part maps (causal)', 21.0, 21.5, 'causal'), ('price map as selector', 21.5, 21.9, 'fail'), ('long-generation loops / existence test', 21.3, 22.57, 'causal'),
          ('R, C, dCE scores', 22.0, 22.3, 'fail'), ('ceiling analysis (causal)', 22.3, 22.35, 'causal'), ('J_r offline gates G1 / G1\'', 22.25, 22.3, 'partial'),
          ('idle (no work running)', 22.3, 22.57, 'idle'), ('SEARCH under J_r (first search)', 22.57, 22.66, 'search')]
    COL = {'fail': '#d1495b', 'causal': '#1b8a5a', 'partial': '#f2b134', 'idle': '#bbbbbb', 'search': C_O}
    fig, ax = plt.subplots(figsize=(14.5, 6.2))
    for j, (n, s0, s1, kd) in enumerate(EV[::-1]):
        ax.barh(j, max(s1 - s0, 0.06), left=s0, color=COL[kd], height=0.6)
        ax.text(min(s1, 22.66) + 0.05 if s1 < 22.2 else s0 - 0.05, j, n, va='center', ha='left' if s1 < 22.2 else 'right', fontsize=9.5)
    ax.set_yticks([]); ax.set_xlim(13.8, 22.9); ax.set_ylim(-0.7, len(EV) + 0.6)
    ax.set_xticks(range(14, 23)); ax.set_xticklabels([f'11-{d}' for d in range(14, 23)])
    ax.axhline(len(EV) - 0.4, color='#333333', lw=0.6)
    ax.text(13.85, len(EV) + 0.05, 'Qwen3 verdict all week: 2 LOSS (5.155, 5.762) - unchanged', fontsize=10, weight='bold', color='#b03040')
    from matplotlib.patches import Patch as _Pt
    ax.legend(handles=[_Pt(color=COL[k], label=l) for k, l in (('fail', 'score / selection rule tried, failed'), ('partial', 'partial (offline)'),
              ('causal', 'causal / decisive analysis'), ('idle', 'idle, waiting'), ('search', 'search actually run'))], frameon=False, fontsize=9.5, loc='lower left', ncol=2)
    ax.set_title('P4. Nine days on the Qwen3 gap (approximate dates from the PROJECT.md log): most of the time went into scores and selection rules;\nthe causal analyses that explained the gap came late, and the first search under a new objective started on 11-22 13:44', loc='left', fontsize=12, weight='bold')
    fig.subplots_adjust(left=0.02, right=0.99, top=0.86, bottom=0.08)
    fig.savefig(f'{OUT_}/d1122_5_timeline.png', dpi=150); plt.close(fig)
    print('wrote', sorted(x for x in os.listdir(OUT_) if x.startswith('d1122')))


def _figs_1122_overall():
    """Overall results over every memory budget and sequence length (user 11-22: not regret alone).
    d1122_6_overall.png: rows = models; columns = HELMET 16K / 32K / 64K and LongBench 16K; absolute macro per arm per budget
    (ours = current J pick, knapsack, J_r pick where benchmarked, FP16 where measured); marker on ours = paired 95% CI vs knapsack.
    Also writes visualize/fig/261110/d1122_overall.json (the numbers the md table is generated from)."""
    import io as _io, contextlib as _cl
    OUT_ = os.path.join(FIG, '261110'); os.makedirs(OUT_, exist_ok=True); os.chdir(REPO)
    A_ = 'save/awq_table/'; T_ = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'
    C_O, C_K, C_J = '#2f6db3', '#e8692e', '#2ca25f'
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    sys.path.insert(0, '/home1/leesangjun/SJ/actquant/twin')
    with _cl.redirect_stdout(_io.StringIO()): from keepfix import FAM as FAM8
    HFAM = {f: ts for f, ts in FAM8.items() if ts[0].startswith('H:')}; LFAM = {f: ts for f, ts in FAM8.items() if ts[0].startswith('L:')}
    def _load(D, idx, kind, L=16384, hs=None):
        o = {}
        fams = HFAM if kind == 'H' else LFAM
        for ts in fams.values():
            for t in ts:
                if kind == 'H':
                    sub = hs or {16384: 'm_helmet50_a100', 32768: 'm_helmet50_32768_a100', 65536: 'm_helmet50_65536_a100'}[L]
                    f = f'{D}/{sub}/helmet_{idx}_len{L}/{t[2:]}.jsonl'
                else:
                    f = f'{D}/m_lb16k_a100/longbench_{idx}/pred/{t[2:]}.jsonl'
                if not os.path.exists(f): return None
                R = [json.loads(l) for l in open(f)]
                if not (R and all('score' in x for x in R)): return None
                o[t] = {x['input_sha256']: 100 * float(x['score']) / (100 if t == 'H:msmarco_rerank_psg' and float(x['score']) > 1 else 1) for x in R}
        return o
    def _mac(X, fams): return float(np.mean([np.mean([np.mean(list(X[t].values())) for t in ts]) for ts in fams.values()]))
    def _pci(a, b, fams, n=1500):
        r_ = np.random.default_rng(0)
        P = [[np.array([a[t][i] - b[t][i] for i in sorted(set(a[t]) & set(b[t]))]) for t in ts] for ts in fams.values()]
        bs = [np.mean([np.mean([p[r_.integers(len(p), size=len(p))].mean() for p in Q]) for Q in P]) for _ in range(n)]
        return np.percentile(bs, [2.5, 97.5])
    MODS = [('Qwen3-8B', 'Qwen3-8B', f'2611101700_Qwen3-8B_{T_}_finals', lambda i: 2 * i + 1, f'2611221500_Qwen3-8B_{T_}_jrfinals'),
            ('Llama-3.1-8B', 'Llama-3.1-8B-Instruct', f'2610150100_Llama-3.1-8B-Instruct_{T_}_mckpfp16keep', lambda i: i, f'2611221500_Llama-3.1-8B-Instruct_{T_}_jrfinals')]
    COLS = [('HELMET 16K', 'H', 16384), ('HELMET 32K', 'H', 32768), ('HELMET 64K', 'H', 65536), ('LongBench 16K', 'L', 16384)]
    RES = {}
    for mn, md, KN, kf, JRD in MODS:
        OD = f'{A_}2611030000_{md}_{T_}_p2sel_moo4_keep'; KD = f'{A_}{KN}'; JD = f'{A_}{JRD}'
        S0 = list(csv.DictReader(open(OD + '/archs.csv'))); B = [S0[i]['budget'] for i in range(10)]
        JR = list(csv.DictReader(open(JD + '/archs.csv'))) if os.path.exists(JD + '/archs.csv') else []
        fp16 = {16384: f'{A_}2611050500_{md}_axis_impact'}
        AX = f'{A_}2611210130_{md}_{T_}_axisalone'
        for cn, kind, L in COLS:
            fams = HFAM if kind == 'H' else LFAM; rows = []
            fp = None
            if L == 16384: fp = _load(fp16[16384], 0, kind, L)
            elif L == 32768 and kind == 'H' and os.path.exists(AX + '/archs.csv'):
                fp = _load(AX, int(list(csv.DictReader(open(AX + '/archs.csv')))[0]['idx']), 'H', L, hs='m_helmet50_32768_h200')
            for i, b in enumerate(B):
                o, k = _load(OD, i, kind, L), _load(KD, kf(i), kind, L)
                if o is None or k is None: continue
                lo, hi = _pci(o, k, fams)
                j = None
                if JR and L == 16384:
                    jj = o if JR[i].get('same_as_s0') == 'True' else _load(JD, i, kind, L)
                    if jj is not None: jl, jh = _pci(jj, k, fams); j = (_mac(jj, fams), float(jl), float(jh))
                rows.append(dict(b=b, ours=_mac(o, fams), knap=_mac(k, fams), lo=float(lo), hi=float(hi), jr=j))
            RES[(mn, cn)] = dict(rows=rows, fp=_mac(fp, fams) if fp else None)
            print('overall', mn, cn, len(rows), 'fp', None if not fp else round(_mac(fp, fams), 1))
    json.dump({f'{k[0]}|{k[1]}': v for k, v in RES.items()}, open(f'{OUT_}/d1122_overall.json', 'w'), indent=0)
    fig, axs = plt.subplots(2, 4, figsize=(19, 8.6))
    for r, (mn, *_r) in enumerate(MODS):
        for c, (cn, kind, L) in enumerate(COLS):
            ax = axs[r, c]; R = RES.get((mn, cn), {}).get('rows', [])
            if not R:
                ax.text(0.5, 0.5, 'not measured' + ('\n(Qwen3 native context ~40K)' if L == 65536 and mn.startswith('Qwen') else ''), ha='center', va='center', transform=ax.transAxes, color='#888888', fontsize=11)
                ax.set_title(f'{mn} - {cn}', loc='left', fontsize=11, weight='bold'); ax.set_xticks([]); ax.set_yticks([]); continue
            x = [float(q['b']) for q in R]
            ax.plot(x, [q['knap'] for q in R], '-s', color=C_K, lw=1.8, ms=5, label='knapsack')
            ax.plot(x, [q['ours'] for q in R], '-', color=C_O, lw=2.2, label='ours (J pick)')
            for xx, q in zip(x, R):
                sg = 1 if q['lo'] > 0 else (-1 if q['hi'] < 0 else 0)
                ax.plot(xx, q['ours'], 'o', ms=8, color=C_O if sg >= 0 else '#d1495b', mfc='#1b8a5a' if sg > 0 else ('#d1495b' if sg < 0 else 'w'), mew=1.6)
            jx = [(xx, q['jr']) for xx, q in zip(x, R) if q['jr']]
            if jx:
                ax.plot([a for a, _ in jx], [j[0] for _, j in jx], '^:', color=C_J, ms=7, lw=1.4, label='J_r pick (new, interim)')
            fp = RES[(mn, cn)]['fp']
            if fp: ax.axhline(fp, color='k', ls='--', lw=1, label=f'FP16 {fp:.1f}')
            nw = sum(q['lo'] > 0 for q in R); nl = sum(q['hi'] < 0 for q in R)
            ax.set_title(f'{mn} - {cn}\nours: {nw} better, {nl} worse, {len(R) - nw - nl} tied (of {len(R)})', loc='left', fontsize=10.5, weight='bold'); ax.grid(alpha=0.25)
            ax.tick_params(axis='x', labelsize=8.5)
            if c == 0: ax.set_ylabel('macro score (absolute)')
            if r == 1: ax.set_xlabel('memory budget (GiB)')
            ax.legend(frameon=False, fontsize=8.5, loc='lower right')
    fig.suptitle("Overall results at every memory budget and length (absolute 4-family macro per benchmark). Marker on ours: green = significantly better\n"
                 "than the knapsack, red = significantly worse, hollow = tie (paired 95% CI over items, per benchmark). Llama gains on HELMET grow with length;\n"
                 "Qwen3 loses HELMET at 32K at the low budgets and LongBench at 5.155 / 5.762. Green triangles = the new J_r picks (16K only).",
                 fontsize=12, x=0.01, ha='left')
    fig.subplots_adjust(left=0.05, right=0.99, top=0.82, bottom=0.07, hspace=0.42, wspace=0.18)
    fig.savefig(f'{OUT_}/d1122_6_overall.png', dpi=150); plt.close(fig)


def _figs_1123_pertask():
    """11-23: where the knapsack beats our picks on Qwen3 (5.155, 5.762): absolute per-task scores of the knapsack and our pick,
    plus attention-W / MLP-W bits per depth third for the knapsack, our pick and the knapsack run on our J table (12:3x correction:
    aggregate K bits do not explain it). Parsed from tests/analysis/rash_pertask.py and rash_layers.py (other session, read-only)."""
    import subprocess, re
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    OUT_ = 'visualize/fig/261110'; env = {**os.environ, 'M': 'Qwen3-8B'}
    txt = subprocess.run(['python3', 'tests/analysis/rash_pertask.py'], env=env, capture_output=True, text=True).stdout
    lay = subprocess.run(['python3', 'tests/analysis/rash_layers.py'], env=env, capture_output=True, text=True).stdout
    B = {}; cur = None
    for ln in txt.splitlines():
        m_ = re.match(r'== budget (\S+)', ln)
        if m_: cur = m_.group(1); B[cur] = {'rows': []}; continue
        m_ = re.match(r'\s+(.+?)\s+([HL]):(\S+)\s+knap\s+([\d.]+)\s+S0\s+([\d.]+)', ln)
        if m_ and cur: B[cur]['rows'].append((m_.group(1).strip(), m_.group(3), float(m_.group(4)), float(m_.group(5))))
    LY = {}; cur = None
    for ln in lay.splitlines():
        m_ = re.match(r'== (\S+)', ln)
        if m_: cur = m_.group(1); LY[cur] = {}; continue
        m_ = re.match(r'\s+(knapsack|S0|knapJ)\s+(.*)', ln)
        if m_ and cur:
            LY[cur][m_.group(1)] = [(float(a), float(b)) for a, b in re.findall(r'attW ([\d.]+) mlpW ([\d.]+)', m_.group(2))]
    C_K, C_O, C_J = '#e8702a', '#2b6cb0', '#8a8a8a'
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.4), gridspec_kw={'width_ratios': [3, 3, 2.2]})
    for ax, b in zip(axes[:2], ['5.155', '5.762']):
        R = B[b]['rows']; y = np.arange(len(R))[::-1]
        ax.barh(y + 0.2, [r[2] for r in R], 0.4, color=C_K, label='knapsack-FP16')
        ax.barh(y - 0.2, [r[3] for r in R], 0.4, color=C_O, label='our pick (S0)')
        ax.set_yticks(y); ax.set_yticklabels([f'{r[0]}: {r[1]}' for r in R], fontsize=8.5)
        for yy, r in zip(y, R):
            if r[2] - r[3] >= 3: ax.text(max(r[2], r[3]) + 1, yy, f'knapsack +{r[2] - r[3]:.0f}', va='center', fontsize=8, color=C_K, weight='bold')
        ax.set_xlim(0, 112); ax.set_xlabel('score (absolute; HELMET tasks have 50 items, so 10 points is about 1.5 SE)'); ax.grid(axis='x', alpha=0.25)
        ax.set_title(f'Qwen3, {b} GiB, 16K: per-task scores', loc='left', fontsize=11, weight='bold')
        ax.legend(frameon=False, fontsize=9, loc='lower right')
    ax = axes[2]; b = '5.155'; xs = np.arange(6); w = 0.27
    lab = ['attn W\nearly', 'attn W\nmiddle', 'attn W\nlate', 'MLP W\nearly', 'MLP W\nmiddle', 'MLP W\nlate']
    for k, (who, col, nm) in enumerate([('knapsack', C_K, 'knapsack-FP16 (58.6... ties? no: 59.1)'), ('S0', C_O, 'our pick (57.4, LOSS)'), ('knapJ', C_J, 'knapsack on our J table (58.6, tie)')]):
        v = LY[b][who]; vals = [a for a, _ in v] + [m for _, m in v]
        ax.bar(xs + (k - 1) * w, vals, w, color=col, label={'knapsack': 'knapsack-FP16 (59.1)', 'S0': 'our pick (57.4, LOSS)', 'knapJ': 'knapsack on our J table (58.6, tie)'}[who])
    ax.set_xticks(xs); ax.set_xticklabels(lab, fontsize=8.5); ax.set_ylim(2, 4.2); ax.set_ylabel('mean weight bits')
    ax.set_title('Qwen3 5.155: W bits per third', loc='left', fontsize=11, weight='bold'); ax.legend(frameon=False, fontsize=8, loc='upper right'); ax.grid(axis='y', alpha=0.25)
    fig.suptitle('Where the knapsack beats us on Qwen3: many-shot ICL (trec / banking77) plus qasper and kilt_nq. The 10:4x "more K-cache bits" reading was withdrawn at 12:3x.\n'
                 'The knapsack-FP16 holds ~0.3-0.4 more attention-W bits in every third and fewer MLP-W bits; but the knapsack on OUR J table also ties (58.6) with LESS attention W than ours.',
                 fontsize=11.5, x=0.01, ha='left')
    fig.subplots_adjust(left=0.13, right=0.99, top=0.84, bottom=0.12, wspace=0.5)
    fig.savefig(f'{OUT_}/d1123_1_pertask.png', dpi=150); plt.close(fig)


def _figs_1123_longJ():
    """11-23 additivity-at-length step 1: absolute J (16 documents, log scale) of our search's pick and of the knapsack run on our
    own J table, per budget, at 16K / 64K / 128K, both models. Parsed from tests/analysis/long_J_read.py (other session, read-only)."""
    import subprocess, re
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    OUT_ = 'visualize/fig/261110'; Ls = [('16384', '16K'), ('65536', '64K'), ('131072', '128K')]
    fig, axes = plt.subplots(2, 3, figsize=(17, 8.6))
    for r, mn in enumerate(['Qwen3-8B', 'Llama-3.1-8B-Instruct']):
        txt = subprocess.run(['python3', 'tests/analysis/long_J_read.py'], env={**os.environ, 'M': mn}, capture_output=True, text=True).stdout
        D = {}; cur = None
        for ln in txt.splitlines():
            m_ = re.match(r'== \S+ L (\d+)', ln)
            if m_: cur = m_.group(1); D[cur] = []; continue
            m_ = re.match(r'\s+([\d.]+): J searchJ ([\d.]+) knapJ ([\d.]+)\s+ln\(knapJ/searchJ\) ([+-][\d.]+) \[([+-][\d.]+), ([+-][\d.]+)\]', ln)
            if m_ and cur: D[cur].append(tuple(float(g) for g in m_.groups()))
        cov = subprocess.run(['python3', 'tests/analysis/long_cover.py'], env={**os.environ, 'M': mn}, capture_output=True, text=True).stdout
        LE = [(float(a_), float(b_)) for a_, b_ in re.findall(r'\n\s+([\d.]+): lowest stored J with memory <= b ([\d.]+)', cov)]
        for c, (L, lab) in enumerate(Ls):
            ax = axes[r, c]; R = D.get(L, [])
            if not R: ax.axis('off'); continue
            x = [q[0] for q in R]
            ax.plot(x, [q[1] for q in R], 'o-', color='#2b6cb0', lw=2, ms=6, label='our search (measured J)')
            ax.plot(x, [q[2] for q in R], 's--', color='#8a8a8a', lw=1.6, ms=5, label='knapsack on our J table')
            if L == '131072' and LE:
                ax.plot([p[0] for p in LE], [p[1] for p in LE], 'v:', color='#1b8a5a', ms=7, lw=1.3, label='ours, memory <= budget (stored J)')
            for q in R:
                if q[5] < 0: ax.plot(q[0], q[1], 'o', ms=13, mfc='none', mec='#d1495b', mew=2)
            nb = sum(q[4] > 0 for q in R); nw = sum(q[5] < 0 for q in R)
            ax.set_yscale('log'); ax.grid(alpha=0.25, which='both')
            ax.set_title(f'{mn.split("-Instruct")[0]} - {lab}: ours lower J at {nb}, higher at {nw} (of {len(R)})', loc='left', fontsize=10.5, weight='bold')
            if c == 0: ax.set_ylabel('J (lower is better, log)')
            if r == 1: ax.set_xlabel('memory budget (GiB)')
            ax.legend(frameon=False, fontsize=8.5, loc='upper right')
    fig.suptitle('Our search vs the knapsack on the SAME J table, by length (absolute J on 16 documents). The J advantage sits at the lowest budgets of every length\n'
                 'and does not grow with length (registered rule: falsified). Red rings: the knapsack has significantly LOWER J (top 64K / 128K budgets). Correction 15:0x:\n'
                 'mostly a picker artifact - our pick had to spend >= the budget, the knapsack <= it; picking with memory <= budget (green, 128K; stored J) ties or beats the knapsack.', fontsize=11.5, x=0.01, ha='left')
    fig.subplots_adjust(left=0.06, right=0.99, top=0.85, bottom=0.07, hspace=0.35, wspace=0.18)
    fig.savefig(f'{OUT_}/d1123_2_longJ.png', dpi=150); plt.close(fig)


def _figs_1124_jrsel():
    """11-24: absolute 8-family macro at 16K per budget for knapsack-FP16, our fair picks (memory <= budget) and prior-priced
    selection, both models; markers = verdict vs the knapsack. Data: SJ/ppt/261110/tools/vd_jrsel.json (h12_judge.verdict)."""
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    OUT_ = 'visualize/fig/261110'; D = json.load(open('/home1/leesangjun/SJ/ppt/261110/tools/vd_jrsel.json'))
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.6))
    for ax, mn in zip(axes, ['Llama-3.1-8B-Instruct', 'Qwen3-8B']):
        R = sorted([r for r in D[mn] if 'kn' in r], key=lambda r: r['budget']); x = [r['budget'] for r in R]
        ax.plot(x, [r['kn'] for r in R], 's-', color='#dd8452', lw=2, ms=6, label='knapsack-FP16 (baseline)')
        ax.plot(x, [r['le'] for r in R], 'o-', color='#2b6cb0', lw=2, ms=6, label='our search, fair picks (standing)')
        ax.plot(x, [r['js'] for r in R], 'D--', color='#6b4fa0', lw=1.6, ms=5, label='prior-priced selection')
        for key, val, dy in [('v_le', 'le', 0), ('v_js', 'js', 0)]:
            for r in R:
                if r[key] == 'WIN': ax.plot(r['budget'], r[val], 'o', ms=14, mfc='none', mec='#1b8a5a', mew=2.2)
                if r[key] == 'LOSS': ax.plot(r['budget'], r[val], 'o', ms=14, mfc='none', mec='#d1495b', mew=2.2)
        cnt = lambda k, v: sum(r[k] == v for r in R)
        ax.set_title(f'{mn.split("-Instruct")[0]}: fair picks {cnt("v_le","WIN")} W / {cnt("v_le","LOSS")} L; '
                     f'prior-priced {cnt("v_js","WIN")} W / {cnt("v_js","LOSS")} L  ({len(R)} budgets)', loc='left', fontsize=11, weight='bold')
        ax.set_xlabel('memory budget (GiB)'); ax.grid(alpha=0.25)
        if ax is axes[0]: ax.set_ylabel('8-family macro at 16K (points, higher is better)')
        ax.legend(frameon=False, fontsize=9, loc='lower right')
    fig.suptitle('Selecting by prior prices (from 8 non-verdict tasks) does not help: null on Qwen3, worse on Llama (3 losses where the fair picks had none).\n'
                 'Absolute scores per arm; rings = verdict vs the knapsack at that budget (green WIN, red LOSS; item bootstrap, any harmed family = not a win).',
                 fontsize=11.5, x=0.01, ha='left')
    fig.subplots_adjust(left=0.05, right=0.99, top=0.83, bottom=0.1, wspace=0.12)
    fig.savefig(f'{OUT_}/d1124_1_jrsel.png', dpi=150); plt.close(fig)


def _figs_1124_conv():
    """11-24: (left) how many of the 10 budget picks (re-priced rule) differ from the round-200 picks, per round, for the
    plain-J control and the prior-guided search, both models (tests/analysis/pick_turnover.py, turn_1570173.out);
    (right) out-of-sample fit of the depth resolution of the prior on Llama RULER 16K (tests/analysis/depth_rates.py,
    drate_1570714.out). Parsed read-only from the other session's outputs."""
    import re
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    OUT_ = 'visualize/fig/261110'; O = '/home1/leesangjun/out/actquant/awq_table'
    txt = open(f'{O}/turn_1570173.out').read()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(16, 5.4), gridspec_kw={'width_ratios': [1.35, 1]})
    sty = {('Qwen3-8B', 'jctl'): ('#2b6cb0', '-'), ('Qwen3-8B', 'nv8'): ('#2b6cb0', '--'),
           ('Llama-3.1-8B-Instruct', 'jctl'): ('#1b8a5a', '-'), ('Llama-3.1-8B-Instruct', 'nv8'): ('#1b8a5a', '--')}
    for m_ in re.finditer(r'(\S+) (jctl|nv8) \(rounds[^\n]*\n\s+([^\n]+)', txt):
        mn, arm, ln = m_.groups()
        pts = [(int(r), int(c)) for r, c, _ in re.findall(r'(\d+):(\d+)/(\d+)', ln)]
        col, ls = sty[(mn, arm)]
        lab = f'{mn.split("-Instruct")[0]} {"plain-J control" if arm == "jctl" else "prior-guided"} (to round {pts[-1][0]})'
        a1.step([200] + [p[0] for p in pts], [0] + [p[1] for p in pts], where='post', color=col, ls=ls, lw=2.2, label=lab)
    a1.set_xlim(200, 251); a1.set_ylim(-0.2, 10.2); a1.set_yticks(range(0, 11, 2)); a1.grid(alpha=0.25)
    a1.axhline(10, color='#8a8a8a', lw=0.8, ls=':'); a1.text(201, 9.6, 'all 10 budget picks', fontsize=9, color='#6a6a6a')
    a1.set_xlabel('search round (rounds 1-200 = warm start, 10,520 configs)'); a1.set_ylabel('budget picks differing from round 200')
    a1.set_title('Rounds 201-250 move at most 2 of the 10 picks, in either arm', loc='left', fontsize=11, weight='bold')
    a1.legend(frameon=False, fontsize=9, loc='center right')
    dt = open(f'{O}/drate_1570714.out').read()
    R = re.findall(r'\n\s+(\w+)\s+: log marginal likelihood\s+([-\d.]+) \| 10-fold CV log density\s+([-\d.]+) / config, RMSE ([\d.]+)', dt)
    names = {'none': 'J alone\n(no rates)', 'thirds': '3 depth thirds\n(running prior)', 'gp': 'smooth over\nlayers (GP)', 'layer': 'per layer'}
    x = range(len(R)); rm = [float(r[3]) for r in R]
    cols = ['#8a8a8a' if r[0] == 'none' else '#d1495b' if r[0] == 'thirds' else '#6b4fa0' for r in R]
    a2.bar(x, rm, color=cols, width=0.6)
    for i, r in enumerate(R):
        a2.text(i, float(r[3]) + 0.15, f'{float(r[3]):.2f}\nCV log dens. {float(r[2]):.2f}', ha='center', fontsize=9)
    a2.set_xticks(list(x)); a2.set_xticklabels([names.get(r[0], r[0]) for r in R], fontsize=9.5)
    a2.set_ylim(0, max(rm) * 1.3); a2.set_ylabel('10-fold CV RMSE, RULER 16K macro (points, lower is better)'); a2.grid(alpha=0.25, axis='y')
    a2.set_title('Llama: the depth-thirds prior predicts worst; none beats J alone', loc='left', fontsize=11, weight='bold')
    fig.suptitle('Why the prior-guided test can barely move: the extra rounds change <= 2 picks, and the prior it steers by predicts held-out configs worse than J alone.\n'
                 'Left: picks by the re-priced rule (other session, pick_turnover.py). Right: 116 Llama configs, 4 non-verdict RULER families (depth_rates.py). Absolute values, no differences plotted.',
                 fontsize=11.5, x=0.01, ha='left')
    fig.subplots_adjust(left=0.05, right=0.99, top=0.83, bottom=0.13, wspace=0.18)
    fig.savefig(f'{OUT_}/d1124_2_conv.png', dpi=150); plt.close(fig)


def _figs_1124_goal():
    """11-24 goal v2 (beat grid AND knapsack): absolute 8-family macro at 16K of our fair picks, the grid and the knapsack per
    budget (vs_grid.py -> vsg_1571015.out; knapsack and verdicts vs knapsack from SJ/ppt/261110/tools/vd_jrsel.json), and the
    search-cost curve J(pick)/J(final) vs evaluations from replaying the plain-J archive (pick_convergence.py -> pconv_1571007.out)."""
    import re
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    OUT_ = 'visualize/fig/261110'; O = '/home1/leesangjun/out/actquant/awq_table'
    vs = open(f'{O}/vsg_1571015.out').read(); D = json.load(open('/home1/leesangjun/SJ/ppt/261110/tools/vd_jrsel.json'))
    G = {}
    for mn in ['Qwen3-8B', 'Llama-3.1-8B-Instruct']:
        i = vs.index(f'{mn}: ours vs grid'); seg = vs[:i].split('ours vs grid')[-1] if 'ours vs grid' in vs[:i] else vs[:i]
        G[mn] = [(float(b), float(o), float(g), v) for b, o, g, v in re.findall(r'([\d.]+): ours ([\d.]+) grid ([\d.]+) diff \S+ (\w+)', seg)]
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.6), gridspec_kw={'width_ratios': [1, 1, 1.05]})
    for ax, mn in zip(axes[:2], ['Llama-3.1-8B-Instruct', 'Qwen3-8B']):
        R = {round(r['budget'], 3): r for r in D[mn]}; g = sorted(G[mn])
        x = [q[0] for q in g]
        ax.plot(x, [R[round(b, 3)]['kn'] for b in x], 's-', color='#dd8452', lw=2, ms=6, label='knapsack-FP16')
        ax.plot(x, [q[2] for q in g], '^-', color='#8a8a8a', lw=1.8, ms=6, label='grid (uniform bits)')
        ax.plot(x, [q[1] for q in g], 'o-', color='#2b6cb0', lw=2.2, ms=6, label='our search (fair picks)')
        for b in x:
            v = R[round(b, 3)]['v_le']; y = R[round(b, 3)]['le']
            if v in ('WIN', 'LOSS'): ax.plot(b, y, 'o', ms=14, mfc='none', mec='#1b8a5a' if v == 'WIN' else '#d1495b', mew=2.2)
        gw = sum(q[3] == 'WIN' for q in g); gl = sum(q[3] == 'LOSS' for q in g)
        kw = sum(R[round(b, 3)]['v_le'] == 'WIN' for b in x); kl = sum(R[round(b, 3)]['v_le'] == 'LOSS' for b in x)
        ax.set_title(f'{mn.split("-Instruct")[0]}: vs grid {gw} W / {gl} L; vs knapsack {kw} W / {kl} L', loc='left', fontsize=11, weight='bold')
        ax.set_xlabel('memory budget (GiB)'); ax.grid(alpha=0.25); ax.legend(frameon=False, fontsize=9, loc='lower right')
        if ax is axes[0]: ax.set_ylabel('8-family macro at 16K (points, higher is better)')
    pc = open(f'{O}/pconv_1571007.out').read(); ax = axes[2]
    for mn, col in [('Qwen3-8B', '#2b6cb0'), ('Llama-3.1-8B-Instruct', '#1b8a5a')]:
        seg = re.split(r'\n(?=\S)', pc.split(f'{mn}:')[1])[0] if f'{mn}:' in pc else ''
        P = [(int(e), float(md), float(w)) for e, md, w in re.findall(r'(\d+) evaluations \|[^|]*\| J\(pick\)/J\(final\) median ([\d.]+), worst ([\d.]+)', seg)]
        ax.plot([p[0] for p in P], [p[1] for p in P], 'o-', color=col, lw=2.2, ms=5, label=f'{mn.split("-Instruct")[0]} median of 10 budgets')
        ax.plot([p[0] for p in P], [p[2] for p in P], 'o--', color=col, lw=1.4, ms=4, alpha=0.8, label=f'{mn.split("-Instruct")[0]} worst budget')
    ax.axvline(4520, color='#6b4fa0', lw=1, ls=':'); ax.text(4600, 1.27, 'round 80\n(4,520 evals)', fontsize=9, color='#6b4fa0', va='top')
    ax.axvline(10520, color='#8a8a8a', lw=1, ls=':'); ax.text(10400, 1.27, 'what we spend\n(10,520)', fontsize=9, color='#6a6a6a', va='top', ha='right')
    ax.axhline(1.0, color='#8a8a8a', lw=0.8)
    ax.set_xlabel('stage-2 evaluations (replay of the plain-J archive)'); ax.set_ylabel('J of the pick so far / J of the final pick (1 = final)')
    ax.set_title('Search cost: within ~1% of the final J by 4,520 evaluations', loc='left', fontsize=11, weight='bold')
    ax.grid(alpha=0.25); ax.legend(frameon=True, framealpha=0.95, fontsize=8.5, loc='center right', bbox_to_anchor=(0.97, 0.55))
    fig.suptitle('Goal v2 (beat the grid AND the knapsack): the grid is beaten on both models; the knapsack is not (Llama ties with no loss, Qwen3 2 wins / 2 losses).\n'
                 'Absolute scores; rings = verdict vs the knapsack (green WIN, red LOSS). Right: how fast the search reaches its final picks - most of the 10,520 evaluations buy < 1% J.',
                 fontsize=11.5, x=0.01, ha='left')
    fig.subplots_adjust(left=0.045, right=0.99, top=0.83, bottom=0.11, wspace=0.2)
    fig.savefig(f'{OUT_}/d1124_3_goal.png', dpi=150); plt.close(fig)


def _figs_1124_prov():
    """11-24 20:4x: per budget, the verdict vs the knapsack of each arm's pick; picks identical (arch_json) to an already
    benchmarked pick inherit its verdict, new picks are marked as queued. Picks: s0le, jrsel, jctl250sel, nv8250sel archs.csv;
    verdicts: SJ/ppt/261110/tools/vd_jrsel.json (h12_judge.verdict)."""
    import csv
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    OUT_ = 'visualize/fig/261110'; T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; S = 'save/awq_table'
    D = json.load(open('/home1/leesangjun/SJ/ppt/261110/tools/vd_jrsel.json'))
    arms = [('fair picks (standing)', '2611231600_{m}_' + T + '_s0le'), ('prior-priced selection', '2611231945_{m}_' + T + '_jrsel'),
            ('plain-J control +50 rounds', '2611241010_{m}_' + T + '_jctl250sel'), ('prior-guided search', '2611241010_{m}_' + T + '_nv8250sel')]
    col = {'WIN': '#9fd3a8', 'LOSS': '#f0a1a8', 'ND': '#eeeeee', 'new': '#ffffff'}
    fig, axes = plt.subplots(2, 1, figsize=(15, 7.6))
    for ax, mn in zip(axes, ['Qwen3-8B', 'Llama-3.1-8B-Instruct']):
        rd = lambda d: {int(r['idx']): r for r in csv.DictReader(open(f'{S}/{d.format(m=mn)}/archs.csv'))}
        A = [rd(d) for _, d in arms]; V = {r['idx']: r for r in D[mn]}
        known = {}
        for i in range(10):
            known[(A[0][i]['arch_json'])] = V[i]['v_le']; known.setdefault(A[1][i]['arch_json'], V[i]['v_js'])
        nloss = []
        for r, (lab, _) in enumerate(arms):
            nl = 0
            for i in range(10):
                v = known.get(A[r][i]['arch_json'], 'new'); nl += v == 'LOSS'
                ax.add_patch(Rectangle((i, 3 - r), 0.95, 0.9, color=col[v], hatch='//' if v == 'new' else None, ec='#9a9a9a' if v == 'new' else 'none'))
                ax.text(i + 0.475, 3 - r + 0.45, {'WIN': 'WIN', 'LOSS': 'LOSS', 'ND': 'tie', 'new': 'new\n(queued)'}[v], ha='center', va='center', fontsize=9, weight='bold' if v in ('WIN', 'LOSS') else 'normal')
            nloss.append(nl)
        ax.set_xlim(0, 10); ax.set_ylim(0, 4)
        ax.set_yticks([3.45 - r for r in range(4)]); ax.set_yticklabels([f'{lab}  ({nloss[r]} certain losses)' for r, (lab, _) in enumerate(arms)], fontsize=10)
        ax.set_xticks([i + 0.475 for i in range(10)]); ax.set_xticklabels([f'{V[i]["budget"]:.3f}' for i in range(10)], fontsize=9)
        ax.tick_params(length=0); [sp.set_visible(False) for sp in ax.spines.values()]
        ax.set_title(f'{mn.split("-Instruct")[0]} - verdict vs the knapsack per budget (GiB); a pick identical to one already benchmarked inherits its verdict', loc='left', fontsize=11, weight='bold')
    fig.suptitle('No queued arm can meet the criterion on Qwen3: the prior-guided search keeps the losing 5.762 pick, the control keeps the losing 5.155 pick.\n'
                 'On Llama both new arms keep the prior-priced picks that lose at 5.603 / 5.783. Only hatched cells are still open.', fontsize=12, x=0.01, ha='left')
    fig.subplots_adjust(left=0.22, right=0.99, top=0.86, bottom=0.05, hspace=0.35)
    fig.savefig(f'{OUT_}/d1124_4_prov.png', dpi=150); plt.close(fig)


def _figs_1125_selm():
    """11-25 01:0x: selection model by evidence on the Llama rotpool (94 configs, RULER 16K macro): the two registered gate
    metrics (CV same-memory pair order, CV log density) per correction f (none / parts / depth / prbf), for two J readings.
    Parsed read-only from out/actquant/cpu/selmrbf_1575573.out (tests/analysis/sel_model.py, other session)."""
    import re
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    OUT_ = 'visualize/fig/261110'
    txt = open('/home1/leesangjun/out/actquant/cpu/selmrbf_1575573.out').read()
    blocks = [b for b in txt.split('== Llama')[1:]]
    pat = r'\n\s+(\w+)\s+: logML\s+([-\d.]+) \| CV log density\s+([-\d.]+) RMSE ([\d.]+) \| same-memory pair order ([\d.]+)'
    R = [{m[0]: (float(m[2]), float(m[4])) for m in re.findall(pat, b)} for b in blocks]
    labs = ['J reading pp128_s32', 'J reading pp512_s128 (stage-2 window)']
    models = ['none', 'parts', 'depth', 'prbf']; names = ['J alone', '+ linear\npart totals', '+ per-layer\n(GP over depth)', '+ smooth RBF\nover part totals']
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.4))
    for ax, k, ttl, ylab in [(axes[0], 1, 'Same-memory pair order (what a pick depends on): nothing beats J alone', 'CV pair order vs RULER (118 pairs, higher better)'),
                             (axes[1], 0, 'Level fit (CV log density): smooth RBF fits far better (levels follow memory)', 'CV log density per config (higher better)')]:
        w = 0.38
        for j, (Rb, lab, col) in enumerate(zip(R, labs, ['#2b6cb0', '#9ab3d6'])):
            x = [i + (j - 0.5) * w for i in range(4)]; v = [Rb[m][k] for m in models]
            if k == 1: ax.bar(x, v, width=w * 0.95, color=col, label=lab)
            else: ax.plot(x, v, 'o', ms=11, color=col, label=lab)
            for xi, vi in zip(x, v): ax.text(xi, vi + (0.01 if k == 1 else 0.07), f'{vi:.3f}' if k == 1 else f'{vi:.2f}', ha='center', fontsize=8.5)
        ax.axhline(R[0]['none'][k], color='#d1495b', lw=1.2, ls='--'); ax.text(-0.45, R[0]['none'][k] + (0.005 if k == 1 else 0.03), 'J alone, pp128_s32', color='#d1495b', fontsize=8.5, ha='left', va='bottom')
        ax.set_xticks(range(4)); ax.set_xticklabels(names, fontsize=9.5); ax.set_ylabel(ylab); ax.grid(alpha=0.25, axis='y')
        if k == 1: ax.set_ylim(0.5, 1.0)
        else: ax.set_ylim(-4.3, -2.1)
        ax.set_title(ttl, loc='left', fontsize=10.5, weight='bold'); ax.legend(frameon=True, framealpha=0.95, fontsize=9, loc='lower right' if k == 1 else 'upper left')
    fig.suptitle('Llama: a fitted correction on top of J does not pick better at equal memory (registered rule: must beat J alone on BOTH gates) -> J alone stays.\n'
                 'Against the weaker J reading every correction "passes" - the first read compared to a weak baseline. 94 configs, RULER 16K (non-verdict), 10-fold CV.', fontsize=11.5, x=0.01, ha='left')
    fig.subplots_adjust(left=0.05, right=0.99, top=0.83, bottom=0.14, wspace=0.18)
    fig.savefig(f'{OUT_}/d1125_1_selm.png', dpi=150); plt.close(fig)


def _figs_1125_selm2():
    """11-25 16:2x: correction on top of J, both models. Left: Llama CV same-memory pair order. Middle: Qwen3 without / with
    memory as a fixed effect. Right: Qwen3 MEASURED RULER 16K macro of today's pick (s0le) and of the prbf pick, with the
    model's prediction for the prbf pick (hollow). Read-only from out/actquant (selmrbf_1575573, selm/{full_knap0_memfx0/1,
    pick_prbf,ruler_read_final}.out)."""
    import re
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    OUT_ = 'visualize/fig/261110'; D_ = '/home1/leesangjun/out/actquant/'
    pat = r'\n\s+(\w+)\s+: logML\s+([-\d.]+) \| CV log density\s+([-\d.]+) RMSE ([\d.]+) \| same-memory pair order ([\d.]+) \(n (\d+)\)'
    rd = lambda f, tag: {m[0]: m for m in re.findall(pat, open(D_ + f).read().split(tag)[1])}
    RL, Q0, Q1 = rd('cpu/selmrbf_1575573.out', '== Llama'), rd('selm/full_knap0_memfx0.out', '== Qwen3'), rd('selm/full_knap0_memfx1.out', '== Qwen3')
    pred = {b: float(v) for b, v in re.findall(r'pick ([\d.]+): .*?predicted ([\d.]+) vs s0le', open(D_ + 'selm/pick_prbf.out').read())}
    M = re.findall(r'\n\s+([\d.]+): prbf ([\d.]+) s0le ([\d.]+) \| diff', open(D_ + 'selm/ruler_read_final.out').read())
    models = ['none', 'parts', 'depth', 'prbf']; names = ['J alone', '+ linear\nparts', '+ per-layer', '+ smooth\nRBF']
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.8), gridspec_kw={'width_ratios': [0.8, 1.15, 1.35]})
    ax = axes[0]; n = int(RL['none'][5]); v = [float(RL[m][4]) for m in models]
    ax.bar(range(4), v, color='#9a9a9a', width=0.6)
    for i, x in enumerate(v): ax.text(i, x + 0.01, f'{round(x * n)} / {n}', ha='center', fontsize=9.5)
    ax.set_title('Llama, 94 configs: J alone is enough', loc='left', fontsize=11, weight='bold')
    ax.set_ylabel('same-memory pairs ordered correctly (CV; 0.5 = chance)')
    ax = axes[1]; n = int(Q0['none'][5])
    for k, (R, c, lab) in enumerate([(Q0, '#c9c9c9', 'no memory control'), (Q1, '#2b6cb0', 'memory as a fixed effect')]):
        w = [float(R[m][4]) for m in models]
        ax.bar([i + (k - 0.5) * 0.39 for i in range(4)], w, width=0.37, color=c, label=lab)
        for i, x in enumerate(w): ax.text(i + (k - 0.5) * 0.39, x + 0.01, f'{round(x * n)}', ha='center', fontsize=9.5)
    ax.set_title(f'Qwen3, 74 configs, {n} pairs: lead is 3 pairs (27 vs 24)\nonce memory is controlled', loc='left', fontsize=11, weight='bold')
    ax.legend(frameon=False, fontsize=9, loc='upper left')
    for ax in axes[:2]:
        ax.set_xticks(range(4)); ax.set_xticklabels(names, fontsize=9.5); ax.set_ylim(0.5, 1.08); ax.grid(alpha=0.25, axis='y')
    ax = axes[2]; x = [float(m[0]) for m in M]
    for b in (5.155, 5.762): ax.axvspan(b - 0.04, b + 0.04, color='#f0a1a8', alpha=0.4, lw=0)
    ax.plot(x, [float(m[2]) for m in M], 'o-', color='#8a8a8a', lw=2, ms=7, label="today's pick, measured")
    ax.plot(x, [float(m[1]) for m in M], 's-', color='#2b6cb0', lw=2, ms=6, label='new pick, measured')
    ax.plot(x, [pred[m[0]] for m in M], 's', mfc='none', mec='#2b6cb0', ms=9, mew=1.4, label='new pick, predicted')
    ax.text(5.22, 73.6, 'red: verdict losses\nvs the knapsack', color='#b03040', fontsize=9.5)
    ax.set_xlabel('memory budget (GiB)'); ax.set_ylabel('RULER 16K macro (points)'); ax.grid(alpha=0.25); ax.legend(frameon=False, fontsize=9.5, loc='lower right')
    ax.set_title('Qwen3 picks on the benchmark the model was fitted to', loc='left', fontsize=11, weight='bold')
    fig.suptitle('The fitted correction predicts higher RULER for its picks, but the measured scores track today\'s picks', fontsize=14, weight='bold', x=0.01, ha='left')
    fig.subplots_adjust(left=0.045, right=0.99, top=0.82, bottom=0.12, wspace=0.17)
    fig.savefig(f'{OUT_}/d1125_3_selm3.png', dpi=150); plt.close(fig)


def _figs_1125_arms():
    """11-25 19:2x: Qwen3 16K 8-family macro of every benchmarked arm at each budget >= 5.155 GiB, read-only from
    out/actquant/cpu/rv_1702.out. Absolute scores, one dot per arm; knapsack variants and grid vs the J-search arms."""
    import re
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    T_ = open('/home1/leesangjun/out/actquant/cpu/rv_1702.out').read()
    R = {}
    for ln in T_.split('\n'):
        m = re.match(r'\s+(\d\.\d+): knapsack ([\d.]+)(.*)', ln)
        if m: R[m[1]] = {'knapsack': float(m[2]), **{a: float(v) for a, v in re.findall(r'\| (\w+) ([\d.]+) (?:WIN|LOSS|ND)', m[3])}}
    B = [b for b in R if float(b) >= 5.0]
    sty = [('knapsack', "knapsack (FP16 prices)", 's', '#e07b39', 120, None), ('knapJ', 'knapsack on our J table', 's', 'white', 110, '#e07b39'),
           ('grid', 'grid (uniform bits)', '^', '#9a9a9a', 90, None), ('S0', 'old picks', 'o', '#9ec5e8', 60, None),
           ('rashR1', 'near-tie selection', 'o', '#9ec5e8', 60, None), ('jrsel', 'J_r picks (leaked, upper bound)', 'o', '#9ec5e8', 60, None),
           ('s0le', 'our search (fair picks)', 'o', '#1f5fa8', 120, None)]
    fig, ax = plt.subplots(figsize=(13, 6.2))
    for b in ('5.155', '5.762'):
        if b in B: ax.axvspan(B.index(b) - 0.42, B.index(b) + 0.42, color='#f6d5d8', lw=0, zorder=0)
    offs = {'knapsack': 0, 'knapJ': -0.12, 'grid': 0.14, 'S0': -0.26, 'rashR1': 0.26, 'jrsel': -0.19, 's0le': 0.05}
    for k, lab, mk, c, sz, ec in sty:
        xs = [B.index(b) + offs[k] for b in B if k in R[b]]; ys = [R[b][k] for b in B if k in R[b]]
        ax.scatter(xs, ys, marker=mk, s=sz, c=c, edgecolors=ec or 'white', linewidths=1.6 if ec else 0.6, label=lab, zorder=3)
    for b in B: ax.text(B.index(b), 56.6, '', ha='center')
    ax.set_xticks(range(len(B))); ax.set_xticklabels([f'{b}' for b in B]); ax.set_ylim(56.0, 62.2)
    ax.set_xlabel('memory budget (GiB)'); ax.set_ylabel('8-family macro at 16K (points)'); ax.grid(axis='y', alpha=0.25)
    ax.legend(loc='lower right', ncol=2, fontsize=9.5, frameon=False)
    fig.suptitle('Qwen3: at 5.155 and 5.762 (red) every J-search arm stays below the knapsack, and the arms differ little from each other',
                 fontsize=12.5, weight='bold', x=0.01, ha='left')
    fig.subplots_adjust(left=0.065, right=0.99, top=0.91, bottom=0.11)
    fig.savefig('visualize/fig/261110/d1125_4_arms.png', dpi=150); plt.close(fig)


def _figs_1126_metrics():
    """11-26 08:5x: every reading of the 04:53 multi-aspect probe, absolute equal-memory agreement with RULER 16K per model,
    against J (dashed) and the split-half reliability ceiling (shaded; PROJECT.md 11-26 04:12: Qwen3 0.913 [0.50, 0.97],
    Llama 0.986 [0.96, 0.99], Qwen2.5 0.983 [0.92, 0.99]). Read-only from out/actquant/cpu/mmread_1598242.out."""
    import re
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    T_ = open('/home1/leesangjun/out/actquant/cpu/mmread_1598242.out').read()
    M = {}
    for blk in T_.split('== ')[1:]:
        nm = blk.split(':')[0].strip()
        M[nm] = {k.strip(): float(v) for k, v in re.findall(r'\n  (.+?)\s+agreement ([+-][\d.]+)', blk)}
    CEIL = {'Qwen3': (0.913, 0.50, 0.97), 'Llama': (0.986, 0.96, 0.99), 'Qwen2.5': (0.983, 0.92, 0.99)}
    order = ['J', 'root J', 'reverse KL', 'entropy gap (signed)', 'cosine distance', 'norm ratio', 'top-10 overlap loss',
             'tempered JSD T0.5', 'tempered JSD T2', 'J wikitext2', 'root J wikitext2', 'J c4', 'root J c4', 'J gov16k', 'root J gov16k',
             'worst case of 4 sources', 'mean ln J of 4 sources']
    lab = {'J': 'J (today)', 'J gov16k': 'J long gov (16K / 8K)', 'root J gov16k': 'root J long gov (16K / 8K)'}
    fig, axes = plt.subplots(1, 3, figsize=(16, 7.2), sharey=True)
    y = list(range(len(order)))[::-1]
    for ax, nm in zip(axes, ['Qwen3', 'Llama', 'Qwen2.5']):
        c, lo, hi = CEIL[nm]; ax.axvspan(lo, hi, color='#d9e7d3', lw=0); ax.axvline(c, color='#5b8c4a', lw=1.5)
        j = M[nm]['J']; ax.axvline(j, color='#444', ls='--', lw=1.2)
        xs = [M[nm][k] for k in order]
        cols = ['#1f5fa8' if k == 'J' else ('#e07b39' if x > j else '#9a9a9a') for k, x in zip(order, xs)]
        ax.scatter(xs, y, c=cols, s=[90 if k == 'J' else 50 for k in order], zorder=3)
        ax.set_xlim(-0.05, 1.02); ax.grid(axis='x', alpha=0.25)
        ax.set_title(f'{nm}: J {j:.2f}, best possible {c:.2f}', loc='left', fontsize=11.5, weight='bold')
        ax.set_xlabel('agreement with RULER at equal memory (1 = perfect)')
    axes[0].set_yticks(y); axes[0].set_yticklabels([lab.get(k, k) for k in order], fontsize=9.5)
    fig.text(0.01, 0.02, 'Green line and band = best any error-free score could reach (split-half reliability of RULER, 95% interval). Dashed = J. Orange = above J; none clears its corrected interval on Qwen2.5.\nLong-gov readings are 16K on Qwen3, 8K on Llama / Qwen2.5.', fontsize=9.5, ha='left')
    fig.suptitle("No reading tested closes Qwen3's gap: J orders equal-memory configs at 0.36 where about 0.9 is possible",
                 fontsize=13.5, weight='bold', x=0.01, ha='left')
    fig.subplots_adjust(left=0.15, right=0.99, top=0.9, bottom=0.13, wspace=0.08)
    fig.savefig('visualize/fig/261110/d1126_1_metrics.png', dpi=150); plt.close(fig)


def _figs_1126_parts():
    """11-26 09:2x: within equal-memory pairs, correlation of each part's bit difference with the RULER difference
    (what RULER rewards) and with -d ln J (what J rewards), per model, with 95% config-bootstrap intervals.
    Read-only from out/actquant/cpu/axisgap_1598377.out (other session, tests/analysis/axis_gap.py)."""
    import re
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    T_ = open('/home1/leesangjun/out/actquant/cpu/axisgap_1598377.out').read()
    num = r'([+-][\d.]+)\[([+-][\d.]+),([+-][\d.]+)\]'
    D = {}
    for blk in T_.split('== ')[1:]:
        nm = blk.split(':')[0].strip(); D[nm] = {}
        for ln in blk.split('\n')[1:]:
            m = re.match(r'\s+(\w+)\s+RULER ' + num + r'.*-dlnJ ' + num, ln)
            if m: D[nm][m[1]] = tuple(float(m[i]) for i in range(2, 8))
    parts = ['attnW', 'mlpW', 'Kbits', 'Vbits', 'Kkeep', 'Vkeep']
    names = {'attnW': 'attention weight bits', 'mlpW': 'MLP weight bits', 'Kbits': 'K-cache bits', 'Vbits': 'V-cache bits', 'Kkeep': 'K channels kept', 'Vkeep': 'V channels kept'}
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.6), sharey=True)
    y = list(range(len(parts)))[::-1]
    for ax, nm in zip(axes, ['Qwen3', 'Llama', 'Qwen2.5']):
        for k, (col, off, lab) in enumerate([('#2e7d32', 0.14, 'RULER rewards it'), ('#1f5fa8', -0.14, 'J rewards it')]):
            v = [D[nm][p][3 * k] for p in parts]; lo = [D[nm][p][3 * k + 1] for p in parts]; hi = [D[nm][p][3 * k + 2] for p in parts]
            yy = [t + off for t in y]
            ax.errorbar(v, yy, xerr=[[a - b for a, b in zip(v, lo)], [b - a for a, b in zip(v, hi)]], fmt='o', color=col, ms=7, capsize=2, lw=1.4, label=lab)
        ax.axvline(0, color='#777', lw=1); ax.set_xlim(-0.8, 0.9); ax.grid(axis='x', alpha=0.25)
        ax.set_title(nm, loc='left', fontsize=12, weight='bold')
        ax.set_xlabel('correlation with the part\'s bit difference\n(equal-memory pairs; > 0 = more of this part scores better)')
    axes[0].set_yticks(y); axes[0].set_yticklabels([names[p] for p in parts], fontsize=10.5)
    h_, l_ = axes[0].get_legend_handles_labels(); fig.legend(h_, l_, loc='lower left', ncol=2, fontsize=10.5, frameon=False, bbox_to_anchor=(0.005, 0.0))
    for t in (1,): axes[0].axhspan(y[t] - 0.45, y[t] + 0.45, color='#fde2c8', zorder=0, lw=0)
    fig.suptitle('Qwen3: J pays for MLP weight bits and against KV-cache bits; RULER barely responds to either. Llama and Qwen2.5: J and RULER agree in sign',
                 fontsize=12.5, weight='bold', x=0.01, ha='left')
    fig.subplots_adjust(left=0.13, right=0.99, top=0.88, bottom=0.2, wspace=0.08)
    fig.savefig('visualize/fig/261110/d1126_2_parts.png', dpi=150); plt.close(fig)


if os.environ.get('VIZ_ONLY') == 'd1126p':
    _figs_1126_parts(); sys.exit(0)
def _figs_1126_arms():
    """11-25 19:2x: Qwen3 16K 8-family macro of every benchmarked arm at each budget >= 5.155 GiB, read-only from
    out/actquant/cpu/rashv_1598961.out. Absolute scores, one dot per arm; knapsack variants and grid vs the J-search arms."""
    import re
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    T_ = open('/home1/leesangjun/out/actquant/cpu/gnverd_1637080.out').read()   # 11-28 03:06: superset of rashv_1598961 + S + root-JSD + genome picks
    R = {}
    for ln in T_.split('\n'):
        m = re.match(r'\s+(\d\.\d+): knapsack ([\d.]+)(.*)', ln)
        if m: R[m[1]] = {'knapsack': float(m[2]), **{a: float(v) for a, v in re.findall(r'\| (\w+) ([\d.]+) (?:WIN|LOSS|ND)', m[3])}}
    B = [b for b in R if float(b) >= 4.9]
    sty = [('knapsack', "knapsack (FP16 prices)", 's', '#e07b39', 120, None), ('knapJ', 'knapsack on our J table', 's', 'white', 110, '#e07b39'),
           ('grid', 'grid (uniform bits)', '^', '#9a9a9a', 90, None), ('S0', 'old picks', 'o', '#9ec5e8', 60, None),
           ('rashR1', 'near-tie selection', 'o', '#9ec5e8', 60, None), ('jrsel', 'J_r picks (leaked, upper bound)', 'o', '#9ec5e8', 60, None),
           ('nv8sel', 'prior-guided search', 'D', '#7b52ab', 70, None), ('selm_prbf', 'RULER-model picks', 'P', '#2e7d32', 110, None),
           ('sgap', 'S picks (surprisal gap)', 'X', '#c2185b', 110, None), ('rjsd', 'root-JSD search', 'v', '#00897b', 100, None), ('genome', 'genome search (outside our space)', '*', '#8d6e63', 160, None), ('s0le', 'our search (fair picks)', 'o', '#1f5fa8', 120, None)]
    fig, ax = plt.subplots(figsize=(13, 6.2))
    for b in ('5.155', '5.762'):
        if b in B: ax.axvspan(B.index(b) - 0.42, B.index(b) + 0.42, color='#f6d5d8', lw=0, zorder=0)
    offs = {'knapsack': 0, 'knapJ': -0.12, 'grid': 0.14, 'S0': -0.30, 'rashR1': 0.30, 'jrsel': -0.22, 'nv8sel': 0.22, 'selm_prbf': -0.06, 's0le': 0.06, 'sgap': 0.36, 'rjsd': -0.36, 'genome': 0.42}
    for k, lab, mk, c, sz, ec in sty:
        xs = [B.index(b) + offs[k] for b in B if k in R[b]]; ys = [R[b][k] for b in B if k in R[b]]
        ax.scatter(xs, ys, marker=mk, s=sz, c=c, edgecolors=ec or 'white', linewidths=1.6 if ec else 0.6, label=lab, zorder=3)
    for b in B: ax.text(B.index(b), 56.6, '', ha='center')
    ax.set_xticks(range(len(B))); ax.set_xticklabels([f'{b}' for b in B]); ax.set_ylim(54.5, 62.2)
    ax.set_xlabel('memory budget (GiB)'); ax.set_ylabel('8-family macro at 16K (points)'); ax.grid(axis='y', alpha=0.25)
    ax.legend(loc='lower right', ncol=3, fontsize=9, frameon=False)
    fig.suptitle('Qwen3: every arm of ours stays below the knapsack at 5.762 -- including the S picks, root-JSD search and genome search (11-27)',
                 fontsize=12.5, weight='bold', x=0.01, ha='left')
    fig.subplots_adjust(left=0.065, right=0.99, top=0.91, bottom=0.11)
    fig.savefig('visualize/fig/261110/d1126_3_arms.png', dpi=150); plt.close(fig)


def _figs_1126_metrics():
    """11-26 08:5x: every reading of the 04:53 multi-aspect probe, absolute equal-memory agreement with RULER 16K per model,
    against J (dashed) and the split-half reliability ceiling (shaded; PROJECT.md 11-26 04:12: Qwen3 0.913 [0.50, 0.97],
    Llama 0.986 [0.96, 0.99], Qwen2.5 0.983 [0.92, 0.99]). Read-only from out/actquant/cpu/mmread_1598242.out."""
    import re
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    T_ = open('/home1/leesangjun/out/actquant/cpu/mmread_1598242.out').read()
    M = {}
    for blk in T_.split('== ')[1:]:
        nm = blk.split(':')[0].strip()
        M[nm] = {k.strip(): float(v) for k, v in re.findall(r'\n  (.+?)\s+agreement ([+-][\d.]+)', blk)}
    CEIL = {'Qwen3': (0.913, 0.50, 0.97), 'Llama': (0.986, 0.96, 0.99), 'Qwen2.5': (0.983, 0.92, 0.99)}
    order = ['J', 'root J', 'reverse KL', 'entropy gap (signed)', 'cosine distance', 'norm ratio', 'top-10 overlap loss',
             'tempered JSD T0.5', 'tempered JSD T2', 'J wikitext2', 'root J wikitext2', 'J c4', 'root J c4', 'J gov16k', 'root J gov16k',
             'worst case of 4 sources', 'mean ln J of 4 sources']
    lab = {'J': 'J (today)', 'J gov16k': 'J long gov (16K / 8K)', 'root J gov16k': 'root J long gov (16K / 8K)'}
    fig, axes = plt.subplots(1, 3, figsize=(16, 7.2), sharey=True)
    y = list(range(len(order)))[::-1]
    for ax, nm in zip(axes, ['Qwen3', 'Llama', 'Qwen2.5']):
        c, lo, hi = CEIL[nm]; ax.axvspan(lo, hi, color='#d9e7d3', lw=0); ax.axvline(c, color='#5b8c4a', lw=1.5)
        j = M[nm]['J']; ax.axvline(j, color='#444', ls='--', lw=1.2)
        xs = [M[nm][k] for k in order]
        cols = ['#1f5fa8' if k == 'J' else ('#e07b39' if x > j else '#9a9a9a') for k, x in zip(order, xs)]
        ax.scatter(xs, y, c=cols, s=[90 if k == 'J' else 50 for k in order], zorder=3)
        ax.set_xlim(-0.05, 1.02); ax.grid(axis='x', alpha=0.25)
        ax.set_title(f'{nm}: J {j:.2f}, best possible {c:.2f}', loc='left', fontsize=11.5, weight='bold')
        ax.set_xlabel('agreement with RULER at equal memory (1 = perfect)')
    axes[0].set_yticks(y); axes[0].set_yticklabels([lab.get(k, k) for k in order], fontsize=9.5)
    fig.text(0.01, 0.02, 'Green line and band = best any error-free score could reach (split-half reliability of RULER, 95% interval). Dashed = J. Orange = above J; none clears its corrected interval on Qwen2.5.\nLong-gov readings are 16K on Qwen3, 8K on Llama / Qwen2.5.', fontsize=9.5, ha='left')
    fig.suptitle("No reading tested closes Qwen3's gap: J orders equal-memory configs at 0.36 where about 0.9 is possible",
                 fontsize=13.5, weight='bold', x=0.01, ha='left')
    fig.subplots_adjust(left=0.15, right=0.99, top=0.9, bottom=0.13, wspace=0.08)
    fig.savefig('visualize/fig/261110/d1126_1_metrics.png', dpi=150); plt.close(fig)


def _figs_1126_parts():
    """11-26 09:2x: within equal-memory pairs, correlation of each part's bit difference with the RULER difference
    (what RULER rewards) and with -d ln J (what J rewards), per model, with 95% config-bootstrap intervals.
    Read-only from out/actquant/cpu/axisgap_1598377.out (other session, tests/analysis/axis_gap.py)."""
    import re
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    T_ = open('/home1/leesangjun/out/actquant/cpu/axisgap_1598377.out').read()
    num = r'([+-][\d.]+)\[([+-][\d.]+),([+-][\d.]+)\]'
    D = {}
    for blk in T_.split('== ')[1:]:
        nm = blk.split(':')[0].strip(); D[nm] = {}
        for ln in blk.split('\n')[1:]:
            m = re.match(r'\s+(\w+)\s+RULER ' + num + r'.*-dlnJ ' + num, ln)
            if m: D[nm][m[1]] = tuple(float(m[i]) for i in range(2, 8))
    parts = ['attnW', 'mlpW', 'Kbits', 'Vbits', 'Kkeep', 'Vkeep']
    names = {'attnW': 'attention weight bits', 'mlpW': 'MLP weight bits', 'Kbits': 'K-cache bits', 'Vbits': 'V-cache bits', 'Kkeep': 'K channels kept', 'Vkeep': 'V channels kept'}
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.6), sharey=True)
    y = list(range(len(parts)))[::-1]
    for ax, nm in zip(axes, ['Qwen3', 'Llama', 'Qwen2.5']):
        for k, (col, off, lab) in enumerate([('#2e7d32', 0.14, 'RULER rewards it'), ('#1f5fa8', -0.14, 'J rewards it')]):
            v = [D[nm][p][3 * k] for p in parts]; lo = [D[nm][p][3 * k + 1] for p in parts]; hi = [D[nm][p][3 * k + 2] for p in parts]
            yy = [t + off for t in y]
            ax.errorbar(v, yy, xerr=[[a - b for a, b in zip(v, lo)], [b - a for a, b in zip(v, hi)]], fmt='o', color=col, ms=7, capsize=2, lw=1.4, label=lab)
        ax.axvline(0, color='#777', lw=1); ax.set_xlim(-0.8, 0.9); ax.grid(axis='x', alpha=0.25)
        ax.set_title(nm, loc='left', fontsize=12, weight='bold')
        ax.set_xlabel('correlation with the part\'s bit difference\n(equal-memory pairs; > 0 = more of this part scores better)')
    axes[0].set_yticks(y); axes[0].set_yticklabels([names[p] for p in parts], fontsize=10.5)
    h_, l_ = axes[0].get_legend_handles_labels(); fig.legend(h_, l_, loc='lower left', ncol=2, fontsize=10.5, frameon=False, bbox_to_anchor=(0.005, 0.0))
    for t in (1,): axes[0].axhspan(y[t] - 0.45, y[t] + 0.45, color='#fde2c8', zorder=0, lw=0)
    fig.suptitle('Qwen3: J pays for MLP weight bits and against KV-cache bits; RULER barely responds to either. Llama and Qwen2.5: J and RULER agree in sign',
                 fontsize=12.5, weight='bold', x=0.01, ha='left')
    fig.subplots_adjust(left=0.13, right=0.99, top=0.88, bottom=0.2, wspace=0.08)
    fig.savefig('visualize/fig/261110/d1126_2_parts.png', dpi=150); plt.close(fig)


if os.environ.get('VIZ_ONLY') == 'd1126p':
    _figs_1126_parts(); sys.exit(0)
def _figs_1126_fidelity():
    """11-26 22:1x: Qwen3 verdict generations, text similarity to FP16's own output (1 = identical) for our picks (s0le)
    and the knapsack-FP16 picks, per budget; left = mean over the 8 verdict families, right = single-doc QA. Read-only from
    out/actquant/cpu/tdiag_1614814.out (other session, tests/analysis/token_diag.py). Diagnosis only (verdict outputs)."""
    import re
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    T_ = open('/home1/leesangjun/out/actquant/cpu/tdiag_1614814.out').read()
    D = {}
    for blk in T_.split('-- budget ')[1:]:
        b = float(blk.split()[0]); D[b] = {}
        for fam, o, k in re.findall(r'\n\s+(.+?)\s+n\s*\d+ \|.*?fidelity ours ([\d.]+) knap ([\d.]+)', blk):
            D[b][fam.strip()] = (float(o), float(k))
    B = sorted(D)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    for ax, key, ttl in [(axes[0], None, 'Mean over the 8 verdict families'), (axes[1], 'single-doc QA', 'Single-doc QA (qasper-like)')]:
        if key is None:
            o = [sum(v[0] for v in D[b].values()) / len(D[b]) for b in B]; k = [sum(v[1] for v in D[b].values()) / len(D[b]) for b in B]
        else:
            o = [D[b][key][0] for b in B]; k = [D[b][key][1] for b in B]
        for bb in (5.155, 5.762): ax.axvspan(bb - 0.05, bb + 0.05, color='#f6d5d8', lw=0, zorder=0)
        ax.plot(B, k, 's-', color='#e07b39', lw=2, ms=7, label='knapsack (FP16 prices)')
        ax.plot(B, o, 'o-', color='#1f5fa8', lw=2, ms=7, label='our search (fair picks)')
        ax.set_title(ttl, loc='left', fontsize=12, weight='bold'); ax.grid(alpha=0.25)
        ax.set_xlabel('memory budget (GiB)'); ax.set_ylabel('similarity of the generated text to FP16\'s (1 = identical)')
    axes[0].legend(frameon=False, loc='lower right', fontsize=10)
    fig.suptitle("Qwen3: our picks stay closer to FP16's own output at the lowest budget, the knapsack's at most budgets from 5.155 up (red = verdict losses)",
                 fontsize=12.5, weight='bold', x=0.01, ha='left')
    fig.subplots_adjust(left=0.06, right=0.99, top=0.86, bottom=0.12, wspace=0.18)
    fig.savefig('visualize/fig/261110/d1126_4_fidelity.png', dpi=150); plt.close(fig)


def _figs_1127_prices():
    """11-27 04:1x: Qwen3 'price vectors' -- over 255 equal-memory pairs, correlation of each part's bit difference with the
    difference in a benchmark (what it rewards) or in a search score (what it buys), 95% config bootstrap. Read-only from
    out/actquant/cpu/pbb_1619844.out (other session, tests/analysis/price_by_bench.py)."""
    import re
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    T_ = open('/home1/leesangjun/out/actquant/cpu/pbb_1619844.out').read()
    num = r'([+-][\d.]+) \[([+-][\d.]+),([+-][\d.]+)\]'
    R = {}
    for ln in T_.split('\n'):
        m = re.match(r'\s+(\S+)\s+\|\s+' + r'\s+\|\s+'.join([num] * 6), ln)
        if m: R[m[1]] = [tuple(float(m[2 + 3 * i + k]) for k in range(3)) for i in range(6)]
    parts = ['attention weight bits', 'MLP weight bits', 'K-cache bits', 'V-cache bits', 'K channels kept', 'V channels kept']
    rows = [('LBE', 'LongBench-E rewards', '#2e7d32', 'o', -0.30), ('RULER', 'RULER rewards', '#8bc34a', 'o', -0.18),
            ('negJ', 'J at 4K buys (today\'s search score)', '#1f5fa8', 's', 0.0), ('negJ_gov16k', 'J at 16K buys', '#7b52ab', 'D', 0.15),
            ('negdH', 'entropy gap buys', '#e07b39', '^', 0.30)]
    fig, ax = plt.subplots(figsize=(12, 6.4))
    y = list(range(6))[::-1]
    for key, lab, col, mk, off in rows:
        v = R[key]; xs = [a[0] for a in v]; lo = [a[0] - a[1] for a in v]; hi = [a[2] - a[0] for a in v]
        ax.errorbar(xs, [t + off for t in y], xerr=[lo, hi], fmt=mk, color=col, ms=8, capsize=2, lw=1.3, label=lab)
    ax.axvline(0, color='#777', lw=1); ax.axhspan(y[0] - 0.45, y[0] + 0.45, color='#fde2c8', zorder=0, lw=0); ax.axhspan(y[1] - 0.45, y[1] + 0.45, color='#e3ecf8', zorder=0, lw=0)
    ax.set_yticks(y); ax.set_yticklabels(parts, fontsize=11); ax.set_xlim(-0.85, 0.95); ax.grid(axis='x', alpha=0.25)
    ax.set_xlabel('correlation of the part\'s bit difference with the score difference, equal-memory Qwen3 pairs (> 0 = rewards more of this part)')
    ax.legend(loc='lower right', fontsize=9.5, frameon=False)
    fig.suptitle('Qwen3: the benchmarks reward attention bits; J at 4K buys MLP bits, J at 16K and the entropy gap do not',
                 fontsize=12, weight='bold', x=0.01, ha='left')
    fig.subplots_adjust(left=0.17, right=0.99, top=0.91, bottom=0.11)
    fig.savefig('visualize/fig/261110/d1127_1_prices.png', dpi=150); plt.close(fig)


def _figs_1127_entropy():
    """11-27 05:1x: Qwen3 picks, ours (s0le) vs knapsack-FP16, per budget: J (left, log scale) and the entropy gap
    H(compressed) - H(FP16) in nats per token (right; 0 = as sharp as FP16), 16 gov documents at 4K. Read-only from
    out/actquant/cpu/sgdec_1621539.out (other session, tests/analysis/sgap_decomp.py)."""
    import re
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    T_ = open('/home1/leesangjun/out/actquant/cpu/sgdec_1621539.out').read()
    rows = re.findall(r'\n(\d\.\d+) \| ([\d.]+) ([\d.]+) ([+-][\d.]+) ([\d.]+) \| ([\d.]+) ([\d.]+) ([+-][\d.]+) ([\d.]+)', T_)
    B = [float(r[0]) for r in rows]
    Jo = [float(r[1]) for r in rows]; Ho = [float(r[3]) for r in rows]; Jk = [float(r[5]) for r in rows]; Hk = [float(r[7]) for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    for ax in axes:
        for bb in (5.155, 5.762): ax.axvspan(bb - 0.05, bb + 0.05, color='#f6c7cc', lw=0, zorder=0.5)
        ax.axvspan(5.50, 6.02, color='#fff3c4', lw=0, zorder=0); ax.grid(alpha=0.25); ax.set_xlabel('memory budget (GiB)')
    ax = axes[0]
    ax.plot(B, Jk, 's-', color='#e07b39', lw=2, ms=7, label='knapsack (FP16 prices)'); ax.plot(B, Jo, 'o-', color='#1f5fa8', lw=2, ms=7, label='our search (fair picks)')
    ax.set_yscale('log'); ax.set_ylabel('J (lower = closer to FP16)'); ax.set_title('J: the two picks are equal from 5.559 up', loc='left', fontsize=12, weight='bold')
    ax.legend(frameon=False, fontsize=10)
    ax = axes[1]
    ax.axhline(0, color='#444', lw=1.2, ls='--'); ax.text(4.5, -0.015, 'as sharp as FP16', ha='left', fontsize=9, color='#444')
    ax.plot(B, Hk, 's-', color='#e07b39', lw=2, ms=7); ax.plot(B, Ho, 'o-', color='#1f5fa8', lw=2, ms=7)
    ax.set_ylim(-0.06, 0.26); ax.set_ylabel('entropy gap H(compressed) - H(FP16), nats per token')
    ax.set_title('Sharpness: ours flatter than FP16 at 5.559-5.964', loc='left', fontsize=12, weight='bold')
    ax.annotate('4.548 off scale:\nours +0.57, knapsack +0.67', (4.62, 0.25), fontsize=9, va='top')
    fig.suptitle('Qwen3: same J, different confidence -- J cannot see that our mid-budget picks blur the next-token distribution (yellow); red = losses',
                 fontsize=12.5, weight='bold', x=0.01, ha='left')
    fig.subplots_adjust(left=0.07, right=0.99, top=0.85, bottom=0.12, wspace=0.22)
    fig.savefig('visualize/fig/261110/d1127_2_entropy.png', dpi=150); plt.close(fig)


def _figs_1127_genome():
    """11-27 15:34: Qwen3, genome MAP-Elites search (leaves the stage-1 product) vs our product BO after the same evaluations
    (round 200: 10,476), per budget: J at 4K (left, log; knapsack J from sgdec_1621539.out), attention-W bits (middle), MLP-W bits
    (right) of each pick. Read-only from out/actquant/cpu/gvs_1633875.out (other session, tests/analysis/genome_vs_s0le.py)."""
    import re
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    T_ = open('/home1/leesangjun/out/actquant/cpu/gvs_1633875.out').read()
    rows = re.findall(r'  ([\d.]+): J genome ([\d.]+) vs product ([\d.]+) .*?parts genome ([\d. ]+) \| product ([\d. ]+) \| knapsack ([\d. ]+)', T_)
    B = [float(r[0]) for r in rows]; Jg = [float(r[1]) for r in rows]; Jp = [float(r[2]) for r in rows]
    P = {k: [[float(x) for x in r[i].split()] for r in rows] for k, i in (('g', 3), ('p', 4), ('k', 5))}
    S_ = open('/home1/leesangjun/out/actquant/cpu/sgdec_1621539.out').read()
    kr = re.findall(r'\n(\d\.\d+) \| ([\d.]+) ([\d.]+) ([+-][\d.]+) ([\d.]+) \| ([\d.]+)', S_)
    Kb = [float(r[0]) for r in kr]; Kj = [float(r[5]) for r in kr]
    st = dict(k=('s-', '#e07b39', 'knapsack (FP16 prices)'), g=('^-', '#7b3fa0', 'genome search (outside our space)'),
              p=('o-', '#1f5fa8', 'our product search'))
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
    for ax in axes:
        for bb in (5.155, 5.762): ax.axvspan(bb - 0.05, bb + 0.05, color='#f6c7cc', lw=0, zorder=0.5)
        ax.grid(alpha=0.25); ax.set_xlabel('memory budget (GiB)')
    ax = axes[0]
    ax.plot(Kb, Kj, st['k'][0], color=st['k'][1], lw=2, ms=7, label=st['k'][2])
    ax.plot(B, Jg, st['g'][0], color=st['g'][1], lw=2, ms=7, label=st['g'][2])
    ax.plot(B, Jp, st['p'][0], color=st['p'][1], lw=2, ms=7, label=st['p'][2])
    ax.set_yscale('log'); ax.set_ylabel('J at 4K (lower = closer to FP16)')
    ax.set_title('J: genome is worse than ours at 8 of 10 budgets', loc='left', fontsize=12, weight='bold')
    for j, (title, lab) in enumerate((('Attention weights: genome above ours at 5 of 10', 'attention-W bits per weight'),
                                      ('MLP weights', 'MLP-W bits per weight'))):
        ax = axes[j + 1]
        for k in ('k', 'g', 'p'):
            ax.plot(B, [x[j] for x in P[k]], st[k][0], color=st[k][1], lw=2, ms=7)
        ax.set_ylabel(lab); ax.set_title(title, loc='left', fontsize=12, weight='bold')
    h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, loc='lower center', ncol=3, frameon=False, fontsize=10.5)
    fig.suptitle('Qwen3, genome search final (10,476 evaluations each): more attention bits at some budgets, worse J at 8 of 10 (red = verdict losses)',
                 fontsize=12.5, weight='bold', x=0.01, ha='left')
    fig.subplots_adjust(left=0.05, right=0.99, top=0.86, bottom=0.2, wspace=0.25)
    fig.savefig('visualize/fig/261110/d1127_3_genome.png', dpi=150); plt.close(fig)


def _figs_1128_mad():
    """11-28 20:19: MAD testbed (other session). Left: within J's indifference set (|ln J ratio| <= 0.02, same budget, Qwen3 plain-J
    archive), the largest spread of each part / reading in sd units, per budget (mad_1644900.out). Right: the registered J-tied pairs
    (madmk_1644934.out): high and low value of the varied part per pair. Read-only."""
    import re
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    T_ = open('/home1/leesangjun/out/actquant/cpu/mad_1644900.out').read()
    R = re.findall(r'b ([\d.]+): (\d+) cands, (\d+) J-tied pairs \| dH ([\d.]+)sd .*?attW ([\d.]+)sd .*?mlpW ([\d.]+)sd .*?Kb ([\d.]+)sd .*?Vb ([\d.]+)sd', T_)
    B = [float(r[0]) for r in R]
    D = {'attention W bits': ([float(r[4]) for r in R], '#1f5fa8', 'o'), 'K bits': ([float(r[6]) for r in R], '#e07b39', 's'),
         'V bits': ([float(r[7]) for r in R], '#2e7d32', '^'), 'MLP W bits': ([float(r[5]) for r in R], '#9a9a9a', 'D'),
         'entropy gap': ([float(r[3]) for r in R], '#c2185b', 'X')}
    M_ = open('/home1/leesangjun/out/actquant/cpu/madmk_1644934.out').read()
    P = re.findall(r'(attW|Kb|Vb|dH)\s+b ([\d.]+): hi \d+ lo \d+ \| dlnJ ([+-][\d.]+) \| attW ([\d.]+)/([\d.]+) mlpW [\d./]+ Kb ([\d.]+)/([\d.]+) Vb ([\d.]+)/([\d.]+)', M_)
    RD = open('/home1/leesangjun/out/actquant/cpu/mad_read_1651322.out').read()   # 11-29 08:20 registered read, 22 / 22 pairs
    RES = {(d, b): (float(m), sg == ' *') for d, b, m, sg in re.findall(r'(attW|Kb|Vb|dH)\s+b ([\d.]+) hi \d+ lo \d+: macro hi-lo ([+-][\d.]+) \[[^\]]+\]( \*)?', RD)}
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.6))
    ax = axes[0]
    for k, (v, c, mk) in D.items():
        ax.plot(B, v, mk + '-', color=c, lw=2, ms=7, label=k)
    ax.set_xlabel('memory budget (GiB)'); ax.set_ylabel('largest spread among configs J calls equal (sd units)')
    ax.set_title('What J cannot see: configs within 2% J differ by up to 3.8 sd', loc='left', fontsize=12, weight='bold')
    ax.grid(alpha=0.25); ax.legend(frameon=False, fontsize=10)
    ax = axes[1]
    col = {'attW': ('#1f5fa8', 'attention W bits'), 'Kb': ('#e07b39', 'K bits'), 'Vb': ('#2e7d32', 'V bits')}
    off = {'attW': -0.03, 'Kb': 0.0, 'Vb': 0.03}
    seen = set()
    for d, b, dj, ah, al, kh, kl, vh, vl in P:
        if d not in col: continue
        hi, lo = {'attW': (ah, al), 'Kb': (kh, kl), 'Vb': (vh, vl)}[d]
        x = float(b) + off[d]; c, lab = col[d]
        ax.plot([x, x], [float(lo), float(hi)], '-', color=c, lw=2.2, alpha=0.8)
        ax.scatter([x], [float(hi)], color=c, s=55, zorder=3, label=None if d in seen else lab + ' (high / low)')
        ax.scatter([x], [float(lo)], facecolors='white', edgecolors=c, s=55, zorder=3, linewidths=1.6)
        seen.add(d)
        m, sg = RES.get((d, b), (None, False))
        if m is not None:
            ax.annotate(f'{m:+.1f}' + ('*' if sg else ''), (x, max(float(hi), float(lo)) + 0.04), ha='center', va='bottom', fontsize=10 if sg else 8,
                        weight='bold' if sg else 'normal', color='#b00020' if sg else '#777')
    ax.set_xlabel('memory budget (GiB)'); ax.set_ylabel('bits (filled = high arm, hollow = low arm)')
    ax.axvspan(5.27, 6.3, color='#eeeeee', lw=0, zorder=0); ax.text(5.29, 1.88, 'from 5.357 up: every pair within +-1.1', fontsize=9.5, color='#555'); ax.set_ylim(1.8, 4.2)
    ax.set_title('Registered read (11-29 08:20): 4 of 22 pairs split, all at <= 5.155 GiB', loc='left', fontsize=12, weight='bold')
    ax.grid(alpha=0.25)
    h2, l2 = ax.get_legend_handles_labels(); fig.legend(h2, l2, loc='lower right', ncol=3, frameon=False, fontsize=10, bbox_to_anchor=(0.99, 0.0))
    fig.suptitle('Qwen3: J ignores large allocation differences; the calibration benchmarks care only at low budgets (numbers = macro, high - low arm; * significant)',
                 fontsize=12.5, weight='bold', x=0.01, ha='left')
    fig.subplots_adjust(left=0.06, right=0.99, top=0.86, bottom=0.17, wspace=0.2)
    fig.savefig('visualize/fig/261110/d1128_1_mad.png', dpi=150); plt.close(fig)


def _figs_1130_families():
    """11-30 01:57 cross-family ceiling (other session, verdict_family_conflict.py): per verdict family, sd of the
    (arm - s0le) differences across 130 configs (left) and leave-one-family-out sign agreement of the other 7 families
    vs J with that family (right). Read-only from out/actquant/cpu/vfc_1660647.out."""
    import re
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    T_ = open('/home1/leesangjun/out/actquant/cpu/vfc_1660647.out').read()
    R = re.findall(r'\n\s+([\w-]+)\s*: rest-of-verdict\s+(\d+) /\s+(\d+) = [\d.]+ \| J\s+(\d+) /\s+(\d+) = [\d.]+ \| sd of d ([\d.]+)', T_)
    fam = [r[0] for r in R]; rest = [int(r[1]) / int(r[2]) for r in R]; jj = [int(r[3]) / int(r[4]) for r in R]; sd = [float(r[5]) for r in R]
    order = sorted(range(len(fam)), key=lambda i: sd[i])
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4), gridspec_kw={'width_ratios': [1, 1.25]})
    ax = axes[0]; y = range(len(order))
    ax.barh(list(y), [sd[i] for i in order], color=['#c2185b' if fam[i] == 'Recall' else '#9ec5e8' for i in order], height=0.6)
    ax.set_yticks(list(y)); ax.set_yticklabels([fam[i] for i in order])
    for k, i in enumerate(order): ax.text(sd[i] + 0.15, k, f'{sd[i]:.1f}', va='center', fontsize=10)
    ax.set_xlabel('sd of (arm - our pick) family score across 130 configs (points)'); ax.grid(axis='x', alpha=0.25)
    ax.set_title('Recall (HELMET json_kv) moves the verdict most', loc='left', fontsize=12, weight='bold')
    ax = axes[1]; x = list(range(len(order)))
    ax.axhline(0.5, color='#777', ls='--', lw=1); ax.text(len(order) - 0.6, 0.505, 'chance', fontsize=9, color='#555', ha='right')
    ax.scatter([k - 0.12 for k in x], [rest[i] for i in order], s=90, color='#e07b39', label='mean of the other 7 verdict families', zorder=3)
    ax.scatter([k + 0.12 for k in x], [jj[i] for i in order], s=90, color='#1f5fa8', marker='D', label='J (our search score)', zorder=3)
    ax.set_xticks(x); ax.set_xticklabels([fam[i] for i in order], rotation=0, fontsize=9.5); ax.set_ylim(0.4, 0.95)
    ax.set_ylabel('sign agreement with the held-out family'); ax.grid(axis='y', alpha=0.25); ax.legend(frameon=False, fontsize=10, loc='lower right')
    ax.set_title('J predicts an unseen family about as well as 7 real benchmarks do', loc='left', fontsize=12, weight='bold')
    fig.suptitle('Both models, 130 benchmarked configs vs our picks: J sits at the cross-task ceiling; one task (Recall) dominates the verdict',
                 fontsize=12.5, weight='bold', x=0.01, ha='left')
    fig.subplots_adjust(left=0.08, right=0.99, top=0.85, bottom=0.12, wspace=0.25)
    fig.savefig('visualize/fig/261110/d1130_1_families.png', dpi=150); plt.close(fig)



def _figs_1130_proxies():
    """11-30 proxy scoreboard: verdict macro sign agreement (|d| > 0.5, both models, arm configs vs our pick) of every
    search score tested, against the verdict's own split-half reliability (0.87 [0.81, 0.94]). Numbers transcribed from
    PROJECT.md 11-30 entries (CPF 04:49, KVR 03:29/03:31, TSF 00:35, AOE / J+AOE 17:03, EB 17:09, minimax 17:09,
    AFR 18:46, reliability 18:48); cost in units of one J evaluation from the 19:03 ledger."""
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    rows = [  # name, agreement, kind, cost (J units)
        ('J (our search score)', 0.72, 'J', '1'),
        ('J + CPF (code positions)', 0.77, 'Jvar', '2'),
        ('CPF (code positions)', 0.73, 'Jvar', '1'),
        ('minimax over 5 proxies', 0.70, 'combo', '~5'),
        ('J + AOE (attention output)', 0.67, 'combo', '~1'),
        ('AOE (attention output)', 0.66, 'single', '~1'),
        ('J + KVR (key-value retrieval)', 0.66, 'combo', '2'),
        ('TSF (task-state fidelity)', 0.64, 'single', '1'),
        ('KVR (key-value retrieval)', 0.58, 'single', '1'),
        ('AFR at 4K (attention routing)', 0.58, 'single', '~1'),
        ('empirical-Bayes mix of 5', 0.56, 'combo', '~5'),
        ('AFR at 16K (attention routing)', 0.48, 'single', '~1.2'),
    ]
    col = {'J': '#1f5fa8', 'Jvar': '#7fb0dc', 'single': '#e07b39', 'combo': '#8e44ad'}
    lab = {'J': 'J', 'Jvar': 'J variant (excluded by the 11-30 goal)', 'single': 'other single score', 'combo': 'combination of scores'}
    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    ax.axvspan(0.81, 0.94, color='#2e7d32', alpha=0.12, lw=0)
    ax.axvline(0.87, color='#2e7d32', lw=1.5)
    ax.text(0.875, len(rows) - 0.35, 'verdict reliability\n0.87 [0.81, 0.94]', color='#2e7d32', fontsize=9.5, va='top')
    ax.axvline(0.5, color='#777', ls='--', lw=1); ax.text(0.505, len(rows) - 0.35, 'chance', color='#555', fontsize=9.5, va='top')
    ax.axvline(0.72, color='#1f5fa8', ls=':', lw=1)
    seen = set()
    for k, (n, a, kd, c) in enumerate(rows):
        y = len(rows) - 1 - k
        ax.scatter([a], [y], s=110, color=col[kd], zorder=3, label=None if kd in seen else lab[kd]); seen.add(kd)
        ax.text(a + 0.008, y, f'{a:.2f}', va='center', fontsize=9.5)
        ax.text(1.005, y, c, va='center', fontsize=9.5, transform=ax.get_yaxis_transform())
    ax.text(1.005, len(rows) - 0.4, 'cost\n(x J)', fontsize=9, weight='bold', transform=ax.get_yaxis_transform(), va='bottom')
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows[::-1]], fontsize=10)
    ax.set_xlim(0.44, 0.96); ax.set_ylim(-0.6, len(rows) + 0.4)
    ax.set_xlabel('agreement with the sign of the benchmark difference (130 configs, |difference| > 0.5 points)')
    ax.grid(axis='x', alpha=0.25); ax.legend(frameon=False, fontsize=9.5, loc='lower left', bbox_to_anchor=(0.36, 0.0))
    ax.set_title('No non-J score beats J (0.72); the benchmark itself allows ~0.87',
                 loc='left', fontsize=12, weight='bold')
    fig.subplots_adjust(left=0.25, right=0.93, top=0.92, bottom=0.1)
    fig.savefig('visualize/fig/261110/d1130_2_proxies.png', dpi=150); plt.close(fig)



def _figs_1130_manyshot():
    """11-30 22:21 many-shot aggregation probe (other session, tests/manyshot_probe.py): accuracy vs context length on a
    synthetic majority-vote task, FP16 vs our pick vs the knapsack at the Qwen3 win (4.548) and loss (5.155, 5.762)
    budgets. Read-only from save/manyshot/Qwen3-8B.jsonl."""
    import json
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    R = [json.loads(l) for l in open('save/manyshot/Qwen3-8B.jsonl')]
    fp = sorted([(r['L'], r['acc']) for r in R if r['tag'] == 'fp16'])
    buds = [('4.548', 'verdict: ours WINS (+2.6)'), ('5.155', 'verdict: ours loses (-1.3)'), ('5.762', 'verdict: ours loses (-1.1)')]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    for ax, (b, vt) in zip(axes, buds):
        ax.plot([x for x, _ in fp], [y for _, y in fp], ls='--', color='#555', lw=2, marker='o', ms=6, label='FP16')
        for pre, lab, c, m in (('s0le', 'our pick', '#1f5fa8', 'D'), ('knap', 'knapsack', '#e07b39', 's')):
            pts = sorted([(r['L'], r['acc']) for r in R if r['tag'].startswith(pre) and r['budget'] == b])
            ax.plot([x for x, _ in pts], [y for _, y in pts], color=c, lw=2, marker=m, ms=7, label=lab)
            ax.annotate(f'{pts[-1][1]:.2f}', (pts[-1][0], pts[-1][1]), textcoords='offset points',
                        xytext=(6, -12 if pre == 's0le' else 4), fontsize=9.5, color=c)
        ax.set_xscale('log', base=2); ax.set_xticks([1024, 2048, 4096, 8192, 16384]); ax.set_xticklabels(['1K', '2K', '4K', '8K', '16K'])
        ax.set_title(f'{b} GiB - {vt}', loc='left', fontsize=11.5, weight='bold'); ax.grid(alpha=0.25); ax.set_xlabel('context length (more demos per key)')
    axes[0].set_ylabel('accuracy (majority label over noisy demos)'); axes[0].set_ylim(0.15, 1.05); axes[0].legend(frameon=False, loc='lower right')
    fig.suptitle('Qwen3, synthetic many-shot task: every config keeps improving with more demos; the knapsack leads where ours WINS the benchmark',
                 fontsize=12.5, weight='bold', x=0.01, ha='left')
    fig.subplots_adjust(left=0.06, right=0.99, top=0.83, bottom=0.14, wspace=0.08)
    fig.savefig('visualize/fig/261110/d1130_3_manyshot.png', dpi=150); plt.close(fig)



def _figs_1201_icswap():
    """12-01 13:57 ICL part-swap (other session, tests/analysis/icswap_read.py): absolute trec score (mean of trec_coarse
    and trec_fine, HELMET 200 items) of our pick, our pick with ONE part copied from the knapsack, and the knapsack, at the
    two Qwen3 loss budgets. J values of our pick and the MLP-W hybrid from the 14:03 entry (save/tail/Qwen3-8B_icswap.jsonl).
    Read-only from out/actquant/cpu/icswap_read_1680504.out."""
    import re
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    T_ = open('/home1/leesangjun/out/actquant/cpu/icswap_read_1680504.out').read()
    R = re.findall(r'([\d.]+) swap (\w+)\s+mem ([\d.]+).*?trec_coarse s0le ([\d.]+) hyb ([\d.]+) knap ([\d.]+).*?trec_fine s0le ([\d.]+) hyb ([\d.]+) knap ([\d.]+)', T_)
    Jv = {'5.155': (0.0416, 0.0499), '5.762': (0.0168, 0.0178)}
    nm = {'attW': '+ knapsack attention W', 'mlpW': '+ knapsack MLP W', 'K': '+ knapsack K cache', 'V': '+ knapsack V cache'}
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), sharex=True)
    for ax, b in zip(axes, ['5.155', '5.762']):
        rows = [r for r in R if r[0] == b]
        s0 = (float(rows[0][3]) + float(rows[0][6])) / 2; kn = (float(rows[0][5]) + float(rows[0][8])) / 2
        lab = ['our pick'] + [nm[r[1]] for r in rows] + ['knapsack pick']
        val = [s0] + [(float(r[4]) + float(r[7])) / 2 for r in rows] + [kn]
        col = ['#1f5fa8'] + ['#2e7d32' if r[1] == 'mlpW' else '#9e9e9e' for r in rows] + ['#e07b39']
        y = list(range(len(lab)))[::-1]
        ax.barh(y, val, color=col, height=0.62)
        for yy, v in zip(y, val): ax.text(v + 0.3, yy, f'{v:.1f}', va='center', fontsize=10)
        ax.set_yticks(y); ax.set_yticklabels(lab, fontsize=10); ax.set_xlim(55, 74)
        j0, j1 = Jv[b]
        ax.set_title(f'{b} GiB  |  J: ours {j0:.4f}, MLP hybrid {j1:.4f} (worse)', loc='left', fontsize=11, weight='bold')
        ax.grid(axis='x', alpha=0.25); ax.set_xlabel('trec accuracy (mean of trec_coarse and trec_fine, 200 items)')
    fig.suptitle('Qwen3 many-shot ICL losses: copying only the knapsack MLP-weight placement recovers the gap; J calls it worse',
                 fontsize=12.5, weight='bold', x=0.01, ha='left')
    fig.subplots_adjust(left=0.15, right=0.99, top=0.83, bottom=0.13, wspace=0.42)
    fig.savefig('visualize/fig/261110/d1201_1_icswap.png', dpi=150); plt.close(fig)



def _figs_1201_icctl():
    """12-01 15:51 ICL causal controls (other session, tests/analysis/icctl_read2.py, joint hash-clustered bootstrap):
    absolute trec mean (trec_coarse + trec_fine, 200 items, 175 / 152 unique inputs) per arm at the two Qwen3 loss
    budgets. Values transcribed from PROJECT.md 12-01 15:51; J of our pick and the MLP hybrid from 12-01 14:03."""
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    arms = ['our pick', '+ knapsack gate_proj only', '+ knapsack up_proj only', '+ knapsack down_proj only',
            '+ knapsack MLP W (all three)', '+ knapsack attention W + MLP W', 'knapsack pick', 'knapsack pick with OUR MLP W']
    V = {'5.155': [65.1, 65.8, 66.9, 66.6, 69.7, 71.7, 71.0, 68.4], '5.762': [61.2, 64.8, 63.3, 63.5, 69.8, 69.4, 69.0, 60.2]}
    Jv = {'5.155': (0.0416, 0.0499), '5.762': (0.0168, 0.0178)}
    col = ['#1f5fa8', '#a5d6a7', '#a5d6a7', '#a5d6a7', '#2e7d32', '#2e7d32', '#e07b39', '#f4b183']
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4), sharex=True)
    for ax, b in zip(axes, ['5.155', '5.762']):
        y = list(range(len(arms)))[::-1]
        ax.barh(y, V[b], color=col, height=0.62)
        for yy, v in zip(y, V[b]): ax.text(v + 0.3, yy, f'{v:.1f}', va='center', fontsize=10)
        ax.set_yticks(y); ax.set_yticklabels(arms, fontsize=10); ax.set_xlim(55, 75)
        j0, j1 = Jv[b]
        ax.set_title(f'{b} GiB  |  J ours {j0:.4f} < MLP hybrid {j1:.4f}', loc='left', fontsize=11, weight='bold')
        ax.grid(axis='x', alpha=0.25); ax.set_xlabel('trec accuracy (mean of trec_coarse and trec_fine)')
    fig.suptitle('Qwen3 ICL losses: the knapsack MLP placement recovers the gap; no single projection does; J ranks it worse',
                 fontsize=12.5, weight='bold', x=0.01, ha='left')
    fig.subplots_adjust(left=0.19, right=0.99, top=0.85, bottom=0.11, wspace=0.7)
    fig.savefig('visualize/fig/261110/d1201_2_icctl.png', dpi=150); plt.close(fig)



def _figs_1201_pertask():
    """12-01 22:05 per-task view (other session, tests/analysis/all_budget_task_tokens.py): absolute per-task score of
    our pick (s0le) and the knapsack pick at the four decisive Qwen3 budgets (HELMET-200 + LongBench 16K); * = Holm-
    significant over the 18 tasks of that budget. Read-only from save/rule/all_budget_task_tokens.json."""
    import json
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    D = json.load(open('save/rule/all_budget_task_tokens.json'))
    fam = {'json_kv': 'Recall', 'kilt': 'RAG', 'msmarco': 'Re-rank', 'icl': 'ICL', 'qasper': 'SDQA', 'trec': 'Few-shot',
           'triviaqa': 'Few-shot', 'samsum': 'Few-shot', 'qmsum': 'Summ', 'multi_news': 'Summ', 'lcc': 'Code', 'repobench': 'Code'}
    buds = [('4.548', 'tie on average'), ('5.155', 'knapsack +0.87'), ('5.357', 'ours +0.74'), ('5.762', 'knapsack +1.06')]
    tasks = [r['task'] for r in D['5.155']['rows']]
    fig, axes = plt.subplots(1, 4, figsize=(17, 8.2), sharey=True)
    y = list(range(len(tasks)))[::-1]
    for ax, (b, lab) in zip(axes, buds):
        R = {r['task']: r for r in D[b]['rows']}
        for yy, t in zip(y, tasks):
            r = R[t]; sig = r['holm'] < 0.05
            ax.plot([r['s0le'], r['knap']], [yy, yy], color='#bbbbbb', lw=1.5, zorder=1)
            ax.scatter([r['s0le']], [yy], color='#1f5fa8', marker='D', s=46, zorder=3, label='our pick' if yy == y[0] else None)
            ax.scatter([r['knap']], [yy], color='#e07b39', marker='s', s=46, zorder=3, label='knapsack pick' if yy == y[0] else None)
            if sig: ax.text(max(r['s0le'], r['knap']) + 1.5, yy, '*', va='center', fontsize=14, color='#c2185b', weight='bold')
        ax.set_title(f'{b} GiB ({lab})', loc='left', fontsize=11.5, weight='bold'); ax.set_xlim(0, 105)
        ax.grid(axis='x', alpha=0.25); ax.set_xlabel('task score (absolute)')
    def nm(t):
        k = t.split(':')[1]
        f = next((v for kk, v in fam.items() if k.startswith(kk) or kk in k), '')
        if t.startswith('L:trec'): f = 'Few-shot'
        return f"{k}  ({'HELMET' if t[0] == 'H' else 'LongBench'}, {f})"
    axes[0].set_yticks(y); axes[0].set_yticklabels([nm(t) for t in tasks], fontsize=9.5)
    axes[0].legend(frameon=False, loc='lower right', fontsize=9.5)
    fig.suptitle('Qwen3, every task at the four decisive budgets: equal averages hide large opposite task effects (* = Holm-significant)',
                 fontsize=12.5, weight='bold', x=0.01, ha='left')
    fig.subplots_adjust(left=0.17, right=0.99, top=0.9, bottom=0.07, wspace=0.08)
    fig.savefig('visualize/fig/261110/d1201_3_pertask.png', dpi=150); plt.close(fig)



def _figs_1202_select():
    """12-02 01:07 (R9, other session + Codex): J's all-pair concordance with the 8-family macro on the 40-config panel
    (pairs with |macro d| > 0.5) per budget, against a plug-in ceiling ~0.95 and chance 0.5; and the held-out best-of-panel
    gain over our pick (winner chosen on half the items, scored on the other half; 2,000 splits, median and 95% range).
    Values transcribed from PROJECT.md 12-02 01:07."""
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    b = ['4.548', '5.155', '5.357', '5.762']
    conc = [0.60, 0.31, 0.88, 0.45]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6), gridspec_kw={'width_ratios': [1.1, 1]})
    ax = axes[0]; x = range(4)
    ax.bar(x, conc, color=['#1f5fa8'] * 4, width=0.55)
    for i, v in enumerate(conc): ax.text(i, v + 0.02, f'{v:.2f}', ha='center', fontsize=11)
    ax.axhline(0.95, color='#2e7d32', lw=1.5); ax.text(3.35, 0.955, 'ceiling ~0.95', color='#2e7d32', fontsize=9.5, ha='right', va='bottom')
    ax.axhline(0.5, color='#777', ls='--', lw=1); ax.text(3.35, 0.505, 'chance', color='#555', fontsize=9.5, ha='right', va='bottom')
    ax.set_xticks(list(x)); ax.set_xticklabels([f'{v} GiB' for v in b]); ax.set_ylim(0, 1.05)
    ax.set_ylabel('share of config pairs J orders correctly'); ax.grid(axis='y', alpha=0.25)
    ax.set_title('J orders configs within a budget far below the ceiling', loc='left', fontsize=11.5, weight='bold')
    ax = axes[1]
    med = [None, 0.86, None, 0.86]; lo = [None, -0.07, None, -0.04]; hi = [None, 1.28, None, 1.07]
    for i in (1, 3):
        ax.plot([lo[i], hi[i]], [i, i], color='#e07b39', lw=3, solid_capstyle='round')
        ax.scatter([med[i]], [i], color='#e07b39', s=80, zorder=3)
        ax.text(hi[i] + 0.05, i, f'+{med[i]:.2f} points', va='center', fontsize=10.5)
    for i in (0, 2): ax.text(0.02, i, 'no held-out headroom: our pick is best', va='center', fontsize=10, color='#555')
    ax.axvline(0, color='#777', lw=1); ax.axvline(0.51, color='#8e44ad', ls=':', lw=1.5)
    ax.text(0.53, -0.45, 'smallest gain detectable (80% power)', color='#8e44ad', fontsize=9, va='center')
    ax.set_yticks(range(4)); ax.set_yticklabels([f'{v} GiB' for v in b]); ax.set_xlim(-0.3, 1.9); ax.set_ylim(3.5, -0.7)
    ax.set_xlabel('held-out gain of the best panel config over our pick (macro points)'); ax.grid(axis='x', alpha=0.25)
    ax.set_title('Real selection headroom exists only at 5.155 and 5.762', loc='left', fontsize=11.5, weight='bold')
    fig.suptitle('Qwen3, 40 benchmarked configs: how well J selects within a budget', fontsize=12.5, weight='bold', x=0.01, ha='left')
    fig.subplots_adjust(left=0.07, right=0.98, top=0.83, bottom=0.14, wspace=0.3)
    fig.savefig('visualize/fig/261110/d1202_1_select.png', dpi=150); plt.close(fig)


if os.environ.get('VIZ_ONLY') == 'd1202s':
    _figs_1202_select(); sys.exit(0)

if os.environ.get('VIZ_ONLY') == 'd1201t':
    _figs_1201_pertask(); sys.exit(0)

if os.environ.get('VIZ_ONLY') == 'd1201c':
    _figs_1201_icctl(); sys.exit(0)

if os.environ.get('VIZ_ONLY') == 'd1201i':
    _figs_1201_icswap(); sys.exit(0)

if os.environ.get('VIZ_ONLY') == 'd1130s':
    _figs_1130_manyshot(); sys.exit(0)

if os.environ.get('VIZ_ONLY') == 'd1130p':
    _figs_1130_proxies(); sys.exit(0)

if os.environ.get('VIZ_ONLY') == 'd1130f':
    _figs_1130_families(); sys.exit(0)
if os.environ.get('VIZ_ONLY') == 'd1128m':
    _figs_1128_mad(); sys.exit(0)
if os.environ.get('VIZ_ONLY') == 'd1127g':
    _figs_1127_genome(); sys.exit(0)
if os.environ.get('VIZ_ONLY') == 'd1127e':
    _figs_1127_entropy(); sys.exit(0)
if os.environ.get('VIZ_ONLY') == 'd1127p':
    _figs_1127_prices(); sys.exit(0)
if os.environ.get('VIZ_ONLY') == 'd1126f':
    _figs_1126_fidelity(); sys.exit(0)
if os.environ.get('VIZ_ONLY') == 'd1126a':
    _figs_1126_arms(); sys.exit(0)
if os.environ.get('VIZ_ONLY') == 'd1126m':
    _figs_1126_metrics(); sys.exit(0)
if os.environ.get('VIZ_ONLY') == 'd1125u':
    _figs_1125_arms(); sys.exit(0)
if os.environ.get('VIZ_ONLY') == 'd1125t':
    _figs_1125_selm2(); sys.exit(0)
if os.environ.get('VIZ_ONLY') == 'd1125s':
    _figs_1125_selm(); sys.exit(0)
if os.environ.get('VIZ_ONLY') == 'd1124p':
    _figs_1124_prov(); sys.exit(0)
if os.environ.get('VIZ_ONLY') == 'd1124g':
    _figs_1124_goal(); sys.exit(0)
if os.environ.get('VIZ_ONLY') == 'd1124c':
    _figs_1124_conv(); sys.exit(0)
if os.environ.get('VIZ_ONLY') == 'd1124j':
    _figs_1124_jrsel(); sys.exit(0)
if os.environ.get('VIZ_ONLY') == 'd1110':
    _figs_1110(); sys.exit(0)
if os.environ.get('VIZ_ONLY') == 'd1123l':
    _figs_1123_longJ(); sys.exit(0)
if os.environ.get('VIZ_ONLY') == 'd1123p':
    _figs_1123_pertask(); sys.exit(0)
if os.environ.get('VIZ_ONLY') == 'd1122o':
    _figs_1122_overall(); sys.exit(0)
if os.environ.get('VIZ_ONLY') == 'd1122':
    _figs_1122(); sys.exit(0)
if os.environ.get('VIZ_ONLY') == 'core':
    _figs_core(); sys.exit(0)
if os.environ.get('VIZ_ONLY') == 'd1101':
    _figs_1101(); sys.exit(0)
if os.environ.get('VIZ_ONLY') == 'd1031':
    _figs_1031(); sys.exit(0)
if os.environ.get('VIZ_ONLY') == 'd1025':
    _figs_1025(); sys.exit(0)
if os.environ.get('VIZ_ONLY') == 'whysplit':
    _figs_why_split(); sys.exit(0)
if os.environ.get('VIZ_ONLY') == 'mckp':
    _figs_mckp(); sys.exit(0)
if os.environ.get('VIZ_ONLY') == 'deck4':
    _figs_deck4(); sys.exit(0)
if os.environ.get('VIZ_ONLY') == 'deck':
    _figs_deck(); _figs_deck2(); _figs_deck3(); _figs_deck4(); _figs_mckp(); _figs_why_split(); sys.exit(0)
def rd(f):
    return {(x['task'], x['sample_index']): x['score'] for x in map(json.loads, open(f))} if f and os.path.exists(f) else None
def acc(R): return 100 * np.mean(list(R.values()))
def boot(ds, n=1500):
    mu = np.mean([x.mean() for x in ds]); bs = [np.mean([x[rng.integers(len(x), size=len(x))].mean() for x in ds]) for _ in range(n)]
    return mu, np.percentile(bs, 2.5), np.percentile(bs, 97.5)
def last(d):
    it = sorted(glob.glob(f'{d}/iter_*.stats'), key=lambda p: int(p.rsplit('_', 1)[1].split('.')[0])); return it[-1] if it else None
def vals(path):
    return {json.dumps(e[0], sort_keys=True): e[1] for e in json.load(open(path))['archive']} if path else {}

# ───────────── post_search runs (seed 0): arm -> budget -> (arch key, per-example) ─────────────
ARMS = [('coarse grid', '_smargin_a100_measured/'), ('fine+coarse grid', '_smargin_fine_plus_coarse_a100/'),
        ('BO 800 (4/16/64K)', '_ehvi_ctx_a100/iter_16'), ('BO 800 (16K)', '_ehvi_16k_a100/iter_16'),
        ('BO 50x200 (all ctx)', '_ehvi_allctx_strat_a100/iter_2'), ('split sweep', '_sweep48_a100/iter_')]
RUNS = {}
for f in glob.glob(f'{LOG}/*.out'):
    try: txt = open(f, errors='ignore').read()
    except OSError: continue
    se = re.findall(r'\[post_search\] --second_expr (\S+)', txt); pe = re.findall(r'Per-example RULER results saved to (\S+per_example\S*\.jsonl)', txt)
    ar = re.findall(r'^arch: (\{.*\})\s*$', txt, re.M)
    if not se or not pe or not ar: continue
    m = next((k for k in MODELS if k in se[-1]), None); arm = next((a for a, t in ARMS if t in se[-1]), None)
    if m is None or arm is None: continue
    mm = re.search(r'memory_([0-9.]+)_([0-9.]+)', pe[-1]); b = round((float(mm.group(1)) + float(mm.group(2))) / 2 / 2 ** 30, 3)
    R = rd(pe[-1] if os.path.isabs(pe[-1]) else os.path.join(REPO, pe[-1]))
    if R: RUNS.setdefault(m, {}).setdefault(arm, {})[b] = (json.dumps(ast.literal_eval(ar[-1]), sort_keys=True), R)

def nearest(d, b):
    k = min(d, key=lambda x: abs(x - b)) if d else None
    return d[k] if k is not None and abs(k - b) < 0.01 else None

def derived(m):
    """tie-rule arms (stage-2 measured-best kept only if its proxy beats the grid pick by > eps) + uniform + recall obj."""
    out = {}; G = RUNS[m]['coarse grid']
    vg = vals(f'{AT}/anchor_grid/{m}_smargin_a100_measured/iter_0.stats')
    for arm, src, eps, name in (('BO 800 (16K)', f'{AT}/pbo/{m}_ehvi_16k_a100/iter_16.stats', MODELS[m]['eps800'], 'BO 800 (16K) + calibrated tie'),
                                ('BO 50x200 (all ctx)', last(f'{AT}/pbo/{m}_ehvi_allctx_strat_a100'), MODELS[m]['eps10k'], 'BO 50x200 + calibrated tie')):
        vb = vals(src); d = {}
        for b in MODELS[m]['bud']:
            g, o = nearest(G, b), nearest(RUNS[m].get(arm, {}), b)
            if g is None or o is None: continue
            d[b] = o if (vb.get(o[0], np.inf) / vg.get(g[0], np.nan) - 1) < -eps else g
        out[name] = d
    # uniform precision (finding 165): best objective among uniform configs with memory <= budget
    U = glob.glob(f'{AT}/2609301440_{m}_*_uniform'); met = {'Llama-3.1-8B-Instruct': 'gov_smargin_pp128_s32_chat', 'Qwen2.5-7B-Instruct': 'gov_smargin_pp512_s128_chat'}[m]
    if U:
        rows = list(csv.DictReader(open(f'{U[0]}/archs.csv'))); uv = {}
        for r in rows:
            try:
                x = json.load(open(f"{U[0]}/m_rot/result_{r['idx']}.json")).get(met)
                if isinstance(x, (int, float)): uv[int(r['idx'])] = x
            except (OSError, ValueError): pass
        d = {}
        for b in MODELS[m]['bud']:
            c = [int(r['idx']) for r in rows if f'{b:.3f}' in r['budgets'] and int(r['idx']) in uv]
            R = rd(f"{U[0]}/m_rot/ruler_{min(c, key=lambda k: uv[k])}_len16384_s50/per_example_s0.jsonl") if c else None
            if R: d[b] = (None, R)
        out['uniform precision'] = d
    T = glob.glob(f'{AT}/2610011520_{m}_*_top5_recallbo')                          # recall NLL as the OBJECTIVE (168)
    if T:
        rows = list(csv.DictReader(open(f'{T[0]}/archs.csv'))); d = {}
        for b in MODELS[m]['bud']:
            c = [int(r['idx']) for r in rows if f'{b:.3f}' in r['budgets']]
            if not c: continue
            R = rd(f"{T[0]}/m_rot/ruler_{min(c, key=lambda i: float(rows[i]['gov']))}_len16384_s50/per_example_s0.jsonl")
            if R: d[b] = (None, R)
        out['recall NLL as objective (800)'] = d
    # attention share chosen by benchmark (findings 189/190): per budget the level chosen on RULER seed 1 among the pick
    # and its attention-share shifts (split_pilot_eval.py -> split_choice.json); level 0 = the 50x200 BO pick itself
    S, P = glob.glob(f'{AT}/2610032300_{m}_*_splitpilot'), glob.glob(f'{AT}/2610012330_{m}_*_picks_arms')
    if S and P and os.path.exists(f'{S[0]}/split_choice.json'):
        rows = list(csv.DictReader(open(f'{S[0]}/archs.csv'))); ch = json.load(open(f'{S[0]}/split_choice.json'))['choice']
        p0 = {round(b, 3): f for i, u in json.load(open(f'{P[0]}/picks_map.json')).items() for a, b, f in u}
        d = {}
        for b in MODELS[m]['bud']:
            c = ch.get(f'{b:.3f}')
            if c is None: continue
            r = next((r for r in rows if r['budget'] == f'{b:.3f}' and r['level'] == c['budget_level']), None)
            R = rd(p0.get(round(b, 3))) if c['budget_level'] == '0' else (rd(f"{S[0]}/m_rot/ruler_{r['idx']}_len16384_s50/per_example_s0.jsonl") if r else None)
            if R: d[b] = (None, R)
        out[SPLIT] = d
        # + the proxy choosing WHICH linears move inside each level (within_level_eval.py / within_best_eval.py -> wb_choice.json)
        W = glob.glob(f'{AT}/2610040900_{m}_*_withinbest')
        if W and os.path.exists(f'{W[0]}/wb_choice.json'):
            wr = list(csv.DictReader(open(f'{W[0]}/archs.csv'))); wc = json.load(open(f'{W[0]}/wb_choice.json'))['choice']; d = {}
            for b in MODELS[m]['bud']:
                lvl = wc.get(f'{b:.3f}')
                if lvl is None: continue
                r = next((r for r in wr if r['budget'] == f'{b:.3f}' and r['level'] == lvl), None)
                h = next((r for r in rows if r['budget'] == f'{b:.3f}' and r['level'] == lvl), None)
                f = (f"{W[0]}/m_rot/ruler_{r['idx']}_len16384_s50/per_example_s0.jsonl" if r else
                     f"{S[0]}/m_rot/ruler_{h['idx']}_len16384_s50/per_example_s0.jsonl" if h and lvl != '0' else p0.get(round(b, 3)))
                R = rd(f)
                if R: d[b] = (None, R)
            if len(d) == len(wc): out[WITHIN] = d
        # + the K/V and W/KV share moves on top (finding 195; kv_share_eval.py -> kvshare_choice_<model>.json)
        K, J = glob.glob(f'{AT}/2610041030_{m}_*_kvshare'), f'/home1/leesangjun/cpu_jobs/actquant_twin/kvshare_choice_{m}.json'
        if K and os.path.exists(J):
            kr = list(csv.DictReader(open(f'{K[0]}/archs.csv'))); kc = json.load(open(J))['choice']; d = {}
            for b in MODELS[m]['bud']:
                mv = kc.get(f'{b:.3f}')
                if mv is None: continue
                if mv == 'base': R = out[SPLIT].get(b, (None, None))[1]
                else:
                    r = next((r for r in kr if r['budget'] == f'{b:.3f}' and r['move'] == mv), None)
                    R = rd(f"{K[0]}/m_rot/ruler_{r['idx']}_len16384_s50/per_example_s0.jsonl") if r else None
                if R: d[b] = (None, R)
            if len(d) == len(kc): out[KVS] = d
    return out

SPLIT = 'BO 50x200 + RULER-chosen attn share'
WITHIN = '  same, proxy picks linears in level'
KVS = '  same + K/V, W/KV moves'

for m in MODELS: RUNS[m].update(derived(m))

def deltas(m, arm, base='coarse grid'):
    """per band: list of per-sample paired differences (pts) vs the base pick, one array per budget."""
    out = {}
    for b in MODELS[m]['bud']:
        a, g = nearest(RUNS[m].get(arm, {}), b), nearest(RUNS[m][base], b)
        if a is None or g is None: continue
        ks = sorted(g[1]); out.setdefault(band_of(m, b), []).append(np.array([a[1][k] - g[1][k] for k in ks]) * 100)
    return out

# ───────────── figure 1: RULER vs memory ─────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
for ax, m in zip(axes, MODELS):
    for arm, c, mk, ls in (('uniform precision', '#B03A2E', 'x', ':'), ('coarse grid', '#555555', 's', '--'),
                           ('BO 50x200 + calibrated tie', '#1F4E9E', 'o', '-')):
        d = RUNS[m].get(arm, {}); bs = [b for b in MODELS[m]['bud'] if nearest(d, b)]
        ax.plot(bs, [acc(nearest(d, b)[1]) for b in bs], ls=ls, marker=mk, color=c, label=arm)
    lo, mid = MODELS[m]['edges']
    for x in (lo, mid): ax.axvline(x, color='#cccccc', lw=0.8)
    ax.set_title(f"{MODELS[m]['short']}: RULER@16K vs memory (seed 0)"); ax.set_xlabel('memory budget at 16K tokens (GiB)'); ax.set_ylabel('RULER@16K (%)')
    ax.grid(alpha=0.3); ax.legend(fontsize=8, loc='lower right')
fig.tight_layout(); fig.savefig(f'{FIG}/recent_1_ruler_vs_memory.png', dpi=150); plt.close(fig)

# ───────────── figure 2: per-band absolute RULER of every arm's picks ─────────────
ARMS2 = ['coarse grid', 'fine+coarse grid', 'BO 800 (4/16/64K)', 'BO 800 (16K)', 'BO 800 (16K) + calibrated tie', 'BO 50x200 (all ctx)',
         'BO 50x200 + calibrated tie', 'split sweep', 'recall NLL as objective (800)']
COL = ['#555555', '#2E9E62', '#E67E22', '#D35400', '#1F4E9E', '#8E44AD', '#0B2E6B', '#7F8C8D', '#C0392B']
def level(m, arm, bn, base='coarse grid'):
    """absolute band RULER (mean over the band's budgets that BOTH this arm and the grid measured) + unpaired CI,
    and the paired verdict vs the grid (+1 / -1 / 0) for the symbol."""
    bs = [b for b in MODELS[m]['bud'] if band_of(m, b) == bn and nearest(RUNS[m].get(arm, {}), b) and nearest(RUNS[m][base], b)]
    if not bs: return None
    A = [nearest(RUNS[m][arm], b)[1] for b in bs]; G = [nearest(RUNS[m][base], b)[1] for b in bs]
    mu, lo, hi = boot([np.array([R[k] for k in sorted(R)]) * 100 for R in A])
    _, plo, phi = boot([np.array([a[k] - g[k] for k in sorted(g)]) * 100 for a, g in zip(A, G)])
    return mu, lo, hi, (1 if plo > 0 else (-1 if phi < 0 else 0)), len(bs)
fig, axes = plt.subplots(2, 3, figsize=(15, 8.6))
for r, m in enumerate(MODELS):
    for c, bn in enumerate(BANDS):
        ax = axes[r, c]; g = level(m, 'coarse grid', bn)
        for j, arm in enumerate(ARMS2):
            L = level(m, arm, bn)
            if L is None: continue
            mu, lo, hi, sig, nb = L; y = len(ARMS2) - 1 - j
            ax.errorbar(mu, y, xerr=[[mu - lo], [hi - mu]], fmt='o', color=COL[j], ms=6, capsize=2)
            if arm != 'coarse grid' and sig:
                ax.annotate('\u25B2' if sig > 0 else '\u25BC', (hi, y), xytext=(4, -3), textcoords='offset points',
                            color='#1E8449' if sig > 0 else '#B03A2E', fontsize=9)
        ax.axvline(g[0], color='#555555', lw=0.8, ls='--')
        ax.set_yticks(range(len(ARMS2))); ax.set_yticklabels(ARMS2[::-1] if c == 0 else [], fontsize=8)
        ax.set_title(f"{MODELS[m]['short']} - {bn} band ({g[4]} budgets)", fontsize=9.5); ax.grid(alpha=0.3, axis='x')
        if r == 1: ax.set_xlabel('RULER@16K (%), seed 0')
fig.text(0.5, -0.01, 'points: absolute RULER@16K of each arm\'s picks, averaged over the band\'s budgets (unpaired 95% CI); dashed: coarse-grid level. '
         '\u25B2/\u25BC: the PAIRED test vs the grid picks excludes 0 (better / worse).\nTie margins calibrated on seed 1 '
         '(Llama 2% / 4%, Qwen 6% / 6% for 800 / 50x200 evals).', ha='center', fontsize=8)
fig.tight_layout(); fig.savefig(f'{FIG}/recent_2_band_levels.png', dpi=150, bbox_inches='tight'); plt.close(fig)

# ───────────── figure 0: MAIN RESULT, ALL METHODS (held-out RULER seed 0) ─────────────
OURS = 'BO 50x200 + calibrated tie'
ALL = [('uniform precision', 'baseline'), ('coarse grid', 'baseline'), ('fine+coarse grid', 'baseline'),
       ('split sweep', 'search'), ('BO 800 (4/16/64K)', 'search'), ('BO 800 (16K)', 'search'), ('BO 50x200 (all ctx)', 'search'),
       ('BO 800 (16K) + calibrated tie', 'search + tie'), (OURS, 'search + tie'), ('recall NLL as objective (800)', 'other objective'),
       (SPLIT, 'search + benchmark'), (WITHIN, 'search + benchmark'), (KVS, 'search + benchmark')]
GCOL = {'baseline': '#555555', 'search': '#E67E22', 'search + tie': '#1F4E9E', 'other objective': '#C0392B', 'search + benchmark': '#1E8449'}
def n_evals(m_, arm):
    src = {'coarse grid': f'{AT}/anchor_grid/{m_}_smargin_a100_measured/iter_0.stats',
           'fine+coarse grid': f'{AT}/anchor_grid/{m_}_smargin_fine_plus_coarse_a100/measured/iter_0.stats',
           'BO 800 (4/16/64K)': f'{AT}/pbo/{m_}_ehvi_ctx_a100/iter_16.stats', 'BO 800 (16K)': f'{AT}/pbo/{m_}_ehvi_16k_a100/iter_16.stats',
           'BO 50x200 (all ctx)': last(f'{AT}/pbo/{m_}_ehvi_allctx_strat_a100'), 'split sweep': last(f'{AT}/pbo/{m_}_sweep48_a100')}
    src['BO 800 (16K) + calibrated tie'] = src['BO 800 (16K)']; src[OURS] = src['BO 50x200 (all ctx)']; src[SPLIT] = src[WITHIN] = src[KVS] = src[OURS]
    if arm == 'uniform precision':
        U = glob.glob(f'{AT}/2609301440_{m_}_*_uniform'); return len(list(csv.DictReader(open(f'{U[0]}/archs.csv')))) if U else None
    if arm == 'recall NLL as objective (800)': return 221 + 800
    p_ = src.get(arm); return len(json.load(open(p_))['archive']) if p_ and os.path.exists(p_) else None
fig = plt.figure(figsize=(21, 12)); gs0 = fig.add_gridspec(2, 5, width_ratios=[1.3, 1.05, 1, 1, 1], wspace=0.07, hspace=0.22)  # col 1 = room for the method labels
for r_, m_ in enumerate(MODELS):
    ax = fig.add_subplot(gs0[r_, 0])
    for arm, c, mk, ls, lw, nm in (('uniform precision', '#B03A2E', 'x', ':', 1.2, 'uniform precision'),
                                   ('coarse grid', '#555555', 's', '--', 1.2, 'coarse anchor grid'),
                                   (OURS, '#1F4E9E', 'o', '-', 1.4, 'framework (50x200 BO + calibrated tie)'),
                                   (SPLIT, '#1E8449', 'D', '-', 1.8, '50x200 BO + benchmark-chosen attention share')):
        d = RUNS[m_].get(arm, {}); bs = [b for b in MODELS[m_]['bud'] if nearest(d, b)]
        ax.plot(bs, [acc(nearest(d, b)[1]) for b in bs], ls=ls, lw=lw, marker=mk, color=c, label=nm)
    for arm, _ in ALL:                                      # every other method, thin grey: they overlap the grid / framework
        if arm in ('uniform precision', 'coarse grid', OURS, SPLIT): continue
        d = RUNS[m_].get(arm, {}); bs = [b for b in MODELS[m_]['bud'] if nearest(d, b)]
        if bs: ax.plot(bs, [acc(nearest(d, b)[1]) for b in bs], color='#BBBBBB', lw=0.7, zorder=0)
    ax.plot([], [], color='#BBBBBB', lw=0.7, label='all other stage-2 methods')
    for x in MODELS[m_]['edges']: ax.axvline(x, color='#dddddd', lw=0.8)
    ax.set_ylabel('RULER@16K (%), seed 0'); ax.grid(alpha=0.3); ax.set_title(f"{MODELS[m_]['short']}: RULER vs memory budget", fontsize=10.5)
    ax.set_xlabel('memory budget at 16K (GiB)'); ax.legend(fontsize=7.5, loc='lower right')
    rows = [(a, g) for a, g in ALL if RUNS[m_].get(a)]
    xtra = {SPLIT: ' + 4 RULER/budget', WITHIN: ' + 96 proxy + 4 RULER/budget', KVS: ' + 8 RULER/budget'}
    labels = [f"{a}  [{n_evals(m_, a) or '?'} evals{xtra.get(a, '')}]" for a, g in rows]
    for c, bn in enumerate(BANDS):
        ax = fig.add_subplot(gs0[r_, c + 2]); pts = {}
        for j, (arm, grp) in enumerate(rows):
            L = level(m_, arm, bn)
            if L is not None: pts[arm] = (len(rows) - 1 - j, L, grp)
        xs = [L[0] for a, (y, L, g) in pts.items() if a != 'uniform precision']
        lo_x, hi_x = min(xs) - 2.0, max(xs) + 2.0
        for arm, (y, (mu, lo, hi, sig, nb), grp) in pts.items():
            if arm == 'uniform precision' and mu < lo_x:        # far off-scale: write its level at the left edge
                ax.annotate(f'\u2190 {mu:.1f}', (lo_x, y), xytext=(3, -3), textcoords='offset points', fontsize=8.5, color='#B03A2E'); continue
            big = arm in (OURS, SPLIT)
            ax.errorbar(mu, y, xerr=[[mu - lo], [hi - mu]], fmt='o' if grp != 'baseline' else 's', color=GCOL[grp] if arm != 'uniform precision' else '#B03A2E',
                        ms=8 if big else 5.5, capsize=2, lw=2 if big else 1)
            if arm not in ('coarse grid', 'uniform precision') and sig:
                ax.annotate('\u25B2' if sig > 0 else '\u25BC', (hi, y), xytext=(4, -4), textcoords='offset points',
                            color='#1E8449' if sig > 0 else '#B03A2E', fontsize=9)
        g = level(m_, 'coarse grid', bn)
        if g: ax.axvline(g[0], color='#555555', ls='--', lw=0.8)
        ax.set_xlim(lo_x, hi_x); ax.set_ylim(-0.6, len(rows) - 0.4); ax.set_yticks(range(len(rows))); ax.grid(alpha=0.3, axis='x')
        ax.set_yticklabels(labels[::-1] if c == 0 else [], fontsize=7.5)
        ax.axhspan(len(rows) - 1 - [a for a, _ in rows].index(OURS) - 0.4, len(rows) - 1 - [a for a, _ in rows].index(OURS) + 0.4, color='#1F4E9E', alpha=0.08)
        if SPLIT in [a for a, _ in rows]:
            ax.axhspan(len(rows) - 1 - [a for a, _ in rows].index(SPLIT) - 0.4, len(rows) - 1 - [a for a, _ in rows].index(SPLIT) + 0.4, color='#1E8449', alpha=0.08)
        ax.set_title(f"{bn} band ({g[4] if g else '?'} budgets)", fontsize=9.5)
        if r_ == 1: ax.set_xlabel('RULER@16K (%), seed 0')
fig.suptitle('Main result, all methods (held-out RULER@16K seed 0, 650 prompts per config, mean over the band\'s budgets, unpaired 95% CI; '
             'dashed = coarse-grid level; shaded = the framework).\n\u25B2/\u25BC = paired 95% CI vs the coarse-grid picks excludes 0. '
             'Grey = baselines, orange = stage-2 searches (raw measured-best), blue = with the calibrated tie margin, red = another search objective, '
             'green = attention share chosen by RULER seed 1 (no tie margin).',
             fontsize=10)
fig.subplots_adjust(left=0.04, right=0.99, top=0.91, bottom=0.06); fig.savefig(f'{FIG}/recent_0_main_results.png', dpi=150, bbox_inches='tight'); plt.close(fig)

# ───────────── figure 3: what each signal rewards inside a budget (rotated pools) ─────────────
FE = ['attn W bits', 'MLP W bits', 'K bits', 'V bits', 'K kept', 'V kept']
SIG = [('RULER', None, '#000000'), ('gov objective', 'REF', '#7F8C8D'), ('recall NLL', 'recall_gov_nll_pp512_s16_sl16384', '#C0392B'),
       ('hard recall NLL', 'recall_gov_hard_nll_pp512_s16_sl16384', '#8E44AD')]
REF = {'Llama-3.1-8B-Instruct': 'gov_smargin_pp128_s32_chat', 'Qwen2.5-7B-Instruct': 'gov_smargin_pp512_s128_chat'}
def feats(a):
    w = a['q']['w']
    return [np.mean([np.mean(w[k]) for k in w if 'self_attn' in k]), np.mean([np.mean(w[k]) for k in w if 'mlp' in k]),
            np.mean([x[0] for x in a['q']['k']]), np.mean([x[0] for x in a['q']['v']]), 1 - np.mean(a['p']['k']) / 128, 1 - np.mean(a['p']['v']) / 128]
def windows(mem, tol=0.01):
    o = np.argsort(mem); out, cur = [], [o[0]]
    for a_, b_ in zip(o[:-1], o[1:]):
        if mem[b_] / mem[a_] - 1 > tol: out.append(np.array(cur)); cur = [b_]
        else: cur.append(b_)
    out.append(np.array(cur)); return [w for w in out if len(w) >= 3]
def getv(d, i, k):
    try: v = json.load(open(f'{d}/result_{i}.json')).get(k)
    except (OSError, ValueError): return np.nan
    return float(v) if isinstance(v, (int, float)) else np.nan
POOL = {}
for m in MODELS:
    RP = glob.glob(f'{AT}/*_{m}_*_rotpool')[0]; rows = list(csv.DictReader(open(f'{RP}/archs.csv')))
    F = np.array([feats(json.loads(r['arch_json'])) for r in rows]); mem = np.array([float(r['memory_gib']) for r in rows])
    T = [rd(f'{RP}/m_rot_s1/ruler_{r["idx"]}_len16384_s50/per_example_s1.jsonl') for r in rows]
    tasks = sorted({k[0] for k in T[0]})
    Y = np.array([[100 * np.mean([v for (t, _), v in R.items() if t == tk]) for tk in tasks] for R in T])
    S = {nm: (Y.mean(1) if key is None else -np.log([getv(f'{RP}/m_rot_s1', r['idx'], REF[m] if key == 'REF' else key) for r in rows])) for nm, key, _ in SIG}
    POOL[m] = dict(F=F, mem=mem, Y=Y, tasks=tasks, S=S)
fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), sharey=True)
for ax, m in zip(axes, MODELS):
    P = POOL[m]; ok = np.all([~np.isnan(v) for v in P['S'].values() if np.isnan(v).mean() < 0.2], axis=0)
    W = [w[ok[w]] for w in windows(P['mem'])]; W = [w for w in W if len(w) >= 3]
    dm = lambda x: np.concatenate([x[w] - x[w].mean(0) for w in W]); Fd = dm(P['F']); Fz = Fd / (Fd.std(0) + 1e-12)
    shown = [(nm, c) for nm, key, c in SIG if np.isnan(P['S'][nm]).mean() < 0.2]
    for j, (nm, c) in enumerate(shown):
        yd = dm(P['S'][nm]); coef = np.linalg.lstsq(Fz, (yd - yd.mean()) / yd.std(), rcond=None)[0]
        ax.bar(np.arange(len(FE)) + (j - (len(shown) - 1) / 2) * 0.2, coef, width=0.2, color=c, label=nm)
    ax.axhline(0, color='k', lw=0.8); ax.set_xticks(range(len(FE))); ax.set_xticklabels(FE, fontsize=8)
    ax.set_title(f"{MODELS[m]['short']}: what each signal rewards within a budget\n(rotated pool, {sum(len(w) for w in W)} configs in {len(W)} iso-memory windows)", fontsize=9.5)
    ax.grid(alpha=0.3, axis='y'); ax.legend(fontsize=8)
axes[0].set_ylabel('standardized within-window coefficient\n(+ = more of it is better for the signal)')
fig.tight_layout(); fig.savefig(f'{FIG}/recent_3_proxy_pricing.png', dpi=150); plt.close(fig)

# ───────────── figure 4: proxy pick vs best of the top-5 per band (absolute) + low-band task accuracy ─────────────
fig, axes = plt.subplots(2, 3, figsize=(12, 6.4))
fig_t, ax_t = plt.subplots(figsize=(9, 4.2))
for j, m in enumerate(MODELS):
    C = glob.glob(f'{AT}/2609291900_{m}_*_contenders')[0]; G = json.load(open(f'{AT}/perdoc/{m}/grid.stats'))
    n = len(list(csv.DictReader(open(f'{C}/archs.csv')))); mem = np.array(G['perdoc']['mem'][:n]); prox = np.log(G['perdoc']['stored'][:n])
    A = {(i, s): rd(f'{C}/{sub}/ruler_{i}_len16384_s50/per_example_s{s}.jsonl') for i in range(n) for s, sub in ((0, 'm_rot'), (1, 'm_rot_s1'), (2, 'm_rot_s2'))}
    a = lambda i, s: acc(A[(i, s)])
    boxes = [(b, B[np.argsort(prox[B])]) for b, B in [(b, np.where(np.abs(mem - b) <= 0.005 * b)[0]) for b in MODELS[m]['bud']] if len(B) >= 3]
    for c, bn in enumerate(BANDS):
        bb = [B for b, B in boxes if band_of(m, b) == bn]; ax = axes[j, c]
        pick = np.mean([a(B[0], t) for B in bb for t in range(3)])
        hon = np.mean([a(B[np.argmax([np.mean([a(i, v) for v in range(3) if v != t]) for i in B])], t) for B in bb for t in range(3)])
        ora = np.mean([max(np.mean([a(i, s) for s in range(3)]) for i in B) for B in bb])
        ax.scatter(range(3), [pick, hon, ora], color=['#555555', '#1F4E9E', '#BBBBBB'], s=70, zorder=3)   # points: the axis is not from 0
        for x, v in enumerate([pick, hon, ora]): ax.annotate(f'{v:.1f}', (x, v), ha='center', xytext=(0, 6), textcoords='offset points', fontsize=8)
        lo_ = min(pick, hon, ora); ax.set_ylim(lo_ - 3, max(pick, hon, ora) + 1.5)
        ax.set_xlim(-0.5, 2.5); ax.set_xticks(range(3)); ax.set_xticklabels(['proxy pick', 'best of top-5\n(honest)', 'best of top-5\n(in-sample)'], fontsize=7.5)
        ax.set_title(f"{MODELS[m]['short']} - {bn} band ({len(bb)} budgets)", fontsize=9); ax.grid(alpha=0.3, axis='y')
        if c == 0: ax.set_ylabel('RULER@16K (%), 3 seeds')
    P = POOL[m]; lo = MODELS[m]['edges'][0]; W = [w for w in windows(P['mem']) if P['mem'][w].mean() < lo]
    low = P['Y'][np.concatenate(W)].mean(0)
    ax_t.bar(np.arange(len(P['tasks'])) + (j - 0.5) * 0.35, low, width=0.35, label=f"{MODELS[m]['short']} (low-band pool configs)", color=['#1F4E9E', '#C0392B'][j])
    ax_t.set_xticks(range(len(P['tasks']))); ax_t.set_xticklabels([t.replace('niah_', '').replace('ruler_', '') for t in P['tasks']], rotation=45, fontsize=8)
fig.suptitle('RULER of the proxy\'s top pick vs the best of the top-5 per budget (honest = chosen on two RULER seeds, scored on the third)', fontsize=9.5)
fig.tight_layout(); fig.savefig(f'{FIG}/recent_4_headroom.png', dpi=150); plt.close(fig)
ax_t.set_ylabel('RULER task accuracy (%)'); ax_t.set_title('low band: per-task RULER@16K (rotated pool, seed 1)', fontsize=9.5)
ax_t.legend(fontsize=8); ax_t.grid(alpha=0.3, axis='y')
fig_t.tight_layout(); fig_t.savefig(f'{FIG}/recent_4b_lowband_tasks.png', dpi=150); plt.close(fig_t)

# ───────────── figure 5: objective selection = screening + optimisation check (Qwen) ─────────────
# screening (finding 171: bench_calib --recommend on the rotated Qwen pool, bagged CV regret, RULER pts; label floor ~0.65)
SCREEN = {'gov smargin pp512 (current)': 0.57, 'gov smargin pp512 16K': 0.59, 'nqa smargin pp512': 0.65, 'wt2 margin pp512': 0.64,
          'recall copy probe (16K)': 0.76}   # screened as its JSD variant (the NLL variant lacked full coverage); objective = NLL
m = 'Qwen2.5-7B-Instruct'
def band_levels(picks):                                  # per band: absolute RULER of an objective's picks and of the gov picks (same seed)
    out = {}
    for b, (R, G_) in picks.items():
        if R is None or G_ is None: continue
        ks = sorted(G_); o, g = np.array([R[k] for k in ks]) * 100, np.array([G_[k] for k in ks]) * 100
        out.setdefault(band_of(m, b), []).append((o, g))
    res = {}
    for bn, L in out.items():
        _, plo, phi = boot([o - g for o, g in L])
        res[bn] = dict(x_raw=boot([o for o, _ in L]), gov=boot([g for _, g in L]), raw_sig=(1 if plo > 0 else (-1 if phi < 0 else 0)))
    return res
# 50 x 200 checks (obj_eval200.py -> <objpicks>/obj_eval200.json; seed 1, both pipelines with their calibrated tie margin)
OBJ200 = {'wt2 margin pp512': 'wt2obj200', 'nqa smargin pp512': 'nqaobj200', 'gov smargin pp512 16K': 'gov16kobj200',
          'hard recall (decoys)': 'hardobj200', 'needle mix 8K k1 smargin': 'nmixobj200'}
checks = {}
for nm, tag in OBJ200.items():
    J = glob.glob(f'{AT}/*_{tag}_{m}_*_objpicks/obj_eval200.json')
    if J:
        js = json.load(open(J[0])); L = js['levels']; P_ = js['paired']['vs_gov_final']; PR = js['paired'].get('raw_vs_gov_final', {})
        sg = lambda t: 0 if t is None else (1 if t[1] > 0 else (-1 if t[2] < 0 else 0))
        checks[nm] = (dict((bn, dict(gov=L['gov_final'][bn], x_raw=L['x_raw'][bn], x_final=L['x_final'][bn],
                                     sig=sg(P_[bn]), raw_sig=sg(PR.get(bn)))) for bn in BANDS if bn in L['gov_final']),
                      f"50x200, seed 1, tie {100 * js['eps']:g}%")
# recall NLL objective: only the 800-eval check exists (finding 168; seed 0, raw picks vs the gov BO 16K raw picks)
rec = RUNS[m].get('recall NLL as objective (800)', {}); gov = RUNS[m].get('BO 800 (16K)', {})
checks['recall copy probe (16K)'] = (band_levels({b: (nearest(rec, b)[1] if nearest(rec, b) else None, nearest(gov, b)[1] if nearest(gov, b) else None)
                                                  for b in MODELS[m]['bud']}), '800 evals, seed 0, no tie')
ORDER = ['wt2 margin pp512', 'nqa smargin pp512', 'gov smargin pp512 16K', 'hard recall (decoys)', 'recall copy probe (16K)', 'needle mix 8K k1 smargin']
fig, axes = plt.subplots(1, 3, figsize=(17, 5.4))
for c, bn in enumerate(BANDS):
    ax = axes[c]
    for x, nm in enumerate(ORDER):
        L, note = checks.get(nm, (None, ''))
        if not L or bn not in L:
            ax.annotate('50x200\nrunning', (x, 0.5), xycoords=('data', 'axes fraction'), ha='center', fontsize=7.5, color='#888888'); continue
        d = L[bn]
        for dx, key_, mk, fc, lab_ in ((-0.18, 'gov', 's', '#555555', 'gov objective, final picks'),
                                       (0.0, 'x_raw', 'o', 'none', "this objective's own search pick (no tie)"),
                                       (0.18, 'x_final', 'o', '#C0392B', 'this objective + its calibrated tie margin')):
            if key_ not in d: continue
            mu, lo, hi = d[key_]
            ax.errorbar(x + dx, mu, yerr=[[mu - lo], [hi - mu]], fmt=mk, mfc=fc, color='#555555' if key_ == 'gov' else '#C0392B',
                        capsize=2, ms=6, label=lab_ if (c == 0 and x == 0) else None)
        for sk, pk, dx in (('raw_sig', 'x_raw', 0.0), ('sig', 'x_final', 0.18)):   # paired vs the gov final picks, same seed
            if d.get(sk) and pk in d:
                ax.annotate('\u25B2' if d[sk] > 0 else '\u25BC', (x + dx, d[pk][2]), ha='center', xytext=(0, 3),
                            textcoords='offset points', color='#1E8449' if d[sk] > 0 else '#B03A2E', fontsize=9)
        if c == 0: ax.annotate(note.replace(', ', '\n'), (x, 0.02), xycoords=('data', 'axes fraction'), ha='center', fontsize=6, color='#555555')
    ax.set_xticks(range(len(ORDER))); ax.set_xlim(-0.5, len(ORDER) - 0.5)
    SHORT = {'wt2 margin pp512': 'wt2\nmargin', 'nqa smargin pp512': 'nqa\nsmargin', 'gov smargin pp512 16K': 'gov 16K\nsmargin',
             'hard recall (decoys)': 'hard\nrecall', 'recall copy probe (16K)': 'recall\nNLL', 'needle mix 8K k1 smargin': 'needle 8K\n(pricing pick)'}
    ax.set_xticklabels([f"{SHORT[nm]}\nscreen {SCREEN[nm]:.2f}" if nm in SCREEN else (f"{SHORT[nm]}\nscreen ~recall" if 'recall' in nm else SHORT[nm])
                        for nm in ORDER], fontsize=7.5)
    ax.set_title(f'{bn} band', fontsize=10); ax.grid(alpha=0.3, axis='y')
    if c == 0: ax.set_ylabel('RULER@16K (%) of the final picks (95% CI)')
fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.04))
fig.suptitle('Qwen2.5-7B search-objective check (findings 175-179): four objectives tied with the gov objective in screening, each drove its own '
             '50 x 200 stage 2.\nTheir own picks lose (wt2, hard recall) or tie (nqa, gov 16K); with the automatic tie margin all four fall back to '
             'the gov picks -> Qwen keeps the gov objective.\n\u25B2/\u25BC = paired test vs the gov final picks on the same seed excludes 0 '
             '(gov 16K mid-band hint did not hold on held-out seed 0: -0.28 / -0.46 / -0.74*)', fontsize=9)
fig.tight_layout(); fig.savefig(f'{FIG}/recent_5_objective_selection.png', dpi=150, bbox_inches='tight'); plt.close(fig)
# ───────────── figure 6: GP vs RBF as the stage-2 BO surrogate (finding 176; cpu_jobs/actquant_twin/gp_vs_rbf.py output) ─────────────
GR = '/home1/leesangjun/out/actquant/cpu/gp_vs_rbf_1055041.out'
if os.path.exists(GR):
    runs, cur, R = {}, None, None
    for line in open(GR):
        if line.startswith('==='):
            mm, dd = line[4:].split(' | '); cur = f"{MODELS[mm.strip()]['short']}, {'wt2' if 'wt2' in dd else 'gov'} objective"; runs[cur] = {}
        elif 'train <= round' in line: R = int(line.split('round')[1].split('(')[0])
        elif 'predict 456,705' in line: pt = (float(line.split('GP (mean+sd)')[1].split('s')[0]), float(line.split('RBF (mean only)')[1].split('s')[0]))
        elif cur and ('in-box tau' in line) and ('GP (' in line or 'RBF cubic+linear (all)' in line):
            nm = 'GP' if 'GP (' in line else 'RBF'
            runs[cur].setdefault(nm, {})[R] = dict(tau=float(line.split('in-box tau')[1].split()[0]), rmse=float(line.split('RMSE')[1].split()[0]))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), gridspec_kw=dict(width_ratios=[1.3, 1.3, 0.7]))
    cols = ['#C0392B', '#1F4E9E', '#2E9E62']
    for j, (run, d) in enumerate(runs.items()):
        for nm, ls, mk in (('GP', '-', 'o'), ('RBF', '--', 's')):
            Rs = sorted(d[nm]); axes[0].plot(Rs, [d[nm][r]['tau'] for r in Rs], ls=ls, marker=mk, color=cols[j], label=f'{run} - {nm}')
            axes[1].plot(Rs, [d[nm][r]['rmse'] for r in Rs], ls=ls, marker=mk, color=cols[j], label=f'{run} - {nm}')
    axes[0].set_ylabel('in-box Kendall tau (ranking within a budget box)'); axes[1].set_ylabel('RMSE of log proxy')
    for ax in axes[:2]:
        ax.set_xlabel('trained on rounds <= R, tested on the next 20 rounds'); ax.grid(alpha=0.3)
    axes[1].legend(fontsize=7, ncol=1, loc='upper right')
    axes[2].bar(['GP\n(mean + sd)', 'RBF\n(mean only)'], list(pt), color=['#555555', '#BBBBBB'])
    for x, v in enumerate(pt): axes[2].annotate(f'{v:.0f} s', (x, v), ha='center', xytext=(0, 3), textcoords='offset points', fontsize=9)
    axes[2].set_ylabel('seconds per round to score all 456,705 pairs'); axes[2].grid(alpha=0.3, axis='y')
    fig.suptitle('Stage-2 surrogate (finding 176): GP ranks as well or better (10/12) and gives the uncertainty EHVI needs; RBF saves ~55 s/round -> keep GP', fontsize=9.5)
    fig.tight_layout(); fig.savefig(f'{FIG}/recent_6_gp_vs_rbf.png', dpi=150); plt.close(fig)

# ───────────── figure 7: search throughput (multi-node pool) and the stall fixes ─────────────
AWQLOG = '/home1/leesangjun/out/actquant/awq_table'
RUNLOGS = {'hard recall (A100)': ('ehvi_recallhard16k_a100', [1052195, 1053959]), 'nqa (RTX 6000 Ada)': ('ehvi_nqasm16k_ada', [1053394, 1053960, 1054673]),
           'gov 16K (L40S)': ('ehvi_gov16k16k_ada', [1053395, 1053961])}
fig, axes = plt.subplots(1, 2, figsize=(15, 4.6), gridspec_kw=dict(width_ratios=[2.2, 0.8]))
cols = {'hard recall (A100)': '#8E44AD', 'nqa (RTX 6000 Ada)': '#E67E22', 'gov 16K (L40S)': '#1F4E9E'}
for nm, (tag, jobs) in RUNLOGS.items():
    t, first_new = {}, None
    for k, jid in enumerate(jobs):
        f = f'{AWQLOG}/{jid}.out'
        if not os.path.exists(f): continue
        for line in open(f, errors='ignore'):
            mm_ = re.match(r'\[ehvi\] round (\d+): .*\((\d+)s', line)
            if mm_:
                t[int(mm_.group(1))] = int(mm_.group(2))
                if k == 1 and first_new is None: first_new = int(mm_.group(1))
    rs = sorted(t); axes[0].plot(rs, [t[r] for r in rs], '.-', ms=3, lw=0.8, color=cols[nm], label=nm)
    if first_new: axes[0].axvline(first_new, color=cols[nm], ls=':', lw=1)
axes[0].set_yscale('log'); axes[0].set_xlabel('BO round (50 evaluations each)'); axes[0].set_ylabel('seconds per round (log)')
axes[0].grid(alpha=0.3, which='both'); axes[0].legend(fontsize=8, loc='upper left')
axes[0].set_title('dotted: restart with work units <= 2 configs + helper GPUs on other nodes (file queue).\n'
                  'Spikes: first refit after a restart, node out of RAM (gov 16K), uncapped GP refit (nqa) -- all fixed', fontsize=8.5)
PM = f'{AWQLOG}/1054667.out'
if os.path.exists(PM):
    v = {}
    for line in open(PM):
        mm_ = re.match(r'\[(old|new)\] master ([0-9.]+) GB -> pinned shmem ([0-9.]+) GB', line)
        if mm_: v[mm_.group(1)] = (float(mm_.group(2)), float(mm_.group(3)))
    if v:
        axes[1].bar(['FP16 weights\n(master copy)', 'pinned RAM,\nper tensor (old)', 'pinned RAM,\npacked (new)'],
                    [v['old'][0], v['old'][1], v['new'][1]], color=['#BBBBBB', '#B03A2E', '#1E8449'])
        for x, y in enumerate([v['old'][0], v['old'][1], v['new'][1]]):
            axes[1].annotate(f'{y:.1f} GB', (x, y), ha='center', xytext=(0, 3), textcoords='offset points', fontsize=9)
        axes[1].set_ylabel('GB per worker (Qwen2.5-7B)'); axes[1].grid(alpha=0.3, axis='y')
        axes[1].set_title('host RAM per worker: the allocator rounds each pinned\ntensor to a power of two; packing into 1 GB blocks fixes it', fontsize=8.5)
fig.tight_layout(); fig.savefig(f'{FIG}/recent_7_search_throughput.png', dpi=150); plt.close(fig)
# ───────────── figure 8: calibration seed vs held-out seed (gov16k, finding 178) + seed-to-seed reliability (158) ─────────────
m = 'Qwen2.5-7B-Instruct'
J = glob.glob(f'{AT}/*_gov16kobj200_{m}_*_objpicks/obj_eval200.json'); N0 = glob.glob(f'{AT}/2610021300_gov16kraw_{m}_*_s0picks')
if J and N0:
    L1 = json.load(open(J[0]))['levels']
    gfin = RUNS[m].get('BO 50x200 + calibrated tie', {}); lv = {}
    for r in csv.DictReader(open(f'{N0[0]}/archs.csv')):
        b = float(r['budgets']); X = rd(f"{N0[0]}/m_rot/ruler_{r['idx']}_len16384_s50/per_example_s0.jsonl"); g = nearest(gfin, b)
        if X is None or g is None: continue
        ks = sorted(g[1]); lv.setdefault(band_of(m, b), []).append((np.array([X[k] for k in ks]) * 100, np.array([g[1][k] for k in ks]) * 100))
    L0 = {bn: dict(x_raw=boot([o for o, _ in v]), gov_final=boot([g for _, g in v]), sig=(lambda t: 1 if t[1] > 0 else (-1 if t[2] < 0 else 0))(boot([o - g for o, g in v])))
          for bn, v in lv.items()}
    print('fig 8 seed-0 levels:', {bn: (round(d['x_raw'][0], 1), round(d['gov_final'][0], 1)) for bn, d in L0.items()})
    P1 = json.load(open(J[0]))['paired'].get('raw_vs_gov_final', {})
    fig = plt.figure(figsize=(16, 6.2)); gs_ = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 1.25])
    for r_, (seed, lab) in enumerate(((1, 'seed 1 = calibration seed (used to choose)'), (0, 'seed 0 = held-out seed (used to judge)'))):
        for c, bn in enumerate(BANDS):
            ax = fig.add_subplot(gs_[r_, c])
            if seed == 1:
                g, x = L1['gov_final'].get(bn), L1['x_raw'].get(bn)
                sig = (lambda t: 0 if t is None else (1 if t[1] > 0 else (-1 if t[2] < 0 else 0)))(P1.get(bn))
            else:
                d = L0.get(bn, {}); g, x, sig = d.get('gov_final'), d.get('x_raw'), d.get('sig', 0)
            if g is None or x is None: continue
            for xx, (mu, lo, hi), col, mk, nm in ((0, g, '#555555', 's', 'gov objective, final picks'), (1, x, '#C0392B', 'o', "gov 16K objective's own search picks")):
                ax.errorbar(xx, mu, yerr=[[mu - lo], [hi - mu]], fmt=mk, color=col, ms=7, capsize=3, label=nm if (r_ == 0 and c == 0) else None)
                ax.annotate(f'{mu:.1f}', (xx, mu), xytext=(8, -3), textcoords='offset points', fontsize=8)
            if sig:
                ax.annotate('\u25B2' if sig > 0 else '\u25BC', (1, x[2]), ha='center', xytext=(0, 3), textcoords='offset points',
                            color='#1E8449' if sig > 0 else '#B03A2E', fontsize=10)
            ax.set_xlim(-0.6, 1.8); ax.set_xticks([]); ax.grid(alpha=0.3, axis='y')
            ax.set_title(f'{bn} band' + ('' if r_ else ''), fontsize=9)
            if c == 0: ax.set_ylabel(f'{lab}\nRULER@16K (%)', fontsize=8.5)
    fig.legend(*fig.axes[0].get_legend_handles_labels(), loc='lower center', ncol=2, fontsize=8.5, bbox_to_anchor=(0.36, -0.02))
    # seed-to-seed reliability of in-box differences among the per-budget top-5 (finding 158, contenders, seeds 0/1/2)
    REL = {'Llama-3.1-8B': (0.86, 0.77, 0.54), 'Qwen2.5-7B': (0.83, 0.49, 0.04)}
    ax = fig.add_subplot(gs_[:, 3])
    for j, (nm, v) in enumerate(REL.items()):
        ax.bar(np.arange(3) + (j - 0.5) * 0.38, v, width=0.38, color=['#1F4E9E', '#C0392B'][j], label=nm)
        for xx, y in enumerate(v): ax.annotate(f'{y:.2f}', (xx + (j - 0.5) * 0.38, y), ha='center', xytext=(0, 2), textcoords='offset points', fontsize=8)
    ax.set_xticks(range(3)); ax.set_xticklabels(['low', 'mid', 'high']); ax.set_ylim(0, 1.05); ax.grid(alpha=0.3, axis='y'); ax.legend(fontsize=8)
    ax.set_title('how much of the RULER difference between a budget\'s\ntop-5 configs repeats on another seed (finding 158)', fontsize=8.5)
    ax.set_ylabel('seed-to-seed reliability (1 = fully repeatable)')
    fig.suptitle('Seeds 0 and 1 share no RULER prompt (13 tasks x 50 each). Choosing on one seed and judging on the other exposes luck: gov 16K\'s mid-band '
                 'gain on the calibration seed\nreverses on the held-out seed (finding 178).  \u25B2/\u25BC = paired test vs the gov final picks excludes 0',
                 fontsize=9.5)
    fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(f'{FIG}/recent_8_seed_check.png', dpi=150, bbox_inches='tight'); plt.close(fig)
# ───────────── figure 9: benchmark selection among a few structured candidates (finding 193; select_regret.py json) ─────────────
SR = f'{AT}/select_regret.json'
if os.path.exists(SR):
    J = json.load(open(SR))
    RULES = [('pick', 'no benchmark selection (BO pick)', '#555555'), ('band', 'one level per band', '#7F8C8D'),
             ('smooth', 'pooled with neighbouring budgets', '#7F8C8D'), ('signed', 'argmax, signed-margin label', '#7F8C8D'),
             ('soft', 'argmax, soft logit label', '#7F8C8D'), ('acc', 'argmax seed-1 accuracy per budget', '#1E8449'),
             ('oracle', 'seed-0 argmax (optimistic ceiling)', '#B03A2E')]
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.4))
    for r_, m_ in enumerate(MODELS):
        for c, bn in enumerate(BANDS):
            ax = axes[r_, c]; xs = []
            for j, (k, nm, col) in enumerate(RULES):
                e = J.get(m_, {}).get(k, {}).get(bn)
                if not e: continue
                y = len(RULES) - 1 - j; xs += [e['lo'], e['hi']]
                ax.errorbar(e['level'], y, xerr=[[e['level'] - e['lo']], [e['hi'] - e['level']]], fmt='D' if k == 'acc' else 'o',
                            color=col, ms=7 if k in ('acc', 'oracle') else 5, capsize=2)
                if k not in ('acc', 'oracle') and e['sig']:
                    ax.annotate('▲' if e['sig'] > 0 else '▼', (e['hi'], y), xytext=(4, -4), textcoords='offset points',
                                color='#1E8449' if e['sig'] > 0 else '#B03A2E', fontsize=9)
            a = J.get(m_, {}).get('acc', {}).get(bn)
            if a: ax.axvline(a['level'], color='#1E8449', ls='--', lw=0.8)
            ax.set_yticks(range(len(RULES))); ax.set_yticklabels([nm for _, nm, _ in RULES][::-1] if c == 0 else [], fontsize=8)
            ax.grid(alpha=0.3, axis='x'); ax.set_title(f"{MODELS[m_]['short']}: {bn} band ({a['n'] if a else '?'} budgets)", fontsize=9.5)
            if r_ == 1: ax.set_xlabel('held-out RULER@16K seed 0 (%) of the chosen configs')
    fig.suptitle('Choosing among a FEW structured candidates per budget (the pick + its attention-share shifts) on ONE seed: '
                 'held-out level of each selection rule\n(each rule sees seed 1 only; seed-0 noise is independent of the choice, so these '
                 'levels are unbiased). ▲/▼ = paired 95% CI vs the per-budget argmax excludes 0.', fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(f'{FIG}/recent_9_selection_rules.png', dpi=150, bbox_inches='tight'); plt.close(fig)
# ───────────── figure 10: final stage 2 -- candidate sets for the one-seed benchmark choice (findings 190/199; all A100) ─────────────
SC = f'{AT}/stage2_candidates_m_rot_s1_a100_m_rot_a100.json'
if os.path.exists(SC):
    J = json.load(open(SC))
    ROWS = [('coarse grid', 'coarse anchor grid', '#555555'), ('pick', 'BO 50x200 pick (no benchmark choice)', '#1F4E9E'),
            ('hand', 'pick + rule-built attention shifts', '#7F8C8D'), ('curveK', 'group-front curve v1, K=3', '#A9CCE3'),
            ('curveKv2', 'group-front curve v2, K=3 (final)', '#1E8449'), ('hand+v2', 'union of both', '#7DCEA0'),
            ('gf3 proxy', 'full product, objective alone (203)', '#F5B041'), ('gf3 proxy ho', 'full product, objective on held-out docs (204)', '#F8C471'),
            ('gf3 calib ho', 'full product, calibrated, labels at pick KV (204)', '#E59866'),
            ('gf3 calib design', 'full product, calibrated + design labels (205)', '#CA6F1E'),
            ('gf3 proxy|calib design', '  + one RULER seed: objective vs calibrated (205)', '#A04000')]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.4))
    for r_, m_ in enumerate(MODELS):
        for c, bn in enumerate(BANDS):
            ax = axes[r_, c]; g = J.get(m_, {}).get('coarse grid', {}).get(bn, {}).get('grid')
            for j, (k, nm, col) in enumerate(ROWS):
                y = len(ROWS) - 1 - j
                if k == 'coarse grid':
                    if g: ax.plot(g['level'], y, 's', color=col, ms=6)
                    continue
                e = J.get(m_, {}).get(k, {}).get(bn, {}).get('grid')
                if k == 'pick':                                   # the pick's own level = level minus its paired gain over the grid
                    e0 = J.get(m_, {}).get('hand', {}).get(bn, {})
                    if e0.get('grid') and e0.get('pick'):
                        lvl = e0['grid']['level'] - e0['pick']['paired']
                        ax.plot(lvl, y, 'o', color=col, ms=6)
                    continue
                if not e: continue
                ax.errorbar(e['level'], y, xerr=[[e['level'] - e['lo']], [e['hi'] - e['level']]], fmt='D' if k == 'curveKv2' else 'o',
                            color=col, ms=7 if k == 'curveKv2' else 5, capsize=2)
                if e['plo'] > 0 or e['phi'] < 0:
                    ax.annotate('▲' if e['plo'] > 0 else '▼', (e['hi'], y), xytext=(4, -4), textcoords='offset points',
                                color='#1E8449' if e['plo'] > 0 else '#B03A2E', fontsize=9)
            if g: ax.axvline(g['level'], color='#555555', ls='--', lw=0.8)
            ax.set_yticks(range(len(ROWS))); ax.set_yticklabels([nm for _, nm, _ in ROWS][::-1] if c == 0 else [], fontsize=8)
            ax.grid(alpha=0.3, axis='x'); ax.set_title(f"{MODELS[m_]['short']}: {bn} band", fontsize=9.5)
            if r_ == 1: ax.set_xlabel('held-out RULER@16K seed 0 (%), A100')
    fig.suptitle('Final stage 2: one RULER seed chooses, per budget, among a few candidates (selection seed 1, held-out seed 0, all on A100).\n'
                 'Green diamond = group-front curve v2 (attention-W / MLP-W fronts, K=3 points, no hand rule). '
                 '▲/▼ = paired 95% CI vs the coarse grid excludes 0; dashed = grid level.', fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig(f'{FIG}/recent_10_stage2_final.png', dpi=150, bbox_inches='tight'); plt.close(fig)
# ───────────── figures 11-16: the 10-06 deck (findings 187-202); absolute values only, all A100 unless noted ─────────────
# labelled set = every stage-2 candidate with RULER@16K on both seeds on A100 + the stage-2 objective re-measured with
# the SEARCH protocol (cpu_jobs/actquant_twin/labset.py) -> one consistent source for figures 11 and 13
TW = '/home1/leesangjun/cpu_jobs/actquant_twin'
sys.path.insert(0, TW)
try:
    import labset as _ls
    LAB = {m_: _ls.labelled(m_) for m_ in MODELS}
except Exception as e:                                      # noqa: BLE001 -- the deck figures are optional
    print('[viz] labelled set unavailable:', e); LAB = {}
os.chdir(REPO)                                              # labset chdirs into the repo (or /NAS); keep relative paths valid
LEVELS = [('a-0.5', 'attention -0.5 b (MLP +)', '#B03A2E'), ('pick', 'BO 50x200 pick', '#1F4E9E'),
          ('a+0.5', 'attention +0.5 b (MLP -)', '#A9DFBF'), ('a+1', 'attention +1 b', '#52BE80'), ('a=4', 'attention = 4 b', '#1E8449')]
# figure 11: the attention / MLP share -- RULER (held-out seed 0) and the stage-2 objective of the same configs
if LAB:
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex='col')
    for c, m_ in enumerate(MODELS):
        rows_ = LAB[m_]; S = glob.glob(f'{AT}/2610032300_{m_}_*_splitpilot')[0]
        ch = json.load(open(f'{S}/split_choice.json'))['choice']
        for k, nm, col in LEVELS:
            pts = sorted((float(r['b']), acc(r['s0']), r['proxy']) for r in rows_ if r['kind'] == k)
            if not pts: continue
            b_, a_, p_ = zip(*pts)
            axes[0, c].plot(b_, a_, '-o', color=col, ms=4, lw=1.4 if k == 'pick' else 1.0, label=nm)
            axes[1, c].plot(b_, p_, '-o', color=col, ms=4, lw=1.4 if k == 'pick' else 1.0, label=nm)
        for b, cc in ch.items():                              # level chosen on seed 1 (190), ringed on the seed-0 curve
            k = 'pick' if cc['budget_level'] == '0' else cc['budget_level']
            r = next((r for r in rows_ if r['kind'] == k and r['b'] == b), None)
            if r: axes[0, c].plot(float(b), acc(r['s0']), 'o', mfc='none', mec='k', ms=11, mew=1.3)
        axes[0, c].set_title(f"{MODELS[m_]['short']}: RULER@16K, held-out seed 0 (ring = level chosen on seed 1)", fontsize=9.5)
        axes[1, c].set_title(f"{MODELS[m_]['short']}: stage-2 objective of the same configs (lower = better)", fontsize=9.5)
        axes[1, c].set_yscale('log'); axes[1, c].set_xlabel('memory budget (GiB at 16K tokens)')
        for a in axes[:, c]: a.grid(alpha=0.3); [a.axvline(e, color='#999999', ls=':', lw=0.8) for e in MODELS[m_]['edges']]
    axes[0, 0].set_ylabel('RULER@16K (%)'); axes[1, 0].set_ylabel('objective (log scale)')
    axes[0, 0].legend(fontsize=8, loc='lower right')
    fig.suptitle('Moving weight bits between attention and MLP at equal memory (KV unchanged): RULER rewards attention bits where '
                 'the objective calls them worse.\nDotted = band edges (low | mid | high).', fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(f'{FIG}/recent_11_attention_share.png', dpi=150, bbox_inches='tight'); plt.close(fig)
# figure 12: K/V and W/KV moves on top of the chosen attention share (finding 195; RULER seed 1, Ada -- where they ran)
MOVES = [('v->k', 'V -1 b, K +1 b', '#AF7AC5'), ('k->v', 'K -1 b, V +1 b', '#5DADE2'), ('kv->w', 'KV -1 b, W +', '#F5B041'),
         ('w->kv', 'W -, KV +1 b', '#E74C3C')]
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
for c, m_ in enumerate(MODELS):
    K = glob.glob(f'{AT}/2610041030_{m_}_*_kvshare'); S = glob.glob(f'{AT}/2610032300_{m_}_*_splitpilot'); P = glob.glob(f'{AT}/2610012330_{m_}_*_picks_arms')
    if not (K and S and P): continue
    kr = list(csv.DictReader(open(f'{K[0]}/archs.csv'))); sr = list(csv.DictReader(open(f'{S[0]}/archs.csv')))
    pi = {f'{b:.3f}': i for i, u in json.load(open(f'{P[0]}/picks_map.json')).items() for a, b, f in u}
    ax = axes[c]; done = set()
    for r in kr:
        b = r['budget']
        if b not in done:
            if r['base_level'] == '0': f = f"{P[0]}/m_rot_s1/ruler_{pi[b]}_len16384_s50/per_example_s1.jsonl"
            else: f = f"{S[0]}/m_rot_s1/ruler_{next(x['idx'] for x in sr if x['budget'] == b and x['level'] == r['base_level'])}_len16384_s50/per_example_s1.jsonl"
            R = rd(f)
            if R: ax.plot(float(b), acc(R), 's', color='k', ms=7, label='base (chosen attention share)' if not done else None); done.add(b)
        R = rd(f"{K[0]}/m_rot_s1/ruler_{r['idx']}_len16384_s50/per_example_s1.jsonl")
        j = [k for k, _, _ in MOVES].index(r['move'])
        if R: ax.plot(float(b) + (j - 1.5) * 0.012, acc(R), 'o', color=MOVES[j][2], ms=5, label=MOVES[j][1] if r['move'] not in [l.get_label() for l in ax.lines] else None)
    hs, ls_ = ax.get_legend_handles_labels(); seen_ = {}
    for h, l in zip(hs, ls_): seen_.setdefault(l, h)
    ax.legend(seen_.values(), seen_.keys(), fontsize=8, loc='lower right'); ax.grid(alpha=0.3)
    ax.set_title(f"{MODELS[m_]['short']}: one quantum along K/V and W/KV, RULER@16K seed 1 (Ada)", fontsize=9.5)
    ax.set_xlabel('memory budget (GiB at 16K tokens)'); ax.set_ylabel('RULER@16K (%)' if c == 0 else '')
fig.suptitle('The other cross-group splits are priced right by the objective: K/V and W/KV moves are neutral or worse '
             '(moves offset horizontally for readability)', fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(f'{FIG}/recent_12_kv_moves.png', dpi=150, bbox_inches='tight'); plt.close(fig)
# figure 13: the fronts-composed config at the pick's own split vs the BO pick (finding 199)
if LAB:
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.6), sharex='col')
    for c, m_ in enumerate(MODELS):
        rows_ = LAB[m_]
        for k, nm, col in (('pick', 'BO 50x200 pick (min over ~10^4 evaluations)', '#1F4E9E'),
                           ('curve_at_pick', 'composed from the attention-W / MLP-W fronts, same split', '#1E8449')):
            pts = sorted((float(r['b']), acc(r['s0']), acc(r['s1']), r['proxy']) for r in rows_ if r['kind'] == k)
            if not pts: continue
            b_, a0, a1, p_ = zip(*pts)
            axes[0, c].plot(b_, a0, '-o', color=col, ms=5, label=nm + ', seed 0')
            axes[0, c].plot(b_, a1, ':o', color=col, ms=4, mfc='none', label=nm + ', seed 1')
            axes[1, c].plot(b_, p_, '-o', color=col, ms=5, label=nm)
        axes[0, c].set_title(f"{MODELS[m_]['short']}: RULER@16K", fontsize=9.5); axes[1, c].set_title(f"{MODELS[m_]['short']}: stage-2 objective (lower = better)", fontsize=9.5)
        axes[1, c].set_yscale('log'); axes[1, c].set_xlabel('memory budget (GiB at 16K tokens)')
        for a in axes[:, c]: a.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=7.5, loc='lower right'); axes[0, 0].set_ylabel('RULER@16K (%)'); axes[1, 0].set_ylabel('objective (log scale)')
    fig.suptitle('Split (group) stage-1 search, half the combined iterations per group: the composition at the pick\'s own '
                 'attention/MLP split vs the BO pick (budgets where the two differ)', fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(f'{FIG}/recent_13_front_composition.png', dpi=150, bbox_inches='tight'); plt.close(fig)
# figure 14: transfer of the RULER@16K choice to other benchmarks / a longer context (findings 196-198)
TRS = [('RULER@16K seed 0', None), ('RULER@32K seed 0', 'transfer_ruler32k.json'), ('LongBench (8 datasets)', 'transfer_longbench.json'),
       ('HELMET@16K', 'transfer_helmet.json')]
ARMS = [('grid', 'coarse grid', '#555555', 's'), ('pick', 'BO 50x200 pick', '#1F4E9E', 'o'), ('chosen', 'attention share chosen on RULER@16K s1', '#1E8449', 'D')]
fig, axes = plt.subplots(2, 4, figsize=(17, 7.4))
for r_, m_ in enumerate(MODELS):
    S = glob.glob(f'{AT}/2610032300_{m_}_*_splitpilot')[0]; sr = list(csv.DictReader(open(f'{S}/archs.csv')))
    ch = json.load(open(f'{S}/split_choice.json'))['choice']
    P = glob.glob(f'{AT}/2610012330_{m_}_*_picks_arms')[0]; Pg = glob.glob(f'{AT}/2609301030_{m_}_*_picks_arms')[0]
    pi = {f'{b:.3f}': i for i, u in json.load(open(f'{P}/picks_map.json')).items() for a, b, f in u}
    gi = {f'{b:.3f}': i for i, u in json.load(open(f'{Pg}/picks_map.json')).items() for a, b, f in u if a == 'coarse grid'}
    r16 = {}
    for b, cc in ch.items():
        if cc['budget_level'] == '0': continue
        ci = next(x['idx'] for x in sr if x['budget'] == b and x['level'] == cc['budget_level'])
        V = {a: rd(f"{d}/m_rot_a100/ruler_{i}_len16384_s50/per_example_s0.jsonl") for a, d, i in (('grid', Pg, gi.get(b)), ('pick', P, pi[b]), ('chosen', S, ci))}
        r16[b] = {a: acc(v) for a, v in V.items() if v}
    for c, (nm, jf) in enumerate(TRS):
        ax = axes[r_, c]; D = r16 if jf is None else (json.load(open(f'{TW}/{jf}')).get(m_, {}) if os.path.exists(f'{TW}/{jf}') else {})
        for a, lab, col, mk in ARMS:
            pts = sorted((float(b), v[a]) for b, v in D.items() if a in v)
            if pts: ax.plot(*zip(*pts), '-' + mk, color=col, ms=5, lw=1.2, label=lab)
        ax.grid(alpha=0.3); ax.set_title(f"{MODELS[m_]['short']}: {nm}", fontsize=9.5)
        [ax.axvline(e, color='#999999', ls=':', lw=0.8) for e in MODELS[m_]['edges']]
        if r_ == 1: ax.set_xlabel('memory budget (GiB at 16K tokens)')
        if c == 0: ax.set_ylabel('score (%)')
axes[0, 0].legend(fontsize=8, loc='lower right')
fig.suptitle('Does the benchmark-chosen attention share transfer? Absolute scores at every budget where the method left the pick '
             '(RULER@32K: grid not run). Dotted = band edges.', fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(f'{FIG}/recent_14_transfer.png', dpi=150, bbox_inches='tight'); plt.close(fig)
# figure 15: how many benchmark labels the proxy correction needs (finding 202; calib_size.py -> calib_size.json)
CSJ = f'{TW}/calib_size.json'
if os.path.exists(CSJ):
    J = json.load(open(CSJ))
    fig, axes = plt.subplots(2, 3, figsize=(14, 6.6))
    for r_, m_ in enumerate(MODELS):
        d = J.get(m_, {}); ks = sorted(d, key=int)
        for c, bn in enumerate(BANDS):
            ax = axes[r_, c]; pts = [(d[k]['runs'], d[k][bn]['level']) for k in ks if bn in d[k]]
            if not pts: continue
            ax.plot(*zip(*pts), '-D', color='#1E8449', ms=6, label='calibrated proxy: chosen configs')
            g = np.mean([d[k][bn]['grid'] for k in ks if bn in d[k]])
            ax.axhline(g, color='#555555', ls='--', lw=1, label='coarse grid')
            ax.plot(pts[0][0], pts[0][1], 'o', color='#1F4E9E', ms=8, label='0 labels = proxy alone')
            ax.grid(alpha=0.3); ax.set_xlim(-5, max(x for x, _ in pts) + 5)
            ax.set_title(f"{MODELS[m_]['short']}: {bn} band", fontsize=9.5)
            if r_ == 1 and c == 1: ax.set_xlabel('RULER runs used for calibration (seed 1 of every candidate at k labelled budgets; k = 0, 1, 2, 3, 5, all)')
            if c == 0: ax.set_ylabel('held-out RULER@16K seed 0 (%)')
    axes[0, 0].legend(fontsize=8)
    fig.suptitle('Calibration size: B(x) = linear(log objective, log memory) + GP residual, fitted on k labelled budgets, '
                 'chooses at EVERY budget; judged on held-out seed 0', fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(f'{FIG}/recent_15_calibration_size.png', dpi=150, bbox_inches='tight'); plt.close(fig)
# figure 16: the stage-2 design (diagram)
fig, ax = plt.subplots(figsize=(14, 4.4)); ax.set_xlim(0, 14); ax.set_ylim(0, 4.4); ax.axis('off')
def box(x, y, w, h, t, fc):
    ax.add_patch(matplotlib.patches.FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.05', fc=fc, ec='#333333', lw=1))
    ax.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=8.6, wrap=True)
def arrow(x0, y0, x1, y1): ax.annotate('', (x1, y1), (x0, y0), arrowprops=dict(arrowstyle='->', lw=1.3, color='#333333'))
for i, t in enumerate(['attention-W front\n(proxy search, half the\ncombined iterations)', 'MLP-W front\n(same)', 'KV front\n(K/V bits, ThinK keep;\nrotation, sink 8)']):
    box(0.2, 3.0 - i * 1.35, 2.6, 1.0, t, '#D6EAF8')
ax.text(1.5, 4.25, 'Stage 1: one front per module group', ha='center', fontsize=9.5, weight='bold')
box(3.6, 1.4, 2.8, 1.6, 'Stage 2: proxy over the FULL\nproduct per budget\n(KV level x attention level;\nMLP fills the rest of W memory)\nscored on HELD-OUT documents', '#D5F5E3')
box(7.2, 2.5, 2.8, 1.3, 'Calibration (once per model /\ncontext length): 10-30 RULER runs\nchosen by DESIGN (plausible set,\nmax uncertainty); B(x) = proxy + GP', '#FCF3CF')
box(7.2, 0.5, 2.8, 1.3, 'Selection: ANY memory budget:\nbest predicted benchmark score\n(optional: 1 RULER seed between\nproxy-best and calibrated-best)', '#FADBD8')
box(10.8, 1.4, 3.0, 1.6, 'Validation: held-out seed vs\ncoarse grid per band;\nRULER@32K, LongBench, HELMET;\n64K / 128K next', '#EAEDED')
for i in range(3): arrow(2.85, 3.5 - i * 1.35, 3.55, 2.2)
arrow(6.45, 2.4, 7.15, 3.1); arrow(6.45, 2.0, 7.15, 1.2); arrow(8.6, 2.45, 8.6, 1.85); arrow(10.05, 1.2, 10.75, 2.0)
fig.savefig(f'{FIG}/recent_16_design.png', dpi=150, bbox_inches='tight'); plt.close(fig)
# figure 17: label efficiency of the calibration design vs random labels (finding 206; calib_design_sim.json)
CDS = f'{TW}/calib_design_sim.json'
if os.path.exists(CDS):
    J = json.load(open(CDS))
    fig, axes = plt.subplots(2, 3, figsize=(14, 6.6))
    for r_, m_ in enumerate(MODELS):
        d = J.get(m_, {})
        for c, bn in enumerate(BANDS):
            ax = axes[r_, c]
            for k_, lab, col, mk in (('design', 'design labels (plausible set, max GP variance)', '#1E8449', 'D'),
                                     ('random', 'random labels (mean of 5 orders)', '#7F8C8D', 'o')):
                pts = sorted((int(k), v[bn][0]) for k, v in d.get(k_, {}).items() if bn in v)
                if pts: ax.plot(*zip(*pts), '-' + mk, color=col, ms=5, label=lab)
            if bn in d.get('proxy', {}):
                lv, df = d['proxy'][bn]; ax.axhline(lv, color='#1F4E9E', ls=':', lw=1.2, label='objective alone (0 labels)')
                ax.axhline(lv - df, color='#555555', ls='--', lw=1, label='coarse grid')
            if bn in d.get('all', {}): ax.axhline(d['all'][bn][0], color='#CA6F1E', ls='-.', lw=1, label='all labels')
            ax.grid(alpha=0.3); ax.set_title(f"{MODELS[m_]['short']}: {bn} band", fontsize=9.5)
            if r_ == 1 and c == 1: ax.set_xlabel('RULER@16K labels (seed 1) used to fit the correction')
            if c == 0: ax.set_ylabel('held-out RULER@16K seed 0 (%)')
    axes[0, 0].legend(fontsize=7.5)
    fig.suptitle('Calibration label efficiency: which configs to benchmark for the correction (selection among the labelled pool, '
                 'held-out seed 0)', fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(f'{FIG}/recent_17_design_labels.png', dpi=150, bbox_inches='tight'); plt.close(fig)
# figures 18-21: the final stage 2 across context lengths (findings 205-210). Data: cpu_jobs/actquant_twin/eval_t<L>[_mid].json
# (eval64k.py: absolute RULER seed 0 per budget and per band; task-split runs merged) and loo_gate.json (the gate).
# Colours: grid = neutral gray (the baseline), objective-only = slot 1 blue, calibrated = slot 2 orange (validated
# all-pairs CVD dE 9.2 / normal 24); every series also has its own marker (secondary encoding). Absolute values only.
C_GRID, C_OBJ, C_CAL, C_FIN = '#7a7974', '#2a78d6', '#eb6834', '#2a78d6'
def _ej(L, suf=''):
    f = f'{TW}/eval_t{L}{suf}.json'
    return json.load(open(f)) if os.path.exists(f) else {}
GJ = json.load(open(f'{TW}/loo_gate.json')) if os.path.exists(f'{TW}/loo_gate.json') else {}
def _gated(m_, L):                                   # the rule the gate picks at length L ('proxy' = objective only)
    g = GJ.get(m_, {}).get(str(L), {}).get('use')
    return {'linear': 'proxy', 'corrected': 'calib'}.get(g)
LENS = [(65536, '64K', 'YaRN x2'), (131072, '128K', 'YaRN x4')]
# figure 18: absolute RULER per budget at 64K and 128K -- grid vs objective-only vs calibrated (gate's choice ringed)
fig, axes = plt.subplots(2, 2, figsize=(13, 8.6)); drew = False
for r_, (Lx, lab, yarn) in enumerate(LENS):
    E = _ej(Lx)
    for c, m_ in enumerate(MODELS):
        ax = axes[r_, c]; d = E.get(m_, {}).get('budgets', {})
        if not d: ax.axis('off'); continue
        drew = True; use = None              # the gate was replaced (finding 211): no rule is singled out here
        for k_, nm, col, mk in (('grid', 'coarse grid', C_GRID, 's'), ('proxy', 'objective only (held-out docs)', C_OBJ, 'o'),
                                ('calib', 'calibrated (24 design labels)', C_CAL, 'D')):
            pts = sorted((float(b), v[k_]) for b, v in d.items() if v.get(k_) is not None)
            if not pts: continue
            ax.plot(*zip(*pts), '-' + mk, color=col, ms=5, lw=1.4 if k_ == use else 1.0, label=nm + (' -- gate' if k_ == use else ''))
            if k_ == use: ax.plot(*zip(*pts), 'o', mfc='none', mec='k', ms=11, mew=1.0)
        miss = [b for b, v in d.items() if v.get('calib') is None]
        ax.set_title(f"{MODELS[m_]['short']}: RULER@{lab} seed 0" + (f' ({yarn})' if 'Qwen' in m_ else '') +
                     (f'  [{len(miss)} budgets still running]' if miss else ''), fontsize=9.5)
        ax.grid(alpha=0.3); ax.set_xlabel(f'memory budget (GiB at {lab} tokens)'); ax.set_ylabel(f'RULER@{lab} (%)' if c == 0 else '')
        ax.legend(fontsize=7.5, loc='lower right')
if drew:
    fig.suptitle('The same stage 2 at longer contexts, no re-search: product at that length\'s budgets, held-out-document objective, '
                 '24 design labels.', fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(f'{FIG}/recent_18_ruler64k.png', dpi=150, bbox_inches='tight')
plt.close(fig)
# figure 19: budgets never benchmarked (finding 208) -- 16K midpoints, correction from the existing 16K labels only
E = _ej(16384, '_mid')
if E:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for c, m_ in enumerate(MODELS):
        ax = axes[c]; d = E.get(m_, {}).get('budgets', {})
        for k_, nm, col, mk in (('grid', 'coarse grid (best fitting config)', C_GRID, 's'), ('proxy', 'objective only (held-out docs)', C_OBJ, 'o'),
                                ('calib', 'calibrated, existing 16K labels only', C_CAL, 'D')):
            pts = sorted((float(b), v[k_]) for b, v in d.items() if v.get(k_) is not None)
            if pts: ax.plot(*zip(*pts), '-' + mk, color=col, ms=5, label=nm)
        for e in MODELS[m_]['edges']: ax.axvline(e, color='#999999', ls=':', lw=0.8)
        ax.grid(alpha=0.3); ax.set_title(f"{MODELS[m_]['short']}: RULER@16K seed 0 at budgets with no benchmark run", fontsize=9.5)
        ax.set_xlabel('memory budget (GiB at 16K tokens; midpoints of the benchmarked budgets)'); ax.set_ylabel('RULER@16K (%)' if c == 0 else '')
    axes[0].legend(fontsize=8, loc='lower right')
    fig.suptitle('Any memory budget: selection at 9 never-benchmarked budgets per model (dotted = band edges)', fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(f'{FIG}/recent_19_any_budget.png', dpi=150, bbox_inches='tight'); plt.close(fig)
# figure 20: the gate -- LOO within-budget ranking accuracy of objective-only vs the correction, per model x length
if GJ:
    rows = [(m_, Lk) for m_ in MODELS for Lk in ('16384', '65536', '131072') if Lk in GJ.get(m_, {})]
    fig, ax = plt.subplots(figsize=(8.5, 0.55 * len(rows) + 1.6))
    for i, (m_, Lk) in enumerate(rows):
        g = GJ[m_][Lk]; y = len(rows) - 1 - i
        for k_, col, mk, nm, dy in (('linear', C_OBJ, 'o', 'objective only', 0.14), ('corrected', C_CAL, 'D', 'correction', -0.14)):
            ax.plot(g[k_]['rank'], y + dy, mk, color=col, ms=8, label=nm if i == 0 else None)     # offset: ties stay visible
        dy = 0.14 if g['use'] == 'linear' else -0.14
        ax.plot(g[g['use']]['rank'], y + dy, 'o', mfc='none', mec='k', ms=15, mew=1.1, label='gate\'s choice (tie -> objective only)' if i == 0 else None)
        ax.text(1.03, y, f"{g['n']} labels, {g['linear']['n_pairs']} pairs", va='center', fontsize=7.5, color='#52514e')
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([f"{MODELS[m_]['short']} @ {int(Lk) // 1024}K" for m_, Lk in rows][::-1], fontsize=8.5)
    ax.set_xlim(0.75, 1.12); ax.grid(alpha=0.3, axis='x')
    ax.set_xlabel('leave-one-out within-budget pairwise ranking accuracy (the quantity the per-budget choice uses)')
    ax.legend(fontsize=7.5, loc='upper left')
    ax.set_title('The gate: use the learned correction only where it ranks held-out labels better than the objective alone\n'
                 '(16K: all labels; 64K / 128K: the 24 design labels only, i.e. before any selection run)', fontsize=9.5)
    fig.tight_layout(); fig.savefig(f'{FIG}/recent_20_gate.png', dpi=150, bbox_inches='tight'); plt.close(fig)
# figure 21: summary across settings -- per band, absolute held-out RULER of the coarse grid and of the final procedure
SC = f'{AT}/stage2_candidates_m_rot_s1_a100_m_rot_a100.json'
S16 = json.load(open(SC)) if os.path.exists(SC) else {}
S16S = json.load(open(SC.replace('.json', '_sgrid.json'))) if os.path.exists(SC.replace('.json', '_sgrid.json')) else {}
SETTINGS = [('16K', None), ('16K, never-\nbenchmarked\nbudgets', (16384, '_mid')), ('64K', (65536, '')), ('128K', (131072, ''))]
F16 = 'gf3 proxy|calib|sgrid'                   # final rule at 16K (gf2_s0_eval set name); eval64k: 'one seed+grid'
two_way = set()
fig, axes = plt.subplots(2, 3, figsize=(15, 7.4))
for r_, m_ in enumerate(MODELS):
    for c, bn in enumerate(BANDS):
        ax = axes[r_, c]; xs, gl, fl, notes, sgl = [], [], [], [], []
        for x, (nm, src) in enumerate(SETTINGS):
            if src is None:                                     # 16K final: one seed between objective-only and calibrated
                e = S16.get(m_, {}).get(F16, {}).get(bn, {}).get('grid') or S16.get(m_, {}).get('gf3 proxy|calib design', {}).get(bn, {}).get('grid')
                es = S16S.get(m_, {}).get(F16, {}).get(bn, {}).get('grid') or S16S.get(m_, {}).get('gf3 proxy|calib design', {}).get(bn, {}).get('grid')
                if not e: continue
                g_ = e['level'] - e['paired']; f_ = e['level']; p_ = (e['paired'], e['plo'], e['phi'])
                sg_ = (es['level'] - es['paired'], es['plo'] > 0 or es['phi'] < 0) if es else None
            else:
                bb, bs = _ej(*src).get(m_, {}).get('bands', {}), _ej(src[0], src[1] + '_sgrid').get(m_, {}).get('bands', {})
                e = bb.get('one seed+grid', {}).get(bn) or bb.get('one seed', {}).get(bn)
                es = bs.get('one seed+grid', {}).get(bn) or bs.get('one seed', {}).get(bn)
                if not bb.get('one seed+grid', {}).get(bn): two_way.add((m_, nm))
                if not e: continue
                g_, f_, p_ = e['grid'], e['level'], (e['paired'], e['plo'], e['phi'])
                sg_ = (es['grid'], es['plo'] > 0 or es['phi'] < 0) if es else None
            xs.append(x); gl.append(g_); fl.append(f_); sgl.append(sg_)
            notes.append((x, f_, '*' if p_[1] > 0 or p_[2] < 0 else ''))
        if not xs: ax.axis('off'); continue
        xg, xf = [x - 0.09 for x in xs], [x + 0.09 for x in xs]       # side by side: equal values stay visible
        ax.plot(xg, gl, 's', color=C_GRID, ms=8, label='coarse grid at that length / budget')
        ax.plot(xf, fl, 'o', color=C_FIN, ms=8, label='final stage 2: objective-only / calibrated / split-grid pick, one RULER seed where they differ')
        for x, sg in zip(xs, sgl):                       # the grid over the SPLIT fronts; dagger = final differs from it (95%)
            if sg: ax.plot(x, sg[0], '^', color='#3f3e3a', ms=8, mfc='none', mew=1.4, label='coarse grid over the split fronts' if x == xs[0] else None)
            if sg and sg[1]: ax.annotate('†', (x + 0.09, fl[xs.index(x)]), xytext=(6, 6), textcoords='offset points', fontsize=10, color='#0b0b0b')
        for a, b, g_, f_ in zip(xg, xf, gl, fl): ax.plot([a, b], [g_, f_], color='#cfcdc6', lw=1, zorder=0)
        for x, f_, star in notes:
            if star: ax.annotate('*', (x + 0.09, f_), xytext=(6, -2), textcoords='offset points', fontsize=12, color='#0b0b0b')
        ax.set_xticks(range(len(SETTINGS))); ax.set_xticklabels([s for s, _ in SETTINGS], fontsize=8)
        ax.set_xlim(-0.5, len(SETTINGS) - 0.5); ax.grid(alpha=0.3, axis='y')
        ax.set_title(f"{MODELS[m_]['short']}: {bn} band", fontsize=9.5)
        if c == 0: ax.set_ylabel('held-out RULER seed 0 (%)')
h_, l_ = axes[1, 0].get_legend_handles_labels()
fig.legend(h_, l_, fontsize=8.5, loc='upper center', bbox_to_anchor=(0.5, 0.925), ncol=2, frameon=False)   # outside the data
fig.suptitle('Final stage 2 vs the coarse grids at every context length (absolute levels; * / † = paired 95% CI vs the combined / '
             'split-front grid excludes 0)' + ('\nstill the two-candidate rule (split-grid seed-1 runs pending): ' + ', '.join(sorted(MODELS[a]['short'] + ' ' + b.split('\n')[0] for a, b in two_way)) if two_way else ''), fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.89)); fig.savefig(f'{FIG}/recent_21_lengths.png', dpi=150, bbox_inches='tight'); plt.close(fig)

# figure 22: end to end, split (attention-W / MLP-W group fronts) vs combined (one W front) stage 1, RULER@16K seed 0,
# all A100 (gf2_s0_eval.py -> stage2_candidates json). The old pipeline = combined W front + stage-2 BO 50x200 pick; the
# ablation (finding 212) = the SAME product / held-out-document objective / selection built from the combined W front.
SC = f'{AT}/stage2_candidates_m_rot_s1_a100_m_rot_a100.json'
if os.path.exists(SC):
    J = json.load(open(SC))
    ROWS = [('coarse grid', 'coarse anchor grid', C_GRID, 's', None),
            ('pick only', 'combined W front -> stage-2 BO 50x200 pick (old pipeline)', '#9fc3ee', 'P', 'combined'),
            ('comb proxy', 'combined W front x KV front: objective only', C_OBJ, 'o', 'combined'),
            ('comb calib', 'combined W front x KV front: calibrated', C_CAL, 'D', 'combined'),
            ('comb proxy|calib', 'combined: one RULER seed between the two', '#3f3e3a', 's', 'combined'),
            ('gf3 proxy ho', 'split fronts x KV front: objective only', C_OBJ, 'o', 'split'),
            ('gf3 calib design', 'split fronts x KV front: calibrated', C_CAL, 'D', 'split'),
            ('gf3 proxy|calib design', 'split: one RULER seed between the two', '#3f3e3a', 's', 'split')]
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.8)); pending = set()
    for r_, m_ in enumerate(MODELS):
        for c, bn in enumerate(BANDS):
            ax = axes[r_, c]; g = J.get(m_, {}).get('coarse grid', {}).get(bn, {}).get('grid')
            for j, (k, nm, col, mk, grp) in enumerate(ROWS):
                y = len(ROWS) - 1 - j
                if k == 'coarse grid':
                    if g: ax.plot(g['level'], y, mk, color=col, ms=7)
                    continue
                e = J.get(m_, {}).get(k, {}).get(bn, {}).get('grid')
                if not e: pending.add(nm); continue
                ax.errorbar(e['level'], y, xerr=[[e['level'] - e['lo']], [e['hi'] - e['level']]], fmt=mk, color=col, ms=7, capsize=2,
                            mfc=('white' if grp == 'combined' else col), mew=1.5)     # hollow = combined front, filled = split
                if e['plo'] > 0 or e['phi'] < 0:
                    ax.annotate('▲' if e['plo'] > 0 else '▼', (e['hi'], y), xytext=(4, -4), textcoords='offset points',
                                color='#0b0b0b', fontsize=9)
            if g: ax.axvline(g['level'], color=C_GRID, ls='--', lw=0.8)
            ax.axhline(2.5, color='#cfcdc6', lw=0.8)                       # combined rows above, split rows below
            ax.set_yticks(range(len(ROWS))); ax.set_yticklabels([nm for _, nm, _, _, _ in ROWS][::-1] if c == 0 else [], fontsize=8)
            ax.grid(alpha=0.3, axis='x'); ax.set_title(f"{MODELS[m_]['short']}: {bn} band", fontsize=9.5)
            if r_ == 1: ax.set_xlabel('held-out RULER@16K seed 0 (%), A100')
    fig.suptitle('End to end: stage 1 with ONE combined W front (upper rows, hollow) vs split attention-W / MLP-W fronts (lower rows, '
                 'filled), same KV front. Colour = selection rule (blue objective only, orange calibrated, dark one RULER seed).\n'
                 'Error bar = 95% CI of the level; ▲/▼ = paired 95% CI vs the coarse grid excludes 0; dashed = grid level.'
                 + (' Missing rows: runs still pending.' if pending else ''), fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig(f'{FIG}/recent_22_split_vs_combined.png', dpi=150, bbox_inches='tight'); plt.close(fig)
# figure 22b (2026-10-12, user: "only show important things in split wins combined", "remove grid", "show all memory bands
# not groups"): the slide version of figure 22 -- one W front vs split attention-W / MLP-W fronts, each through the SAME
# stage 2 and the final one-RULER-seed rule, at EVERY memory budget (no band pooling). Absolute held-out RULER@16K seed 0;
# bars = 95% CI per budget (650 examples); * = paired 95% CI of split - one W front > 0, x = < 0 (gf2_s0_eval.py '_bud_ci').
if os.path.exists(SC):
    J = json.load(open(SC))
    KEY = [('comb proxy|calib', 'one W front', '#3f3e3a', 'white', -0.006), ('gf3 proxy|calib design', 'split attn / MLP fronts', C_OBJ, C_OBJ, 0.006)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, m_ in zip(axes, MODELS):
        B = J.get(m_, {}).get('_budgets', {}); CI = J.get(m_, {}).get('_bud_ci', {})
        for k, nm, col, fc, dx in KEY:
            pts = sorted((float(b), v[k], CI.get(b, {}).get(k, {})) for b, v in B.items() if v.get(k) is not None)
            if not pts: continue
            xs = [b + dx for b, _, _ in pts]; ys = [y for _, y, _ in pts]
            lo = [y - c.get('lo', y) for _, y, c in pts]; hi = [c.get('hi', y) - y for _, y, c in pts]
            ax.errorbar(xs, ys, yerr=[lo, hi], fmt='-o', color=col, mfc=fc, mew=1.6, ms=7, lw=1.2, capsize=2.5, label=nm)
            if k.startswith('gf3'):
                for (b, y, c), x in zip(pts, xs):
                    if c.get('plo', 0) > 0 or c.get('phi', 0) < 0:
                        ax.annotate('*' if c['plo'] > 0 else 'x', (x, y + (c.get('hi', y) - y)), xytext=(0, 3), textcoords='offset points',
                                    ha='center', fontsize=13 if c['plo'] > 0 else 10, color='#0b0b0b')
        ax.grid(alpha=0.3); ax.set_title(MODELS[m_]['short'], fontsize=11)
        ax.set_xlabel('memory budget (GiB at 16K tokens)'); ax.set_ylabel('RULER@16K accuracy (%)')
    axes[0].legend(fontsize=9.5, loc='lower right', frameon=False)
    fig.suptitle('Held-out RULER@16K, seed 0, same stage 2, every budget  (bars: 95% CI; *: split better, paired 95%)', fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(f'{FIG}/recent_22b_split_key.png', dpi=150, bbox_inches='tight'); plt.close(fig)
# figures 23 / 24: every memory budget (no band averaging; user 2026-10-07). Absolute RULER seed 0 per budget, one point
# = 650 examples (binomial SE ~1.5-2 pts). The final rule (one RULER seed between objective-only and calibrated where
# they differ) always equals one of the two -> drawn as a black ring on that point, no extra colour.
SCJ = json.load(open(SC)) if os.path.exists(SC) else {}
SCS = json.load(open(SC.replace('.json', '_sgrid.json'))) if os.path.exists(SC.replace('.json', '_sgrid.json')) else {}
SETS4 = [('16K', None), ('16K, never-benchmarked budgets', (16384, '_mid')), ('64K', (65536, '')), ('128K', (131072, ''))]
fig, axes = plt.subplots(2, 4, figsize=(19, 8.2))
for r_, m_ in enumerate(MODELS):
    for c, (nm, src) in enumerate(SETS4):
        ax = axes[r_, c]
        if src is None:
            B = SCJ.get(m_, {}).get('_budgets', {}); BS = SCS.get(m_, {}).get('_budgets', {})
            d = {b: dict(grid=v.get('coarse grid'), sgrid=BS.get(b, {}).get('coarse grid'), proxy=v.get('gf3 proxy ho'),
                         calib=v.get('gf3 calib design'), final=v.get('gf3 proxy|calib|sgrid', v.get('gf3 proxy|calib design'))) for b, v in B.items()}
        else:
            B = _ej(*src).get(m_, {}).get('budgets', {}); BS = _ej(src[0], src[1] + '_sgrid').get(m_, {}).get('budgets', {})
            d = {b: dict(grid=v.get('grid'), sgrid=BS.get(b, {}).get('grid'), proxy=v.get('proxy'), calib=v.get('calib'),
                         final=v.get('one seed+grid', v.get('one seed'))) for b, v in B.items()}
        if not d: ax.axis('off'); continue
        for k_, lab, col, mk, ls in (('grid', 'coarse grid over the combined W front', C_GRID, 's', '-'),
                                     ('sgrid', 'coarse grid over the split fronts', '#3f3e3a', '^', '--'),
                                     ('proxy', 'objective only (held-out docs)', C_OBJ, 'o', '-'), ('calib', 'calibrated', C_CAL, 'D', '--')):
            pts = sorted((float(b), v[k_]) for b, v in d.items() if v.get(k_) is not None)
            st = dict(ms=8, mfc='none', mew=1.4) if k_ == 'calib' else dict(ms=5)      # hollow: a shared pick shows both marks
            if pts: ax.plot(*zip(*pts), ls + mk, color=col, lw=1.2, label=lab, **st)
        pts = sorted((float(b), v['final']) for b, v in d.items() if v.get('final') is not None)
        if pts: ax.plot(*zip(*pts), 'o', mfc='none', mec='#0b0b0b', ms=11, mew=1.1, label='final: one RULER seed among objective / calibrated / split-grid pick')
        ax.grid(alpha=0.3); ax.set_title(f"{MODELS[m_]['short']}: {nm}" + (' (YaRN)' if 'Qwen' in m_ and src and src[0] > 32768 else ''), fontsize=9.5)
        L_ = 16 if src is None or src[0] == 16384 else src[0] // 1024
        ax.set_xlabel(f'memory budget (GiB at {L_}K tokens)', fontsize=8.5)
        if c == 0: ax.set_ylabel('held-out RULER seed 0 (%)')
h_, l_ = axes[0, 0].get_legend_handles_labels()
fig.legend(h_, l_, fontsize=9, loc='upper center', bbox_to_anchor=(0.5, 0.94), ncol=5, frameon=False)
fig.suptitle('Every memory budget: coarse grids vs the final stage 2 at 16K, at never-benchmarked 16K budgets, at 64K and at 128K', fontsize=10.5)
fig.tight_layout(rect=(0, 0, 1, 0.91)); fig.savefig(f'{FIG}/recent_23_all_budgets.png', dpi=150, bbox_inches='tight'); plt.close(fig)
# figure 24: split vs combined, every 16K budget (the per-budget view of figure 22). 2026-10-08 (user: split objective-only
# and calibrated were hard to tell apart -- both orange, marker only): one column per stage-1 front, colour = selection
# rule exactly as in figure 23 (objective blue filled circles, calibrated orange hollow diamonds drawn over them, so a
# budget where both rules chose the same config shows a circle inside a diamond); rows share the y axis.
fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharey='row'); drew = False
for r_, m_ in enumerate(MODELS):
    B = SCJ.get(m_, {}).get('_budgets', {})
    for c, (front, kp, kc, extra) in enumerate((('combined W front x KV front', 'comb proxy', 'comb calib', True),
                                                 ('split attention-W / MLP-W fronts x KV front', 'gf3 proxy ho', 'gf3 calib design', False))):
        ax = axes[r_, c]
        if not B: ax.axis('off'); continue
        drew = True
        S_ = [('coarse grid', 'coarse grid (combined W front)', dict(color=C_GRID, marker='s', ms=5, ls='-', lw=1.2))]
        if extra: S_.append(('pick only', 'old pipeline: stage-2 BO 50x200 pick', dict(color='#9fc3ee', marker='P', ms=7, ls='-', lw=1.0)))
        S_ += [(kp, 'objective only (held-out docs)', dict(color=C_OBJ, marker='o', ms=6, ls='-', lw=1.4)),
               (kc, 'calibrated', dict(color=C_CAL, marker='D', ms=9, mfc='none', mew=1.6, ls='--', lw=1.4))]
        for k_, lab, st in S_:
            pts = sorted((float(b), v[k_]) for b, v in B.items() if v.get(k_) is not None)
            if pts: ax.plot(*zip(*pts), label=lab, **st)
        for e in MODELS[m_]['edges']: ax.axvline(e, color='#999999', ls=':', lw=0.8)
        ax.grid(alpha=0.3); ax.set_title(f"{MODELS[m_]['short']}: {front}", fontsize=10)
        ax.set_xlabel('memory budget (GiB at 16K tokens)'); ax.set_ylabel('held-out RULER@16K seed 0 (%)' if c == 0 else '')
        ax.legend(fontsize=8, loc='lower right')
if drew:
    fig.suptitle('Same stage 2 (product per budget, held-out-document objective, objective-only / calibrated choice) built from the '
                 'combined W front (left) or the split fronts (right),\nevery 16K budget, A100. Dotted = band edges.', fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(f'{FIG}/recent_24_split_vs_combined_budgets.png', dpi=150, bbox_inches='tight')
plt.close(fig)
# figure 25: WHY the split fronts win (findings 187 / 212): the weight allocations each stage 1 makes available, in
# (attention bits, MLP bits). Combined W search (full 200 iterations, every evaluated config) vs the split-front product
# members at 16K; the final stage-2 choices and the BO picks on top. The dotted line is attention = MLP + 1 bit.
CFGF = {'Llama-3.1-8B-Instruct': 'config/llama.json', 'Qwen2.5-7B-Instruct': 'config/qwen2.json'}
fig, axes = plt.subplots(1, 2, figsize=(11.5, 7.0)); drew = False
for c, m_ in enumerate(MODELS):
    cfg = json.load(open(CFGF[m_]))[m_]; SH = cfg['linear_shape']; numel = {k: v[0] * v[1] for k, v in SH.items()}
    ATT = [k for k in SH if k.startswith('self_attn')]; MLP = [k for k in SH if k.startswith('mlp')]
    gb = lambda w, G: sum(numel[k] * b for k in G for b in w[k]) / (sum(numel[k] for k in G) * len(w[G[0]]))
    CW = sorted(glob.glob(f'save/search/think/2610080605_{m_}_wbits*_ct/iter_*.stats'), key=lambda f: int(f.rsplit('_', 1)[1].split('.')[0]))
    PR = glob.glob(f'{AT}/2610051830_{m_}_gf3/cand.stats'); SL = glob.glob(f'{AT}/2610051900_{m_}_*_gf3sel4/archs.csv')
    if not (CW and PR): axes[c].axis('off'); continue
    drew = True; ax = axes[c]
    A = json.load(open(CW[-1]))['archive']; xy = np.array([(gb(e[0]['q']['w'], MLP), gb(e[0]['q']['w'], ATT)) for e in A])
    ax.scatter(xy[:, 0], xy[:, 1], s=4, color=C_OBJ, alpha=0.25, linewidths=0, label=f'combined W search: all {len(A):,} evaluated configs')
    P = json.load(open(PR[0]))['archive']; xp = np.array([(gb(e[0]['q']['w'], MLP), gb(e[0]['q']['w'], ATT)) for e in P])
    ax.scatter(xp[:, 0], xp[:, 1], s=6, color=C_CAL, alpha=0.35, linewidths=0, label=f'split fronts: {len(P):,} product members (16K)')
    if SL:
        rr = list(csv.DictReader(open(SL[0])))
        xs_ = np.array([(gb(json.loads(r['arch_json'])['q']['w'], MLP), gb(json.loads(r['arch_json'])['q']['w'], ATT)) for r in rr])
        ax.scatter(xs_[:, 0], xs_[:, 1], s=40, facecolors='none', edgecolors='#0b0b0b', linewidths=1.1, label='stage-2 choices (objective / calibrated)')
    Pk = glob.glob(f'{AT}/2610012330_{m_}_*_picks_arms/archs.csv')
    if Pk:
        rr = list(csv.DictReader(open(Pk[0])))
        xk = np.array([(gb(json.loads(r['arch_json'])['q']['w'], MLP), gb(json.loads(r['arch_json'])['q']['w'], ATT)) for r in rr])
        ax.scatter(xk[:, 0], xk[:, 1], s=40, marker='P', color='#555555', label='BO 50x200 picks (old pipeline)')
    lo_, hi_ = 1.9, 4.1; ax.plot([lo_, hi_ - 1], [lo_ + 1, hi_], ':', color='#555555', lw=1)
    ax.text(2.05, 3.25, 'attention = MLP + 1 bit', fontsize=8, color='#555555', rotation=40)
    ax.set_xlim(lo_, hi_); ax.set_ylim(lo_, hi_); ax.grid(alpha=0.3); ax.set_aspect('equal')
    ax.set_xlabel('MLP weight bits (mean)'); ax.set_ylabel('attention weight bits (mean)' if c == 0 else '')
    ax.set_title(f"{MODELS[m_]['short']}", fontsize=10)
    ax.text(0.98, 0.02, f'{len(A):,} combined-search configs\n{len(P):,} split-product members', transform=ax.transAxes,
            ha='right', va='bottom', fontsize=7.5, color='#3f3e3a', bbox=dict(boxstyle='round', fc='white', ec='#cccccc', alpha=0.9))
if drew:
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], ls='', marker='o', ms=5, color=C_OBJ, alpha=0.6), Line2D([], [], ls='', marker='o', ms=5, color=C_CAL, alpha=0.6),
                Line2D([], [], ls='', marker='o', ms=7, mfc='none', mec='#0b0b0b'), Line2D([], [], ls='', marker='P', ms=7, color='#555555'),
                Line2D([], [], ls=':', color='#555555')],
               ['combined W search: every evaluated config (200 iterations)', 'split fronts: stage-2 product members (16K)',
                'stage-2 choices (objective / calibrated)', 'BO 50x200 picks (old pipeline)', 'attention = MLP + 1 bit'],
               loc='lower center', ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle('Why the split fronts win: the combined W search never reaches attention-heavy allocations, even after 200 iterations '
                 '(~10,400 configs);\nthe split fronts make the attention / MLP share an explicit coordinate that stage 2 enumerates',
                 fontsize=10)
    fig.tight_layout(rect=(0, 0.1, 1, 0.92)); fig.savefig(f'{FIG}/recent_25_coverage.png', dpi=150, bbox_inches='tight')
plt.close(fig)
# figure 26: does the full stage-1 budget change the result? (user 2026-10-08: "why did you use early stop instead of 200
# full iteration?" -> every search resumed to 200 / 100 iterations; chain_full.sh rebuilt the 16K stage 2 AND the split
# grid from those fronts). Absolute held-out RULER@16K seed 0 per budget: final rule and split grid, built from the
# early-stopped fronts (hollow, dashed) and from the full-budget fronts (filled, solid). Same budgets, same labels.
FJ = '/home1/leesangjun/cpu_jobs/actquant_twin/eval_t16384_full_sgrid.json'
if os.path.exists(FJ) and SCS:
    FU = json.load(open(FJ)); fig, axes = plt.subplots(1, 2, figsize=(14, 5.4)); drew = False
    for c, m_ in enumerate(MODELS):
        ax = axes[c]; Bn = FU.get(m_, {}).get('budgets', {}); Bo = {round(float(b), 2): v for b, v in SCS.get(m_, {}).get('_budgets', {}).items()}
        if not Bn: ax.axis('off'); continue
        drew = True
        for lab, col, mk, pts_old, pts_new in (
                ('split grid', C_GRID, 's', [(float(b), Bo.get(round(float(b), 2), {}).get('coarse grid')) for b in Bn],
                 [(float(b), v.get('grid')) for b, v in Bn.items()]),
                ('final rule', C_OBJ, 'o', [(float(b), Bo.get(round(float(b), 2), {}).get('gf3 proxy|calib|sgrid')) for b in Bn],
                 [(float(b), v.get('one seed+grid')) for b, v in Bn.items()])):
            po = sorted((x, y) for x, y in pts_old if y is not None); pn = sorted((x, y) for x, y in pts_new if y is not None)
            if po: ax.plot(*zip(*po), ls='--', marker=mk, mfc='white', mec=col, color=col, ms=7, mew=1.4, lw=1.1,
                           label=f'{lab}: early-stopped fronts')
            if pn: ax.plot(*zip(*pn), ls='-', marker=mk, color=col, ms=6, lw=1.5, label=f'{lab}: full-budget fronts (200 / 100 it.)')
        for e in MODELS[m_]['edges']: ax.axvline(e, color='#999999', ls=':', lw=0.8)
        ax.grid(alpha=0.3); ax.set_title(f"{MODELS[m_]['short']}: RULER@16K seed 0 per budget", fontsize=10)
        ax.set_xlabel('memory budget (GiB at 16K tokens)'); ax.set_ylabel('held-out RULER@16K (%)' if c == 0 else '')
        ax.legend(fontsize=8, loc='lower right')
    if drew:
        fig.suptitle('Stage 1 run to the full budget vs early-stopped: final rule and split grid rebuilt from each set of fronts '
                     '(dotted = band edges)', fontsize=10.5)
        fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(f'{FIG}/recent_26_full_budget_fronts.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
# figure 27: K/V split at long context (user 2026-10-08: "do we split k/v dims, bits?"; kv_share_mk.py / kv_share_eval.py
# N_TOKEN=65536). Absolute RULER@64K seed 0 per budget: the final 64K choice (base) and the same config with one quantum
# moved between K and V bits or between K and V kept channels, memory <= base, at every other budget.
KJ = '/home1/leesangjun/cpu_jobs/actquant_twin/kvshare_t65536.json'
if os.path.exists(KJ):
    KS = json.load(open(KJ)); fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))
    MVS = [('v->k', 'V bits -> K bits', '#2a78d6', 'o'), ('k->v', 'K bits -> V bits', '#eb6834', 'v'),
           ('vdim->kdim', 'V channels -> K channels', '#1baf7a', 's'), ('kdim->vdim', 'K channels -> V channels', '#eda100', 'D')]
    for c, m_ in enumerate(MODELS):
        ax = axes[c]; B = KS.get(m_, {})
        if not B: ax.axis('off'); continue
        pts = sorted((float(b), v['base']) for b, v in B.items() if 'base' in v)
        ax.plot(*zip(*pts), '-', color='#3f3e3a', lw=1.6, marker='o', mfc='white', ms=8, mew=1.4, label='final 64K choice (base)', zorder=3)
        for j, (k_, lab, col, mk) in enumerate(MVS):
            q = sorted((float(b) + (j - 1.5) * 0.012, v[k_]) for b, v in B.items() if k_ in v)
            if q: ax.plot(*zip(*q), ls='', marker=mk, color=col, ms=7, mec='white', mew=0.8, label=lab, zorder=4)
        ax.grid(alpha=0.3); ax.set_title(f"{MODELS[m_]['short']}: RULER@64K seed 0" + (' (YaRN x2)' if 'Qwen' in m_ else ''), fontsize=10)
        ax.set_xlabel('memory budget (GiB at 64K tokens)'); ax.set_ylabel('held-out RULER@64K (%)' if c == 0 else '')
        ax.legend(fontsize=8, loc='lower right')
    fig.suptitle('K vs V at 64K: moving bits or ThinK channels between K and V on top of the final choice (same or less memory). '
                 'Markers offset slightly in x per move.', fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(f'{FIG}/recent_27_kv_share_64k.png', dpi=150, bbox_inches='tight'); plt.close(fig)
# figure 28: why results take long (user 2026-10-09: "why does it take so long?"). Left: GPU-hours of ONE benchmarked
# config by context length -- RULER compute measured from the result files (sum of '_time' over task shards), plus the
# per-job overhead (AWQ ~9 min + load ~3 min per job before the AWQ cache, ~3 min after; 1 / 5 / 13 jobs per config).
# Middle: RULER configs measured so far per length and the GPU-hours they cost. Right: recent experiments, GPU-hours of
# work vs wall-clock hours (the gap = queue: A100s shared with other users, our fair-share priority lowest).
import re as _re
RT, NJ = {}, {16384: 1, 65536: 5, 131072: 13}
for L_ in NJ:
    per, n_ = {}, {}
    for f in glob.glob(f'{AT}/*_t{L_}_*/m_rot*a100*/result_*.json'):
        try: ru = json.load(open(f)).get('ruler')
        except Exception: continue
        if not isinstance(ru, dict) or ru.get('_time') is None: continue
        cf = _re.sub(r'_tk\d+', '', os.path.dirname(f)) + '/' + os.path.basename(f)
        per[cf] = per.get(cf, 0) + ru['_time']; n_[cf] = n_.get(cf, 0) + 1
    full = [per[c] / 3600 for c in per if n_[c] >= NJ[L_]]
    RT[L_] = (float(np.median(full)) if full else np.nan, len(per))
if all(np.isfinite(RT[L_][0]) for L_ in RT):
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2)); lab_ = {16384: '16K', 65536: '64K', 131072: '128K'}
    ax = axes[0]; x = np.arange(3)
    comp = [RT[L_][0] for L_ in NJ]; ov0 = [NJ[L_] * 12 / 60 for L_ in NJ]; ov1 = [NJ[L_] * 3 / 60 + 9 / 60 for L_ in NJ]
    ax.bar(x - 0.18, comp, 0.34, color='#2a78d6', label='RULER compute (measured)')
    ax.bar(x - 0.18, ov0, 0.34, bottom=comp, color='#eb6834', label='per-job overhead before the AWQ cache')
    ax.bar(x + 0.18, comp, 0.34, color='#2a78d6')
    ax.bar(x + 0.18, ov1, 0.34, bottom=comp, color='#eda100', label='per-job overhead with the AWQ cache')
    for i, L_ in enumerate(NJ):
        ax.text(i - 0.18, comp[i] + ov0[i] + 0.1, f'{comp[i] + ov0[i]:.1f}', ha='center', fontsize=8)
        ax.text(i + 0.18, comp[i] + ov1[i] + 0.1, f'{comp[i] + ov1[i]:.1f}', ha='center', fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([f"{lab_[L_]}\n({NJ[L_]} job{'s' if NJ[L_] > 1 else ''} / config)" for L_ in NJ])
    ax.set_ylabel('GPU-hours per benchmarked config'); ax.set_title('Cost of one RULER config (left bar: before, right: with cache)', fontsize=9.5)
    ax.legend(fontsize=7.5, loc='upper left'); ax.grid(alpha=0.3, axis='y')
    ax = axes[1]; tot = [RT[L_][1] * (comp[i] + ov0[i]) for i, L_ in enumerate(NJ)]
    ax.bar(x, tot, 0.5, color='#3f3e3a')
    for i, L_ in enumerate(NJ): ax.text(i, tot[i] + 10, f'{RT[L_][1]} runs\n{tot[i]:.0f} GPU-h', ha='center', fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([lab_[L_] for L_ in NJ]); ax.set_ylabel('GPU-hours (approx.)')
    ax.set_title('RULER runs so far (config x seed: grids, labels, selections, tests)', fontsize=9.5); ax.grid(alpha=0.3, axis='y')
    ax.set_ylim(0, max(tot) * 1.25)
    ax = axes[2]
    EX = [('Llama 128K\n3-way seed 1', 83, 13.5), ('full-budget fronts\nrebuild (16K)', 126, 11.0), ('K/V moves\nat 64K', 75, 5.1)]
    xe = np.arange(len(EX))
    ax.bar(xe - 0.18, [e[1] for e in EX], 0.34, color='#2a78d6', label='GPU-hours of work (approx.)')
    ax.bar(xe + 0.18, [e[2] for e in EX], 0.34, color='#3f3e3a', label='wall-clock hours, submit -> result')
    for i, e in enumerate(EX): ax.text(i, max(e[1], e[2]) + 4, f'~{e[1] / e[2]:.0f} GPUs\nin parallel', ha='center', fontsize=8)
    ax.set_xticks(xe); ax.set_xticklabels([e[0] for e in EX], fontsize=8.5); ax.legend(fontsize=7.5, loc='upper right')
    ax.set_title('Recent experiments: work vs waiting', fontsize=9.5); ax.grid(alpha=0.3, axis='y'); ax.set_ylim(0, 160)
    fig.suptitle('Why results take long: a long-context RULER config costs hours of GPU time, and we get ~6-17 A100s at a time',
                 fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(f'{FIG}/recent_28_time.png', dpi=150, bbox_inches='tight'); plt.close(fig)
# figure 29: weight quantizer tables for the third model (findings 218 / 219; quant/gptq_table.py check). wikitext2 PPL
# (log scale, absolute) of uniform and mixed-precision W archs under each table quantizer, FP16 as the reference line.
# Read from the check-job logs; Llama's original-GPTQ uniform numbers come from its 2026-10-05 check (finding 218).
import re as _re2
QOUT = '/home1/leesangjun/out/actquant/awq_table'
QJOBS = {'gemma-3-12b-it': {'orig': '1108352', 'v2': '1109944', 'mix': '1110205'},
         'Llama-3.1-8B-Instruct': {'orig': None, 'v2': '1109946', 'mix': '1110207'}}
QPPL = {}
for m_, J_ in QJOBS.items():
    d = QPPL.setdefault(m_, {})
    for k, j in J_.items():
        f = f'{QOUT}/{j}.out' if j else None
        if not f or not os.path.exists(f): continue
        for ln in open(f):
            if 'HF_TOKEN' in ln: continue
            r = _re2.search(r'\[gptq_table\] (FP16|uniform W\d|mixed [\d.]+ b)\s*(.*?):\s+wikitext2 ppl ([\d.]+)', ln)
            if not r: continue
            cfg, who, v = r.group(1).strip(), r.group(2), float(r.group(3))
            if cfg.startswith('mixed'): cfg = 'mixed ~' + ('3.0' if float(cfg.split()[1]) < 3.1 else '3.2') + ' bits'
            src = 'FP16' if cfg == 'FP16' else ('AWQ' if 'AWQ' in who else k)
            if cfg == 'FP16': d['FP16'] = v
            else: d.setdefault(src, {})[cfg] = v
QPPL['Llama-3.1-8B-Instruct'].setdefault('orig', {}).update({'uniform W4': 7.545, 'uniform W3': 9.551, 'uniform W2': 17125.0})
if all('FP16' in QPPL[m_] for m_ in QPPL):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6)); CFGS = ['uniform W4', 'uniform W3', 'uniform W2', 'mixed ~3.2 bits', 'mixed ~3.0 bits']
    QS = [('AWQ', 'AWQ table', '#7a7974', None), ('orig', 'GPTQ table, original (FP16 inputs)', '#eda100', None),
          ('v2', 'GPTQv2 table, per bit', '#2a78d6', None), ('mix', 'GPTQv2 table, mixed upstream context', '#eb6834', None)]
    for c, m_ in enumerate(['gemma-3-12b-it', 'Llama-3.1-8B-Instruct']):
        ax = axes[c]; d = QPPL[m_]; x = np.arange(len(CFGS)); w = 0.2
        for j, (k, lab, col, _) in enumerate(QS):
            ys = [d.get(k, {}).get(cf, np.nan) for cf in CFGS]
            ax.bar(x + (j - 1.5) * w, ys, w * 0.92, color=col, label=lab)
            for xi, y in zip(x, ys):
                if np.isfinite(y): ax.text(xi + (j - 1.5) * w, y * 1.08, f'{y:.0f}' if y >= 100 else f'{y:.1f}', ha='center', fontsize=6.5, rotation=90)
        ax.axhline(d['FP16'], color='#0b0b0b', ls='--', lw=1); ax.text(len(CFGS) - 0.5, d['FP16'] * 0.86, f"FP16 {d['FP16']:.1f}", ha='right', fontsize=8)
        ax.set_yscale('log'); ax.set_xticks(x); ax.set_xticklabels(CFGS, fontsize=8.5); ax.grid(alpha=0.3, axis='y')
        ax.set_title({'gemma-3-12b-it': 'Gemma-3-12B-it', 'Llama-3.1-8B-Instruct': 'Llama-3.1-8B'}[m_] + ': wikitext2 perplexity (log scale)', fontsize=10)
        ax.set_ylabel('perplexity' if c == 0 else ''); ax.legend(fontsize=7.5, loc='upper left')
        ax.set_ylim(d['FP16'] * 0.7, max(v for k, _, _, _ in QS for v in d.get(k, {}).values()) * 4)
    fig.suptitle('Weight quantizer tables for a third model: GPTQv2 fixes the 2-3 bit collapse on uniform archs, but on the MIXED archs a '
                 'mixed-precision search produces it does not beat AWQ on Llama -> quantizer track stopped (findings 218-219)', fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(f'{FIG}/recent_29_quantizer_tables.png', dpi=150, bbox_inches='tight'); plt.close(fig)
# figure 30: which component matters for which RULER task kind (mech_tasks.py; user 2026-10-11: importance of MLP vs
# attention). Points per 0.1 GiB of memory spent on attention-W vs MLP-W bits, per task kind, model and length, from an
# OLS over every A100 RULER run (descriptive; bootstrap 95% CI). The KV components are left out here: at 16K the KV
# share of memory is tiny and their per-GiB slopes are unstable (see the json).
MJ = '/home1/leesangjun/cpu_jobs/actquant_twin/mech_tasks.json'
if os.path.exists(MJ):
    MT = json.load(open(MJ)); KINDS = ['retrieval', 'QA', 'aggregate', 'tracking']
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.6), sharey=True)
    for r_, m_ in enumerate(MODELS):
        for c, L_ in enumerate(['16384', '65536', '131072']):
            ax = axes[r_, c]; d = MT.get(m_, {}).get(L_)
            if not d: ax.axis('off'); continue
            x = np.arange(len(KINDS))
            for j, (fi, lab, col) in enumerate(((0, 'attention W', C_OBJ), (1, 'MLP W', C_CAL))):
                v = [d[k]['pts_per_01gib'][fi] for k in KINDS]; lo = [d[k]['lo'][fi] for k in KINDS]; hi = [d[k]['hi'][fi] for k in KINDS]
                ax.bar(x + (j - 0.5) * 0.36, v, 0.34, color=col, label=lab,
                       yerr=[np.array(v) - np.array(lo), np.array(hi) - np.array(v)], capsize=2, error_kw=dict(lw=0.8))
            ax.set_xticks(x); ax.set_xticklabels([f"{k}\n(mean {d[k]['mean_score']:.0f})" for k in KINDS], fontsize=8)
            ax.grid(alpha=0.3, axis='y'); ax.axhline(0, color='#555555', lw=0.6)
            ax.set_title(f"{MODELS[m_]['short']} @ {int(L_) // 1024}K ({d['n']} configs)", fontsize=9.5)
            if c == 0: ax.set_ylabel('RULER points per 0.1 GiB spent')
            if r_ == 0 and c == 0: ax.legend(fontsize=8)
    fig.suptitle('Value of memory spent on attention vs MLP weights, by RULER task kind (OLS over every measured config; '
                 'bars = 95% bootstrap CI). Attention bits buy 2x to ~70x more per GiB on every kind; MLP matters relatively more '
                 'for aggregation / tracking', fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(f'{FIG}/recent_30_component_value.png', dpi=150, bbox_inches='tight'); plt.close(fig)
# figure 31: stage 2 = BO over the FULL stage-1 eps-set product (finding 228 / 230). Absolute held-out RULER (seed 0) at
# EVERY memory budget (2026-10-12, user: "show all memory bands not groups"; was per band): the split grid over the same
# full-budget fronts vs the final three-way one-seed rule, at 16K (labelled + never-labelled midpoint budgets in one panel),
# 64K and 128K (eval64k.py FRONTS=bo3 GRID=split -> eval_t*_bo3_sgrid.json, per-budget CIs '<rule> ci').
TW = '/home1/leesangjun/cpu_jobs/actquant_twin'
SETS31 = [('16K', ['eval_t16384_bo3_sgrid.json', 'eval_t16384_mid_bo3_sgrid.json'], 16), ('64K', ['eval_t65536_bo3_sgrid.json'], 64),
          ('128K', ['eval_t131072_bo3_sgrid.json'], 128)]
if any(os.path.exists(f'{TW}/{f}') for _, fs, _ in SETS31 for f in fs):
    fig, axes = plt.subplots(2, 3, figsize=(16, 7.6))
    for r_, m_ in enumerate(MODELS):
        for c, (nm, fs, Lk) in enumerate(SETS31):
            ax = axes[r_, c]; pts = []
            for f in fs:
                d = json.load(open(f'{TW}/{f}')).get(m_, {}) if os.path.exists(f'{TW}/{f}') else {}
                for b, v in d.get('budgets', {}).items():
                    ci = v.get('one seed+grid ci')
                    if v.get('one seed+grid') is None or v.get('grid') is None or not ci: continue
                    pts.append((float(b), v['grid'], v['one seed+grid'], ci))
            if not pts:
                ax.text(0.5, 0.5, 'RULER running', ha='center', va='center', transform=ax.transAxes, color='#888888'); ax.set_xticks([]); ax.set_yticks([])
                ax.set_title(f"{MODELS[m_]['short']} @ {nm}", fontsize=10); continue
            pts.sort(); xs = [p[0] for p in pts]; dx = 0.004 * (max(xs) - min(xs) + 1)
            ax.plot([x - dx for x in xs], [p[1] for p in pts], '-s', color=C_GRID, ms=6, lw=1.1, label='split grid')
            ax.errorbar([x + dx for x in xs], [p[2] for p in pts], yerr=[[p[2] - p[3]['lo'] for p in pts], [p[3]['hi'] - p[2] for p in pts]],
                        fmt='-o', color=C_OBJ, ms=6.5, lw=1.3, capsize=2.5, label='stage 2 (BO over full eps-sets), final rule')
            for x, g, v, ci in pts:
                if ci['plo'] > 0 or ci['phi'] < 0:
                    ax.annotate('*' if ci['plo'] > 0 else 'x', (x + dx, ci['hi']), xytext=(0, 3), textcoords='offset points', ha='center',
                                fontsize=13 if ci['plo'] > 0 else 10, color='#0b0b0b')
            ax.grid(alpha=0.3); ax.set_title(f"{MODELS[m_]['short']} @ {nm}" + (' (YaRN)' if 'Qwen' in m_ and Lk > 32 else ''), fontsize=10)
            ax.set_xlabel(f'memory budget (GiB at {Lk}K tokens)', fontsize=9)
            if c == 0: ax.set_ylabel('held-out RULER (%), seed 0')
    h_, l_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(h_, l_, loc='lower center', ncol=2, fontsize=9.5, frameon=False)
    fig.suptitle('Stage 2 vs the split grid at every memory budget (bars: 95% CI; * better, x worse, paired 95%)', fontsize=10.5)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95)); fig.savefig(f'{FIG}/recent_31_bo3_budgets.png', dpi=150, bbox_inches='tight'); plt.close(fig)
# figure 32: search documents (findings 225-235). Absolute in-box agreement with RULER (minus Spearman of the objective
# with RULER inside memory boxes; higher = better), same configs per cell: the old search set (docs 0-7 @8K), the 227
# protocol (docs 0-15 cut to 4K), random 16 @4K (mean +- sd of 30 draws), and the label-free entropy mix (16 @4K).
DJ = f'{TW}/docsel_summary.json'
if os.path.exists(DJ):
    DS = json.load(open(DJ)); keys = [('docs07_8k', 'docs 0-7 @8K (old search)', '#b9b6ae'), ('docs015_4k', 'docs 0-15 @4K', C_GRID),
                                     ('random16_4k', 'random 16 @4K', '#d9d4c7'), ('entmix16_4k', 'entropy mix 16 @4K (new)', C_OBJ)]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), sharey=True)
    for ax, m_ in zip(axes, MODELS):
        Ls = [L for L in ('16384', '65536', '131072') if L in DS.get(m_, {})]; x = np.arange(len(Ls))
        for j, (k, lab, col) in enumerate(keys):
            v = [DS[m_][L][k] for L in Ls]
            err = [DS[m_][L]['random16_4k_sd'] for L in Ls] if k == 'random16_4k' else None
            ax.bar(x + (j - 1.5) * 0.2, v, 0.19, color=col, label=lab, yerr=err, capsize=2)
        ax.set_xticks(x); ax.set_xticklabels([f"RULER@{int(L) // 1024}K\n({DS[m_][L]['n']} configs)" for L in Ls])
        ax.set_title(MODELS[m_]['short'], fontsize=10); ax.grid(alpha=0.3, axis='y')
        if m_ == list(MODELS)[0]: ax.set_ylabel('in-box agreement with RULER (-Spearman)')
    h_, l_ = axes[0].get_legend_handles_labels(); fig.legend(h_, l_, loc='lower center', ncol=4, fontsize=9, frameon=False)
    fig.suptitle('Which documents should the search objective use? Absolute agreement with RULER inside memory boxes (higher = better)', fontsize=10)
    fig.tight_layout(rect=(0, 0.07, 1, 0.92)); fig.savefig(f'{FIG}/recent_32_search_documents.png', dpi=150, bbox_inches='tight'); plt.close(fig)
# figure 33: what separates same-memory configs in the GENERATIONS (irt_docs.py gen -> irt_gen.json): RULER points lost per
# failure class, mean over the labelled configs (stacked, absolute), per model and length.
GJ = f'{TW}/irt_gen.json'
if os.path.exists(GJ):
    GN = json.load(open(GJ)); CL = ['near-miss', 'wrong-uncertain', 'wrong-confident', 'truncated', 'repetition', 'empty', 'refusal', 'partial']
    CC = ['#2a78d6', '#7fb3e8', '#c9def5', '#eb6834', '#f2a37b', '#7a7974', '#b9b6ae', '#e3e0d8']
    fig, ax = plt.subplots(figsize=(11, 4.6)); cols = [(m_, L) for m_ in MODELS for L in ('16384', '65536', '131072') if L in GN.get(m_, {})]
    x = np.arange(len(cols)); bot = np.zeros(len(cols))
    for k, col in zip(CL, CC):
        v = np.array([GN[m_][L]['lost_mean'].get(k, 0) for m_, L in cols]); ax.bar(x, v, 0.6, bottom=bot, color=col, label=k); bot += v
    ax.set_xticks(x); ax.set_xticklabels([f"{MODELS[m_]['short']}\n{int(L) // 1024}K" for m_, L in cols], fontsize=8.5)
    ax.set_ylabel('RULER points lost (mean over configs)'); ax.grid(alpha=0.3, axis='y'); ax.legend(fontsize=7.5, ncol=2)
    ax.set_title('How RULER is lost under quantization, from the generations: corrupted copies of the needle (near-miss) and '
                 'never answering (truncated) dominate', fontsize=9.5)
    fig.tight_layout(); fig.savefig(f'{FIG}/recent_33_failure_classes.png', dpi=150, bbox_inches='tight'); plt.close(fig)
# figure 34: is the calibrated choice heuristic? (finding 231, loo_gate.py verify; numbers pasted from its output) seed-0
# regret of each final-choice rule on the 16K labelled configs with both seeds, leave-one-budget-out; RULER runs per budget.
RR = {'Llama-3.1-8B': {'objective': (1.40, 0), 'calibrated': (1.48, 0), 'one-seed (current)': (1.32, 1.8), 'top-3 by calibrated': (1.10, 3), 'top-5 by calibrated': (1.14, 5)},
      'Qwen2.5-7B': {'objective': (2.71, 0), 'calibrated': (0.83, 0), 'one-seed (current)': (0.83, 1.6), 'top-3 by calibrated': (0.77, 3), 'top-5 by calibrated': (0.71, 5)}}
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
for ax, (mm, d) in zip(axes, RR.items()):
    ks = list(d); v = [d[k][0] for k in ks]; ax.bar(range(len(ks)), v, 0.6, color=[C_GRID, C_CAL, C_OBJ, '#7fb3e8', '#7fb3e8'])
    for i, k in enumerate(ks): ax.text(i, v[i] + 0.05, f'{d[k][1]:g} runs', ha='center', fontsize=8)
    ax.set_xticks(range(len(ks))); ax.set_xticklabels(ks, fontsize=8, rotation=15); ax.set_title(mm, fontsize=10); ax.grid(alpha=0.3, axis='y')
    ax.set_ylim(0, 3.0)
axes[0].set_ylabel('regret on held-out seed 0 (RULER points)')
fig.suptitle('Final-choice rules replayed on configs with both RULER seeds (choose with seed 1, score seed 0); label = RULER runs per budget', fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig(f'{FIG}/recent_34_choice_rules.png', dpi=150, bbox_inches='tight'); plt.close(fig)
# figure 35: arbitrary length (findings 230 / 232; user: "the 2nd search should consider arbitrary length and memory").
# For each stage-2 search method (10,000 evaluations each, same seed), the share of the memory range at each context
# length where its attainment curve (best search objective at memory <= m) is the best of all methods
# (bo3_candidates.py --arms_curve -> arms_curve.json). A share, not a difference.
AJ = '/home1/leesangjun/cpu_jobs/actquant_twin/arms_curve.json'
if os.path.exists(AJ):
    AC = json.load(open(AJ)); ST = {'BO (16-128K targets)': ('BO', C_OBJ, '-'), 'BO over 1K-1M': ('BO-span', '#7fb3e8', '-'),
                                    'BO, random (L, M) targets': ('rand', C_CAL, '-'), 'length-free lattice': ('comp', '#7a7974', '--'),
                                    'NSGA (stage-1 algorithm)': ('NSGA', '#b9b6ae', '--'), 'local search': ('LS', '#e3c26b', ':'),
                                    'exact model (DONNA-style)': ('exact', '#d9d4c7', ':')}
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)
    for ax, m_ in zip(axes, MODELS):
        Ls = sorted(AC.get(m_, {}), key=int); x = np.arange(len(Ls))
        for lab, (k, col, ls) in ST.items():
            v = [AC[m_][L].get(k, {}).get('share') for L in Ls]
            if all(t is None for t in v): continue
            ax.plot(x, [100 * t if t is not None else np.nan for t in v], ls, color=col, lw=2.4 if k in ('BO', 'rand', 'BO-span') else 1.6,
                    marker='o', ms=4, label=lab)
        ax.axvspan(Ls.index('16384') - 0.4 if '16384' in Ls else 0, Ls.index('131072') + 0.4 if '131072' in Ls else 0, color='#2a78d6', alpha=0.06)
        ax.set_xticks(x); ax.set_xticklabels([f'{int(L) // 1024}K' for L in Ls]); ax.set_xlabel('context length')
        ax.set_title(MODELS[m_]['short'], fontsize=10); ax.grid(alpha=0.3)
        if m_ == list(MODELS)[0]: ax.set_ylabel('% of the memory range where the method is best')
    hl = {}
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()): hl.setdefault(l, h)
    fig.legend(list(hl.values()), list(hl.keys()), loc='lower center', ncol=4, fontsize=9, frameon=False)
    fig.suptitle('Any length: which stage-2 search reaches the best objective, per context length (10,000 evaluations each; '
                 'shaded = the lengths the first BO targeted)', fontsize=10)
    fig.tight_layout(rect=(0, 0.1, 1, 0.93)); fig.savefig(f'{FIG}/recent_35_any_length.png', dpi=150, bbox_inches='tight'); plt.close(fig)
# figure 36: why the search scores weights with the AWQ table (finding 69). Llama pool 2607301912, the 120 configs below
# 4.49 GiB, sorted by memory, windows of 10 configs (stride 5, every window drawn -- no memory grouping): the SAME search
# objective (gov_margin_pp128_s32_chat) measured with HQQ weights (what the search used for speed; m_hqq) or with AWQ
# weights (what is deployed), against RULER@16K of the deployed AWQ model.
PH = glob.glob('save/correlation/2607301912_Llama-3.1-8B-Instruct_*_t16384_n200_s0_qs_*')
if PH and os.path.isdir(PH[0] + '/m_hqq'):
    from scipy.stats import kendalltau
    RW = []
    for f in glob.glob(PH[0] + '/m_hqq/result_*.json'):
        h = json.load(open(f)); a = json.load(open(f"{PH[0]}/result_{h['idx']}.json"))
        RW.append((float(a['complexity']['memory']) / 2 ** 30, a['gov_margin_pp128_s32_chat'], h['gov_margin_pp128_s32_chat'],
                   100 * np.mean([v for k, v in a['ruler'].items() if 'time' not in k])))
    RW = np.array(sorted(RW)); WW = [RW[s:s + 10] for s in range(0, len(RW) - 9, 5)]; xm = [w[:, 0].mean() for w in WW]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3)); TM, RM = [], []
    for j, (col, nm, mfc) in ((1, (C_OBJ, 'AWQ-scored (deployed quantizer)', C_OBJ)), (2, (C_GRID, 'HQQ-scored (old search)', 'white'))):
        tau = [kendalltau(-w[:, j], w[:, 3])[0] for w in WW]; reg = [w[:, 3].max() - w[np.argmin(w[:, j]), 3] for w in WW]
        axes[0].plot(xm, tau, '-o', color=col, mfc=mfc, mew=1.5, ms=6, lw=1.4, label=nm); TM = TM + [np.mean(tau)]
        axes[1].plot(xm, reg, '-o', color=col, mfc=mfc, mew=1.5, ms=6, lw=1.4, label=nm); RM = RM + [np.mean(reg)]
    axes[0].set_ylabel('Kendall tau with RULER (higher = better)'); axes[1].set_ylabel('RULER points lost by the pick (lower = better)')
    for ax in axes: ax.set_xlabel('memory (GiB at 16K tokens), window of 10 configs'); ax.grid(alpha=0.3)
    axes[0].set_title(f'ranking quality: mean {TM[0]:.2f} (AWQ) vs {TM[1]:.2f} (HQQ)', fontsize=10)
    axes[1].set_title(f'pick regret: mean {RM[0]:.2f} (AWQ) vs {RM[1]:.2f} (HQQ) points', fontsize=10)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=2, fontsize=9.5, frameon=False)
    fig.suptitle('Same objective, weights by HQQ or AWQ: ranking same-memory configs (Llama, 120 configs, 23 windows)', fontsize=10)
    fig.tight_layout(rect=(0, 0.07, 1, 0.93)); fig.savefig(f'{FIG}/recent_36_awq_vs_hqq_scoring.png', dpi=150, bbox_inches='tight'); plt.close(fig)
# figure 37: the AWQ table (finding 71; numbers pasted). Per layer every scale / clip run_awq can produce, keyed by the bits
# it depends on; a config is built by lookup. Seconds to build one mixed-precision config on a resident GPU model.
TT = [('run AWQ per config', 468, (439, 497)), ('HQQ bank swap', 5.0, None), ('AWQ table lookup', 1.6, None)]
fig, ax = plt.subplots(figsize=(8.5, 3.0))
for i, (k, v, r) in enumerate(TT):
    ax.barh(i, v, 0.55, color=C_OBJ if 'table' in k else C_GRID)
    if r: ax.errorbar(v, i, xerr=[[v - r[0]], [r[1] - v]], fmt='none', ecolor='#0b0b0b', capsize=3)
    ax.text((r[1] if r else v) * 1.15, i, f'{v:g} s' if not r else f'{r[0]}-{r[1]} s', va='center', fontsize=10)
ax.set_xscale('log'); ax.set_xlim(0.5, 3000); ax.set_yticks(range(len(TT))); ax.set_yticklabels([t[0] for t in TT], fontsize=10)
ax.invert_yaxis(); ax.set_xlabel('seconds to build one mixed-precision config (log scale)'); ax.grid(alpha=0.3, axis='x')
ax.set_title('AWQ table: identical to running AWQ (max |diff| 0 on all 288 block tensors), ~290x faster', fontsize=10)
fig.tight_layout(); fig.savefig(f'{FIG}/recent_37_awq_table_cost.png', dpi=150, bbox_inches='tight'); plt.close(fig)
# figure 38: WHY the split fronts win (user 2026-10-12: "add the analysis slide why splitting attn and mlp is better"):
# where the chosen configs put their bits. At every 16K budget, the config the final rule chose from the one-W-front
# product vs from the split-fronts product (gf2_s0_eval.py '_bud_arch'): mean attention-W bits, mean MLP-W bits and
# effective KV bits (absolute, size-weighted). Attention is 19% (Llama) / 13% (Qwen) of the weight parameters, so one
# attention bit costs 0.16 / 0.10 GiB against 0.66 GiB per MLP bit.
if os.path.exists(SC):
    from utils.func import get_net_info
    # 2026-10-13: + the objective-only pick from the split product (dashed): the split makes attention-heavy configs
    # AVAILABLE, the RULER-calibrated choice is what TAKES them (the objective alone stays near the one-front allocation)
    J = json.load(open(SC)); KEY = [('comb proxy|calib', 'one W front', '#3f3e3a', 'white'), ('gf3 proxy ho', 'split, objective-only choice', '#7fb3e8', 'white'),
                                    ('gf3 proxy|calib design', 'split, final (calibrated / one seed) choice', C_OBJ, C_OBJ)]
    ROWS38 = [('attention weight bits', 'att'), ('MLP weight bits', 'mlp'), ('KV bits (effective)', 'kv')]
    fig, axes = plt.subplots(3, 2, figsize=(11.5, 8.2), sharex='col')
    for c, m_ in enumerate(MODELS):
        cfg = json.load(open(CFGF[m_]))[m_]; SH = cfg['linear_shape']; numel = {k: v[0] * v[1] for k, v in SH.items()}
        ATT = [k for k in SH if k.startswith('self_attn')]; MLP = [k for k in SH if k.startswith('mlp')]
        gb = lambda w, G: sum(numel[k] * b for k in G for b in w[k]) / (sum(numel[k] for k in G) * len(w[G[0]]))
        per_bit = {g: sum(numel[k] for k in G) * cfg['n_block'] / 8 / 2 ** 30 for g, G in (('att', ATT), ('mlp', MLP))}
        A = J.get(m_, {}).get('_bud_arch', {})
        for k, nm, col, fc in KEY:
            pts = []
            for b in sorted(A, key=float):
                if not A[b].get(k): continue
                a = json.loads(A[b][k]); ni = get_net_info(a, cfg, {'w': 128, 'k': 128, 'v': 128}, n_token=16384, residual_length=128, attn_sink=8)
                pts.append((float(b), dict(att=gb(a['q']['w'], ATT), mlp=gb(a['q']['w'], MLP), kv=float(ni['eff_kvbits']))))
            for r_, (lab, q) in enumerate(ROWS38):
                axes[r_, c].plot([p[0] for p in pts], [p[1][q] for p in pts], '--o' if 'objective' in nm else '-o', color=col, mfc=fc, mew=1.6,
                                 ms=6.5, lw=1.3, label=nm)
        for r_, (lab, q) in enumerate(ROWS38):
            ax = axes[r_, c]; ax.grid(alpha=0.3)
            if c == 0: ax.set_ylabel(lab, fontsize=9.5)
        axes[0, c].set_title(f"{MODELS[m_]['short']}: 1 attention bit = {per_bit['att']:.2f} GiB, 1 MLP bit = {per_bit['mlp']:.2f} GiB", fontsize=10)
        axes[-1, c].set_xlabel('memory budget (GiB at 16K tokens)')
    axes[0, 0].legend(fontsize=8.5, loc='lower right', frameon=False)
    fig.suptitle('Where the chosen configs put their bits at the same memory (16K, final rule; absolute, size-weighted means)', fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(f'{FIG}/recent_38_split_allocation.png', dpi=150, bbox_inches='tight'); plt.close(fig)
# figure 39: what the split picks gain in the generations (irt_docs.py splitwhy -> split_why.json). Same picks as figure
# 22b (final rule, every 16K budget, held-out seed 0). Top: accuracy on the hard-retrieval tasks (multi-key 2/3,
# multi-value, multi-query, variable tracking); bottom: RULER points lost to a wrong or corrupted value (near-miss copies
# + wrong answers, classified as in finding 233's gen analysis). Absolute values of both picks.
SWJ = '/home1/leesangjun/cpu_jobs/actquant_twin/split_why.json'
if os.path.exists(SWJ):
    SW = json.load(open(SWJ)); HARD = ['niah_multikey_2', 'niah_multikey_3', 'niah_multivalue', 'niah_multiquery', 'ruler_vt']
    KEY = [('one W front', '#3f3e3a', 'white'), ('split', C_OBJ, C_OBJ)]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 6.4), sharex='col')
    for c, m_ in enumerate(MODELS):
        D = SW.get(m_, {})
        for nm, col, fc in KEY:
            pts = sorted((float(b), v[nm]) for b, v in D.items() if nm in v)
            if not pts: continue
            xs = [p[0] for p in pts]
            axes[0, c].plot(xs, [np.mean([p[1]['task'][t] for t in HARD]) for p in pts], '-o', color=col, mfc=fc, mew=1.6, ms=6.5, lw=1.3,
                            label='split attn / MLP fronts' if nm == 'split' else nm)
            axes[1, c].plot(xs, [p[1]['lost']['near-miss'] + p[1]['lost']['wrong'] for p in pts], '-o', color=col, mfc=fc, mew=1.6, ms=6.5, lw=1.3)
        axes[0, c].set_title(MODELS[m_]['short'], fontsize=11); axes[1, c].set_xlabel('memory budget (GiB at 16K tokens)')
        for r_ in range(2): axes[r_, c].grid(alpha=0.3)
    axes[0, 0].set_ylabel('hard-retrieval tasks (%)\nmulti-key, multi-value, var. tracking', fontsize=9)
    axes[1, 0].set_ylabel('points lost to wrong /\ncorrupted values', fontsize=9)
    axes[0, 0].legend(fontsize=9, loc='lower right', frameon=False)
    fig.suptitle('What the split picks gain in RULER@16K generations (same picks as before, held-out seed 0, every budget)', fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(f'{FIG}/recent_39_split_generations.png', dpi=150, bbox_inches='tight'); plt.close(fig)
# figure 40 (2026-10-13, user: "it is not intuitive why split is better"): one budget per model, the two chosen configs
# drawn as their memory (GiB at 16K tokens), split into attention weights / MLP weights / KV cache / the FP16 rest
# (embeddings, LM head, norms). Weight GiB = numel x (bits + 0.25 group-128 scale/zero) / 8; KV = 2 x (memory at 16K -
# memory at 8K); rest = total - the three (identical for both picks, a check). Bits written inside, RULER@16K at the end.
if os.path.exists(SC):
    from utils.func import get_net_info
    J = json.load(open(SC)); EX = [('Qwen2.5-7B-Instruct', '4.025'), ('Llama-3.1-8B-Instruct', '4.706')]
    PART = [('attention weights', C_OBJ), ('MLP weights', '#9a9890'), ('KV cache', C_CAL), ('FP16 rest (embeddings, LM head)', '#e4e2dc')]
    fig, axes = plt.subplots(2, 1, figsize=(12, 5.0))
    for ax, (m_, b) in zip(axes, EX):
        cfg = json.load(open(CFGF[m_]))[m_]; SH = cfg['linear_shape']; numel = {k: v[0] * v[1] for k, v in SH.items()}
        for y, (k, nm) in enumerate((('gf3 proxy|calib design', 'split attn / MLP fronts'), ('comb proxy|calib', 'one W front'))):
            a = json.loads(J[m_]['_bud_arch'][b][k]); w = a['q']['w']
            mem = lambda L: get_net_info(a, cfg, {'w': 128, 'k': 128, 'v': 128}, n_token=L, residual_length=128, attn_sink=8)['memory'] / 2 ** 30
            ni = get_net_info(a, cfg, {'w': 128, 'k': 128, 'v': 128}, n_token=16384, residual_length=128, attn_sink=8)
            gw = lambda p: (sum(numel[n] * (x + 0.25) for n in SH if n.startswith(p) for x in w[n]) / 8 / 2 ** 30,
                            sum(numel[n] * x for n in SH if n.startswith(p) for x in w[n]) / sum(numel[n] * len(w[n]) for n in SH if n.startswith(p)))
            (ga, ba), (gm, bm) = gw('self_attn'), gw('mlp'); kv = 2 * (mem(16384) - mem(8192)); tot = mem(16384)
            seg = [(ga, f'{ba:.1f} b'), (gm, f'{bm:.1f} b'), (kv, f"{float(ni['eff_kvbits']):.1f} b"), (tot - ga - gm - kv, '')]
            x0 = 0
            for (wd, lab), (pn, col) in zip(seg, PART):
                ax.barh(y, wd, left=x0, height=0.62, color=col, edgecolor='white', linewidth=1.5, label=pn if y == 0 else None)
                if lab and wd >= 0.2: ax.text(x0 + wd / 2, y, lab, ha='center', va='center', fontsize=9, color='white')
                elif lab: ax.text(x0 + wd / 2, y + 0.42, lab, ha='center', va='center', fontsize=8.5, color='#333333')   # narrow: above
                x0 += wd
            ax.text(tot + 0.05, y, f"RULER {J[m_]['_budgets'][b][k]:.1f}", va='center', fontsize=10.5, weight='bold' if 'gf3' in k else 'normal')
        ax.set_yticks([0, 1]); ax.set_yticklabels(['split attn / MLP', 'one W front'], fontsize=10); ax.set_xlim(0, 5.5); ax.set_ylim(-0.55, 1.65)
        ax.set_title(f"{MODELS[m_]['short']}, same memory budget {float(b):.2f} GiB", fontsize=10.5); ax.grid(alpha=0.3, axis='x')
    axes[-1].set_xlabel('memory (GiB at 16K tokens); numbers inside = mean bits')
    axes[0].legend(fontsize=8.5, loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=4, frameon=False)
    fig.suptitle('Same memory: a small slice moves from MLP (and KV) to attention, and RULER jumps', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(f'{FIG}/recent_40_same_memory.png', dpi=150, bbox_inches='tight'); plt.close(fig)
# figure 41: what the AWQ table is, ONE layer (finding 71; user 2026-10-14: "just visualize a specific layer"). Llama-3.1-8B
# layer 15, all 108 stored entries, each drawn as a small table keyed by the bits it depends on: scales q.k.v 27 / gate.up 9 /
# down 3 (value = boost of the most salient input channel, largest / median multiplier) and clips v 27 / o 3 / gate 9 /
# up 27 / down 3 (value = share of the weight range kept; reconstructed from the stored clip and the FP weight, >= 99.2% of
# groups on AWQ's 1 - i/20 grid). A real config's bits at this layer (the 4.71 GiB pick) and the 8 cells it reads (orange).
# Data: cpu_jobs/actquant_twin/awq_table_layer.py -> awqviz/<model>_layer15_table.json (numpy only, ~1 min).
TJ41 = '/home1/leesangjun/cpu_jobs/actquant_twin/awqviz/Llama-3.1-8B-Instruct_layer15_table.json'
if os.path.exists(TJ41) and os.path.exists(f'{AT}/stage2_candidates_m_rot_s1_a100_m_rot_a100.json'):
    from matplotlib.patches import Rectangle
    from matplotlib.colors import LinearSegmentedColormap
    C41, INK, MUTED = '#eb6834', '#2b2b28', '#6b6a65'
    TJ = json.load(open(TJ41))
    m41, b41, L0 = 'Llama-3.1-8B-Instruct', '4.706', TJ['layer']
    a41 = json.loads(json.load(open(f'{AT}/stage2_candidates_m_rot_s1_a100_m_rot_a100.json'))[m41]['_bud_arch'][b41]['gf3 proxy|calib design'])
    LIN41 = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']; SHORT = ['q', 'k', 'v', 'o', 'gate', 'up', 'down']
    cb = {s_: a41['q']['w'][('self_attn.' if i_ < 4 else 'mlp.') + n][L0] for i_, (s_, n) in enumerate(zip(SHORT, LIN41))}
    B = (2, 3, 4)
    CM_S = LinearSegmentedColormap.from_list('s41', ['#f2f6fc', '#2a6fc4']); CM_C = LinearSegmentedColormap.from_list('c41', ['#f4f3ef', '#8a8780'])
    # groups: (label, key linears, value dict key prefix, row) ; values: scale boost (x) / clip range kept (%)
    GS = [('q·k·v input', ('q', 'k', 'v'), 'qkv'), ('gate·up input', ('gate', 'up'), 'gateup'), ('down input', ('down',), 'down')]
    GC = [('v', ('q', 'k', 'v'), 'v_proj'), ('o', ('o',), 'o_proj'), ('gate', ('gate', 'up'), 'gate_proj'), ('up', ('gate', 'up', 'down'), 'up_proj'),
          ('down', ('down',), 'down_proj')]
    CS = 1.0                                                                  # cell size (data units)


    def grid41(ax, x0, y0, key, val, fmt, cmap, lo, hi):
        """draw one group: rows = bits of key[0] (if >1 linear), columns = bits of the rest; returns width."""
        combos = list(itertools.product(B, repeat=len(key)))
        nr = 3 if len(key) > 1 else 1; nc = len(combos) // nr
        for n, c in enumerate(combos):
            r_, c_ = (n // nc, n % nc) if nr == 3 else (0, n)
            v = val[''.join(map(str, c))]; f_ = (v - lo) / (hi - lo)
            x, y = x0 + c_ * CS, y0 + r_ * CS
            ax.add_patch(Rectangle((x, y), CS * 0.94, CS * 0.9, color=cmap(f_), lw=0))
            ax.text(x + 0.47 * CS, y + 0.45 * CS, fmt(v), ha='center', va='center', fontsize=8.5, color='white' if f_ > 0.6 else INK)
            if c == tuple(cb[k] for k in key):
                ax.add_patch(Rectangle((x - 0.05, y - 0.05), CS * 1.04, CS * 1.0, fill=False, ec=C41, lw=2.8, zorder=5))
        # labels: rows = first linear; columns = remaining linears (two levels for 9 columns)
        if nr == 3:
            for r_, b in enumerate(B): ax.text(x0 - 0.15, y0 + (r_ + 0.45) * CS, f'{key[0]} {b}', ha='right', va='center', fontsize=8.5, color=INK)
        else:
            ax.text(x0 - 0.15, y0 + 0.45 * CS, key[0], ha='right', va='center', fontsize=8.5, color=INK)
        rest = key[1:] if nr == 3 else key
        if len(rest) == 2:
            for g_, b in enumerate(B):
                ax.text(x0 + (3 * g_ + 1.47) * CS, y0 - 0.75, f'{rest[0]} {b}', ha='center', va='bottom', fontsize=8.5, color=INK)
                ax.plot([x0 + 3 * g_ * CS + 0.1, x0 + (3 * g_ + 2.94) * CS - 0.1], [y0 - 0.72] * 2, color=MUTED, lw=0.8)
            for c_ in range(nc): ax.text(x0 + (c_ + 0.47) * CS, y0 - 0.12, f'{B[c_ % 3]}', ha='center', va='bottom', fontsize=8.5, color=MUTED)
            ax.text(x0 - 0.15, y0 - 0.12, rest[1], ha='right', va='bottom', fontsize=8.5, color=MUTED)
        else:
            for c_, b in enumerate(B): ax.text(x0 + (c_ + 0.47) * CS, y0 - 0.12, f'{b}', ha='center', va='bottom', fontsize=8.5, color=MUTED)
            if nr == 3: ax.text(x0 - 0.15, y0 - 0.12, rest[0], ha='right', va='bottom', fontsize=8.5, color=MUTED)
        return nc * CS


    fig = plt.figure(figsize=(13.3, 6.1)); ax = fig.add_axes([0.0, 0.0, 1.0, 1.0]); ax.set_xlim(0, 40); ax.set_ylim(18.35, 0); ax.axis('off')
    X0 = 1.9; GAP = 2.4
    # (a) the config at this layer
    ax.text(0.3, 0.55, f'(a) a config at layer {L0}', fontsize=11.5, color=INK, va='center')
    ax.text(0.3, 1.35, 'Llama-3.1-8B, the 4.71 GiB pick', fontsize=9, color=MUTED, va='center')
    for i_, s_ in enumerate(SHORT):
        x = 9.0 + i_ * 2.75
        ax.add_patch(Rectangle((x, 0.2), 2.5, 1.3, fill=False, ec=INK, lw=1.2))
        ax.text(x + 1.25, 0.85, f'{s_} {cb[s_]}-bit', ha='center', va='center', fontsize=10, color=INK)
    ax.text(9.0 + 7 * 2.75 + 0.2, 0.85, '→ it reads the 8 orange cells below', fontsize=10.5, color=C41, va='center')
    # (b) scales
    y1 = 6.1
    ax.text(0.3, 2.55, f'(b) the AWQ table at layer {L0}: 108 stored entries = every bit combination each AWQ output depends on', fontsize=11.5, color=INK, va='center')
    ax.text(0.3, y1 - 2.45, 'AWQ scales, 39 entries', fontsize=10.5, color=INK, va='center', weight='bold')
    ax.text(7.3, y1 - 2.45, 'value = boost of the most salient input channel (largest ÷ median multiplier)', fontsize=9, color=MUTED, va='center')
    XC, x = {}, X0
    for nm, key, pre in GC:
        XC[nm] = x; x += 3 ** len(key) // (3 if len(key) > 1 else 1) * CS + GAP
    sv = TJ['scale']; slo, shi = 1.0, max(sv.values())
    for (nm, key, pre), xs in zip(GS, ('v', 'gate', 'down')):
        val = {k.split('_')[1]: v for k, v in sv.items() if k.startswith(pre + '_')}
        ax.text(XC[xs], y1 - 1.55, f'{nm} · {3 ** len(key)}', fontsize=9.5, color=INK, va='bottom')
        grid41(ax, XC[xs], y1, key, val, lambda v: f'×{v:.1f}', CM_S, slo, shi)
    ax.text(XC['o'], y1 + 0.45, 'none for o\n(GQA model)', fontsize=8.5, color=MUTED, va='center')
    # (c) clips
    y2 = 12.55
    ax.text(0.3, y2 - 2.45, 'AWQ clips, 69 entries', fontsize=10.5, color=INK, va='center', weight='bold')
    ax.text(7.3, y2 - 2.45, 'value = share of the weight range kept after clipping', fontsize=9, color=MUTED, va='center')
    cv = TJ['clip']; x = X0
    for nm, key, pre in GC:
        val = {k.split('_')[-1]: v for k, v in cv.items() if k.startswith(pre + '_')}
        ax.text(x, y2 - 1.55, f'{nm} · {3 ** len(key)}', fontsize=9.5, color=INK, va='bottom')
        x += grid41(ax, x, y2, key, val, lambda v: f'{100 * v:.0f}%', CM_C, 0.6, 1.0) + GAP
    ax.text(0.3, 16.4, 'Rows / columns = the bits of the linears an entry depends on (q, k, v share one input, so their scale is searched jointly). '
            'The values change with the bits, so every combination is stored.', fontsize=9.5, color=MUTED, va='center')
    ax.text(0.3, 17.55, 'Built once per model for all 32 layers (~1.4 GPU-h, 2.3 GB). Assembling a config = reading its 8 cells per layer: 1.6 s, '
            'identical to running AWQ (439–497 s).', fontsize=10.5, color=INK, va='center')
    fig.savefig(f'{FIG}/recent_41_awq_table.png', dpi=150); plt.close(fig)
# figure 42: any length, on HELD-OUT documents (findings 241 / 242; user 2026-10-13: "the 2nd search should handle arbitrary
# length and memory"). Every budget at seven lengths (16 / 64 / 128K = the fixed-target BO's own targets, 4 / 32 / 256K / 1M
# = nobody's): best held-out objective among each search's top-3 in the budget box, relative to the shared seed archive
# (%; lower = better). arms_ho_budgets*.json (scratchpad arms_pb.py / arms_pbx.py).
AH = [f'/home1/leesangjun/cpu_jobs/actquant_twin/arms_ho_budgets{x}.json' for x in ('', '_x')]
if all(os.path.exists(f) for f in AH):
    HB = {}
    for f in AH:
        for m_, d in json.load(open(f)).items(): HB.setdefault(m_, {}).update(d)
    LS42 = ['4096', '16384', '32768', '65536', '131072', '262144', '1048576']
    ST42 = [('BO', 'BO, fixed targets 16/64/128K', '#3f3e3a', '-', 'white'), ('BO-span', 'BO over 1K-1M', C_CAL, '--', 'white'),
            ('rand', 'random (L, M) targets (chosen)', C_OBJ, '-', C_OBJ)]
    fig, axes = plt.subplots(2, 7, figsize=(19, 6.0))
    for r_, m_ in enumerate(MODELS):
        for c, L in enumerate(LS42):
            ax = axes[r_, c]; d = HB.get(m_, {}).get(L)
            if not d: ax.axis('off'); continue
            xs = [float(b) for b in d['budgets']]
            for k, lab, col, ls, fc in ST42:
                ax.plot(xs, d['rel'][k], ls, color=col, marker='o', ms=4, mfc=fc, lw=1.3, label=lab)
            ax.axhline(0, color='#bbbbbb', lw=0.8); ax.grid(alpha=0.3)
            tgt = L in ('16384', '65536', '131072')
            ax.set_title(f"{MODELS[m_]['short']} @ {int(L) // 1024}K" + (' (BO target)' if tgt else ''), fontsize=9,
                         color='#555555' if tgt else '#0b0b0b')
            lo_, hi_ = np.nanpercentile(np.r_[[v for k, *_ in ST42 for v in d['rel'][k]]], [2, 98]); ax.set_ylim(min(lo_, -1) - 2, max(hi_, 1) + 2)
            if c == 0: ax.set_ylabel('held-out objective vs seed (%)\nlower = better', fontsize=9)
            if r_ == 1: ax.set_xlabel('budget (GiB at that length)', fontsize=8)
            ax.tick_params(labelsize=7.5)
    h_, l_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(h_, l_, loc='lower center', ncol=3, fontsize=10, frameon=False)
    fig.suptitle('Any length, held-out documents, every budget: fixed-target BO fails away from its targets (Llama 4K, Qwen 1M); '
                 'random (L, M) targets never clearly worse', fontsize=10.5)
    fig.tight_layout(rect=(0, 0.06, 1, 0.94)); fig.savefig(f'{FIG}/recent_42_any_length_heldout.png', dpi=150, bbox_inches='tight'); plt.close(fig)
print('wrote', *[f for f in sorted(os.listdir(FIG)) if f.startswith('recent_')])
_figs_oct16()
