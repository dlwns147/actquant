"""E-0062 write-up analysis (exec_3): per task x cap: gs15 ranking, Spearman/Kendall vs A100, accuracy spread,
item-bootstrap SE of paired accuracy differences (noise floor), rank correlation of every prereg score (J_gov, J_wiki;
plus recorded top-1 agreement and memory_bytes) with gs15 accuracy, mean signals vs accuracy, and J-misordered pairs with
failure-type differences and example items. Reads results/{outputs.jsonl,metrics.json}; writes results/analysis.json/.md.
  python3 code/analyze.py"""
import collections, json, random, itertools
import numpy as np
from scipy.stats import spearmanr, kendalltau
R = 'results'
TASKS = ['json_kv', 'kilt_nq', 'kilt_triviaqa', 'kilt_hotpotqa', 'icl_banking77', 'icl_clinic150']
CF = json.load(open(f'{R}/inputs/cfgs.json')); BUD = {c['name']: c['budget'] for c in CF}
M = json.load(open(f'{R}/metrics.json')); J = M['J']
rows = collections.defaultdict(dict)  # (cfg, task) -> cluster -> row
for l in open(f'{R}/outputs.jsonl'):
    r = json.loads(l); rows[(r['cfg'], r['task'])][r['cluster']] = r
cfgs = M['configs']
CAPS = {'all': [c for c in cfgs if c != 'fp16'], '5.155': [c for c in cfgs if BUD[c] == '5.155'],
        '5.762': [c for c in cfgs if BUD[c] == '5.762']}
SCORES = {'J_gov': lambda c: -J[c]['J_gov'], 'J_wiki': lambda c: -J[c]['J_wiki'],
          'top1_gov': lambda c: J[c]['top1_agree_gov'], 'top1_wiki': lambda c: J[c]['top1_agree_wiki'],
          'memory': lambda c: J[c]['memory_bytes']}  # sign: higher = predicted better
rng = np.random.default_rng(0); B = 2000

def acc(c, t, a100=False):
    v = [r['a100_score' if a100 else 'score'] for r in rows[(c, t)].values()]
    v = [x for x in v if x is not None]; return sum(v) / len(v) if v else None

def mat(t, cs):
    cl = sorted(rows[(cs[0], t)]); return np.array([[rows[(c, t)][k]['score'] for k in cl] for c in cs]), cl

def fmt(x, d=2): return '—' if x is None or (isinstance(x, float) and np.isnan(x)) else f'{x:.{d}f}'

out = {}; md = []
for t in TASKS:
    for cap, cs in CAPS.items():
        S, cl = mat(t, cs); a = S.mean(1); n = S.shape[1]
        a100 = [acc(c, t, True) for c in cs]
        sp = spearmanr(a, a100).correlation; kt = kendalltau(a, a100).correlation
        idx = rng.integers(0, n, (B, n)); boot = S[:, idx].mean(2)  # cfg x B
        ses = [np.std(boot[i] - boot[j]) for i, j in itertools.combinations(range(len(cs)), 2)]
        diffs = [abs(a[i] - a[j]) for i, j in itertools.combinations(range(len(cs)), 2)]
        cor = {}
        for s, f in SCORES.items():
            x = [f(c) for c in cs]
            cor[s] = dict(spearman=spearmanr(x, a).correlation, kendall=kendalltau(x, a).correlation)
        # mean signals vs accuracy
        sig = {}
        for k in ['gold_lp', 'decision_margin']:
            mv = []
            for c in cs:
                v = [r[k] for r in rows[(c, t)].values() if r.get(k) is not None]; mv.append(np.mean(v) if v else np.nan)
            sig[k] = spearmanr(mv, a, nan_policy='omit').correlation
        o = dict(n_cfgs=len(cs), acc_min=float(a.min()), acc_max=float(a.max()), acc_sd=float(a.std(ddof=1)),
                 spearman_vs_a100=sp, kendall_vs_a100=kt, boot_se_diff_median=float(np.median(ses)),
                 boot_se_diff_range=[float(min(ses)), float(max(ses))],
                 frac_pairs_diff_gt_2se=float(np.mean([d > 2 * s for d, s in zip(diffs, ses)])),
                 score_vs_acc=cor, signal_vs_acc=sig,
                 rank_gs15=[(c, float(x)) for c, x in sorted(zip(cs, a), key=lambda z: -z[1])])
        out[f'{t}|{cap}'] = o

# J-misordered pairs: same cap, J_gov says A better (lower J) but gs15 accuracy of B exceeds A by > 2 bootstrap SE
pairs = {}
for t in TASKS:
    cand = []
    for cap in ['5.155', '5.762']:
        cs = CAPS[cap]; S, cl = mat(t, cs); idx = rng.integers(0, S.shape[1], (B, S.shape[1]))
        for i, j in itertools.permutations(range(len(cs)), 2):
            A, Bc = cs[i], cs[j]
            if J[A]['J_gov'] < J[Bc]['J_gov'] and S[j].mean() > S[i].mean():
                d = S[j] - S[i]; se = np.std(d[idx].mean(1))
                if d.mean() > 2 * se:
                    cand.append((float(d.mean() / se), A, Bc, cap, float(d.mean()), float(se)))
    cand.sort(reverse=True); sel = []
    for z, A, Bc, cap, d, se in cand:
        if any(A in p['pair'] or Bc in p['pair'] for p in sel): continue
        fa = collections.Counter(r['failure'] for r in rows[(A, t)].values())
        fb = collections.Counter(r['failure'] for r in rows[(Bc, t)].values())
        ex = []
        for k in sorted(rows[(A, t)]):
            ra, rb = rows[(A, t)][k], rows[(Bc, t)][k]
            if ra['score'] < rb['score'] and len(ex) < 2:
                ex.append(dict(cluster=k, answer=ra['answer'], out_A=ra['output'][:90], fail_A=ra['failure'],
                               gold_lp_A=ra.get('gold_lp'), out_B=rb['output'][:90], gold_lp_B=rb.get('gold_lp'),
                               dm_A=ra.get('decision_margin'), dm_B=rb.get('decision_margin')))
        gen = lambda c: float(np.mean([r['generated_tokens'] for r in rows[(c, t)].values()]))
        sel.append(dict(pair=[A, Bc], cap=cap, J_gov=[J[A]['J_gov'], J[Bc]['J_gov']], J_wiki=[J[A]['J_wiki'], J[Bc]['J_wiki']],
                        acc=[acc(A, t), acc(Bc, t)], diff=d, se=se, z=z, fail_A=dict(fa), fail_B=dict(fb),
                        gen_tokens=[gen(A), gen(Bc)], examples=ex))
        if len(sel) == 3: break
    pairs[t] = dict(n_misordered_sig=len(cand), shown=sel)

json.dump(dict(per_task_cap=out, j_misordered=pairs), open(f'{R}/analysis.json', 'w'), indent=1, default=float)

# markdown
md.append('| task | cap | n | acc min–max (sd) | Spearman / Kendall vs A100 | boot SE of paired diff, median [range] | pairs |d|>2SE | ρ(−J_gov) | ρ(−J_wiki) | ρ(top1_gov) | ρ(memory) | ρ(mean gold_lp) | ρ(mean dec. margin) |')
md.append('|' + '---|' * 14)
for k, o in out.items():
    t, cap = k.split('|'); c = o['score_vs_acc']; s = o['signal_vs_acc']
    md.append(f"| {t} | {cap} | {o['n_cfgs']} | {o['acc_min']:.2f}–{o['acc_max']:.2f} ({o['acc_sd']:.3f}) | "
              f"{fmt(o['spearman_vs_a100'])} / {fmt(o['kendall_vs_a100'])} | {o['boot_se_diff_median']:.3f} "
              f"[{o['boot_se_diff_range'][0]:.3f}, {o['boot_se_diff_range'][1]:.3f}] | {o['frac_pairs_diff_gt_2se']:.2f} | "
              f"{fmt(c['J_gov']['spearman'])} | {fmt(c['J_wiki']['spearman'])} | {fmt(c['top1_gov']['spearman'])} | "
              f"{fmt(c['memory']['spearman'])} | {fmt(s['gold_lp'])} | {fmt(s['decision_margin'])} |")
md.append('\nKendall tau of the scores vs gs15 accuracy:\n')
md.append('| task | cap | −J_gov | −J_wiki | top1_gov | top1_wiki | memory |'); md.append('|' + '---|' * 7)
for k, o in out.items():
    t, cap = k.split('|'); c = o['score_vs_acc']
    md.append(f"| {t} | {cap} | " + ' | '.join(fmt(c[s]['kendall']) for s in SCORES) + ' |')
md.append('\nRanking (gs15 accuracy, cap all, top 5 / bottom 5):\n')
for t in TASKS:
    r = out[f'{t}|all']['rank_gs15']
    md.append(f"- {t}: top " + ', '.join(f'{c} {a:.2f}' for c, a in r[:5]) + ' … bottom ' + ', '.join(f'{c} {a:.2f}' for c, a in r[-5:]))
md.append('\nJ_gov-misordered pairs (same cap; J says A better, B more accurate by > 2 paired bootstrap SE):\n')
for t, p in pairs.items():
    md.append(f"- **{t}**: {p['n_misordered_sig']} significant misordered ordered pairs")
    for s in p['shown']:
        md.append(f"  - A={s['pair'][0]} (J_gov {s['J_gov'][0]:.4f}, acc {s['acc'][0]:.2f}) vs B={s['pair'][1]} (J_gov {s['J_gov'][1]:.4f}, acc {s['acc'][1]:.2f}), "
                  f"cap {s['cap']}, diff {s['diff']:.2f} ± {s['se']:.3f}; failures A {s['fail_A']} / B {s['fail_B']}; gen tokens {s['gen_tokens'][0]:.1f} / {s['gen_tokens'][1]:.1f}")
        for e in s['examples']:
            md.append(f"    - gold {e['answer']!r}: A {e['out_A']!r} ({e['fail_A']}, gold_lp {fmt(e['gold_lp_A'])}, dm {fmt(e['dm_A'])}) | B {e['out_B']!r} (gold_lp {fmt(e['gold_lp_B'])}, dm {fmt(e['dm_B'])})")
open(f'{R}/analysis.md', 'w').write('\n'.join(md) + '\n')
print('ok')
