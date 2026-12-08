# 11-28 (zero GPU) the fail_types.py mechanism on a SECOND family: LongBench-E (hotpotqa / 2wikimqa / passage_count / passage_retrieval_en,
# 16K seed 0, m_lbenv_pro on A100; FP16 A100 reference m_lbenv_a100). Qwen3 pool configs with LBE; equal-memory (1 %) pairs J calls tied
# (|ln J ratio| <= 0.05); per task: score, ln(answer tokens / FP16's on the same item), share of answers identical to FP16's; origin correlation
# of pair differences with part differences, config bootstrap (* = CI excludes 0).
import os, sys, json, csv, types, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
src = open('tests/analysis/dopt_design.py').read(); exec(src[src.index('from utils.func import get_net_info'):src.index('B = [')])
LT = ('hotpotqa', '2wikimqa', 'passage_count', 'passage_retrieval_en')
J = {(x['dir'], str(x['idx'])): np.mean(x['src']['chat:gov_report']['jsd']) for x in map(json.loads, open(f'save/multimetric/{m}.jsonl'))}
FP = f'save/awq_table/2611262340_{m}_{T}_fp16ref/m_lbenv_a100/longbench_e_0/pred_e'
F = {t: {x['input_sha256']: (x['generated_tokens'], x['pred'].strip()) for x in map(json.loads, open(f'{FP}/{t}.jsonl')) if 'score' in x} for t in LT}
rows, seen = [], set()
for D in (f'save/awq_table/2611241930_{m}_{T}_nvbed', f'save/awq_table/2611250100_{m}_{T}_dopt', f'save/awq_table/2611250200_{m}_{T}_selm_prbf'):
    for r in csv.DictReader(open(D + '/archs.csv')):
        a = json.loads(r['arch_json']); k = key(a)
        if k in seen or (D, r['idx']) not in J or (r.get('who') or '').startswith(('knap', 'grid')): continue
        fs = [f'{D}/m_lbenv_pro/longbench_e_{r["idx"]}/pred_e/{t}.jsonl' for t in LT]
        if not all(os.path.exists(f) for f in fs): continue
        seen.add(k); row = {}
        for t, f in zip(LT, fs):
            X = [x for x in map(json.loads, open(f)) if 'score' in x and x['input_sha256'] in F[t]]
            row[f'{t[:9]}_score'] = 100 * np.mean([float(x['score']) for x in X])
            row[f'{t[:9]}_lnlen'] = np.mean([np.log((x['generated_tokens'] + 1) / (F[t][x['input_sha256']][0] + 1)) for x in X])
            row[f'{t[:9]}_same'] = 100 * np.mean([x['pred'].strip() == F[t][x['input_sha256']][1] for x in X])
        p = parts(a); rows.append(dict(mem=mem(a), lnJ=np.log(J[(D, r['idx'])]), attW=p[0], mlpW=p[1], Kb=p[2], Vb=p[3], Kk=p[4], Vk=p[5], **row))
n = len(rows); V = {k: np.array([r[k] for r in rows]) for k in rows[0]}
pr = [(i, j) for i in range(n) for j in range(i + 1, n) if abs(V['mem'][i] - V['mem'][j]) / V['mem'][i] < 0.01 and abs(V['lnJ'][i] - V['lnJ'][j]) <= 0.05]
A, B = np.array(pr).T; print(f'== {m}: {n} configs with LBE; {len(pr)} equal-memory J-tied pairs')
oc = lambda x, y: (x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum() + 1e-12); rng = np.random.default_rng(0)
for c in [k for k in rows[0] if k.endswith(('_score', '_lnlen', '_same'))]:
    dy = V[c][A] - V[c][B]; s = f'  {c:16s} pool mean {V[c].mean():+7.2f} rms d {np.sqrt((dy ** 2).mean()):6.2f} |'
    for q in ('attW', 'mlpW', 'Kb', 'Vb', 'Kk', 'Vk'):
        dx = V[q][A] - V[q][B]; bs = []
        for _ in range(300):
            w = np.bincount(rng.integers(0, n, n), minlength=n); ww = np.sqrt(w[A] * w[B]); bs.append(oc(dx * ww, dy * ww))
        lo, hi = np.percentile(bs, [2.5, 97.5]); s += f' {q} {oc(dx, dy):+.2f}{"*" if lo > 0 or hi < 0 else " "}'
    print(s)
