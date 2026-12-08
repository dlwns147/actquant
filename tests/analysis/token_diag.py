# 11-26 OUTPUT-LEVEL DIAGNOSIS of ours (s0le) vs knapsack-FP16 on the 8-family verdict, beyond accuracy (goal: 'analyze the results
# with tokens, logits or other clues'). Diagnosis only: nothing here chooses or calibrates the method.
# Per budget x family, items matched by input hash across ours / knapsack / the unquantized FP16 run (axis_impact idx 0, same A100 type):
#   score difference; FIDELITY = similarity of the generated text to FP16's (difflib ratio on whitespace tokens: 1 = FP16's text);
#   flips: items FP16 solves that one config keeps and the other loses; failure types of lost items: EMPTY / REPEAT (>= 30 % of
#   4-grams repeated) / LENGTH (generated length < 0.5 x or > 2 x FP16's) / OTHER (fluent but different answer).
# Usage: M=Qwen3-8B python3 tests/analysis/token_diag.py
import os, json, glob, csv, difflib, numpy as np
m = os.environ.get('M', 'Qwen3-8B'); T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; B_ = 'save/awq_table'
FAMH = {'Recall': ['json_kv', 'ruler_niah_mk_2', 'ruler_niah_mk_3', 'ruler_niah_mv'], 'RAG': ['kilt_nq', 'kilt_triviaqa', 'kilt_hotpotqa', 'kilt_popqa'],
        'Re-rank': ['msmarco_rerank_psg'], 'ICL': ['icl_trec_coarse', 'icl_trec_fine', 'icl_banking77', 'icl_clinic150', 'icl_nlu']}
FAML = {'single-doc QA': ['qasper', 'multifieldqa_en', 'narrativeqa'], 'few-shot': ['triviaqa', 'trec', 'samsum'], 'summarization': ['qmsum', 'gov_report', 'multi_news'], 'code': ['lcc', 'repobench-p']}
def rd(f):
    if not os.path.exists(f): return {}
    out = {}
    for l in open(f):
        try: x = json.loads(l)
        except ValueError: continue
        k = x.get('input_sha256') or x.get('_id') or x.get('id'); out[k] = x
    return out
def item(D, i, fam, t):
    if fam in FAMH: return rd(f'{D}/m_helmet50_a100/helmet_{i}_len16384/{t}.jsonl')
    return rd(f'{D}/m_lb16k_a100/longbench_{i}/pred/{t}.jsonl')
def txt(x): return (x.get('output') if x.get('output') is not None else x.get('pred') or x.get('prediction') or '') or ''
def sc(x):
    for k in ('score', 'f1', 'rouge', 'acc'):
        if k in x and isinstance(x[k], (int, float)): return float(x[k])
    return None
def rep4(s):
    w = s.split(); g = [tuple(w[j:j + 4]) for j in range(len(w) - 3)]; return 0.0 if not g else 1 - len(set(g)) / len(g)
def sim(a, b): return difflib.SequenceMatcher(None, a.split()[:300], b.split()[:300], autojunk=False).ratio()
def ftype(x, f):
    o = txt(x); lo, lf = len(o.split()), max(len(txt(f).split()), 1)
    if not o.strip(): return 'EMPTY'
    if rep4(o) >= 0.3 and rep4(txt(f)) < 0.3: return 'REPEAT'
    if lo < 0.5 * lf or lo > 2 * lf: return 'LENGTH'
    return 'OTHER'
OURS = f'{B_}/2611231600_{m}_{T}_s0le'; KN = f'{B_}/2611101700_{m}_{T}_finals'; FP = f'{B_}/2611050500_{m}_axis_impact'
Bs = [r['budget'] for r in csv.DictReader(open(OURS + '/archs.csv'))][:10]
print(f'== {m}: ours (s0le) vs knapsack-FP16, items matched with the FP16 run; fidelity = text similarity to FP16 output (1 = identical)')
tot = {}
for i, b in enumerate(Bs):
    print(f'-- budget {b}')
    for fam, ts in {**FAMH, **FAML}.items():
        s_o, s_k, f_o, f_k, fl_o, fl_k, ty = [], [], [], [], 0, 0, {'o': {}, 'k': {}}
        for t in ts:
            O, K, F = item(OURS, i, fam, t), item(KN, 2 * i + 1, fam, t), item(FP, 0, fam, t)
            for k_ in set(O) & set(K) & set(F):
                o, kk, f = O[k_], K[k_], F[k_]; so, sk, sf = sc(o), sc(kk), sc(f)
                if so is None or sk is None or sf is None: continue
                s_o.append(so); s_k.append(sk); f_o.append(sim(txt(o), txt(f))); f_k.append(sim(txt(kk), txt(f)))
                if sf > 0.5 and so > 0.5 >= sk: fl_o += 1; ty['k'][ftype(kk, f)] = ty['k'].get(ftype(kk, f), 0) + 1
                if sf > 0.5 and sk > 0.5 >= so: fl_k += 1; ty['o'][ftype(o, f)] = ty['o'].get(ftype(o, f), 0) + 1
        if not s_o: print(f'   {fam:14s} no matched items'); continue
        d = 100 * (np.mean(s_o) - np.mean(s_k)); df = np.mean(f_o) - np.mean(f_k)
        rg = np.random.default_rng(0); n = len(f_o); fo, fk = np.array(f_o), np.array(f_k)
        bs = [np.mean(fo[j] - fk[j]) for j in (rg.integers(0, n, n) for _ in range(1000))]; lo, hi = np.percentile(bs, [2.5, 97.5])
        tot.setdefault(fam, []).append((d, df))
        print(f'   {fam:14s} n {n:3d} | score ours-knap {d:+6.2f} | fidelity ours {np.mean(f_o):.3f} knap {np.mean(f_k):.3f} diff {df:+.3f} [{lo:+.3f}, {hi:+.3f}] | '
              f'FP16-solved items lost only by knap {fl_o} {ty["k"]}, only by ours {fl_k} {ty["o"]}')
print('== across budgets: sign agreement of score difference and fidelity difference per family (does text fidelity to FP16 track the verdict?)')
for fam, L in tot.items():
    a = np.array(L); ok = a[:, 0] != 0
    print(f'   {fam:14s} budgets {len(a)} | corr(score diff, fidelity diff) {np.corrcoef(a[:, 0], a[:, 1])[0, 1]:+.2f} | same sign {np.mean(np.sign(a[ok, 0]) == np.sign(a[ok, 1])):.2f}')
