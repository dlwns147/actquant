# 11-27 (zero GPU) SAMPLE-SURPRISAL GAP S = E_{y~q}[-log p(y)] - H(p) = KL(q||p) + H(q) - H(p): how surprised FP16 is, beyond its own
# uncertainty, by what the compressed model would emit -- a one-step on-policy fidelity computed from the same teacher-forced pass as J
# (stored kl_qp and dH; no extra cost). Derived, not tuned: it is the excess FP16 log loss of the compressed model's next-token law.
# It contains the entropy gap, whose part prices match RULER / LBE on all three models (price_rot, price_by_bench), plus the reverse KL.
# Judged as every reading: equal-memory agreement with RULER (3 pools) and LBE (Qwen3), minus J, config bootstrap; and its price vector.
import numpy as np, json, os, csv, sys, types, hashlib
src = open('tests/analysis/mm_read.py').read(); exec(src[:src.index('R = {n: read')])
_f = feats
def feats(x):
    o = _f(x); s = x['src']['chat:gov_report']; S_ = float(np.mean(np.array(s['kl_qp']) + np.array(s['dH'])))
    o = {'J': o['J'], 'reverse KL': o['reverse KL'], 'entropy gap (signed)': o['entropy gap (signed)'], 'surprisal gap S': S_, 'ln S+': float(np.log(max(S_, 1e-6))), '_srcs': o['_srcs']}
    return o
for nm, rows in (('Qwen2.5', rot('Qwen2.5-7B-Instruct', '2609280220')), ('Qwen3', qwen3()), ('Llama', rot('Llama-3.1-8B-Instruct', '2609281800'))):
    vals = np.array([r[2]['surprisal gap S'] for r in rows]); print(f'-- {nm}: S range {vals.min():+.4f}..{vals.max():+.4f} (negative = compressed sharper than FP16 on its own mode)')
    read(nm, rows)
