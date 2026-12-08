# 11-24: our fair selection (s0le: lowest J with memory <= b from the plain-J stage-2 archive) vs the GRID baseline per budget, same
# 8-family macro and item-bootstrap verdict as rashomon_verdict.py; Wilcoxon over budgets. Usage: M=<m> python3 tests/analysis/vs_grid.py
import io, contextlib, numpy as np
from scipy.stats import wilcoxon
src = open('tests/analysis/rashomon_verdict.py').read().split("pts = {}; diffs = {}")[0]
with contextlib.redirect_stdout(io.StringIO()): exec(src)
d = []
for i, b in enumerate(B):
    s, g = rows('s0le', i), rows('grid', i); ms, mg = macro(s), macro(g)
    if ms is None or mg is None: print(f'  {b}: n/a'); continue
    v = verdict(s, g); d.append(ms - mg); print(f'  {b}: ours {ms:.2f} grid {mg:.2f} diff {ms - mg:+.2f} {v[0]}')
print(f'{m}: ours vs grid over {len(d)} budgets: median {np.median(d):+.2f}, Wilcoxon p {wilcoxon(d).pvalue:.3f}')
