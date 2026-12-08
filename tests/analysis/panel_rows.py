# 12-01 ORACLE-PROBE PANEL: list (dir, idx) of every verdict-scored Qwen3 arm config differing from s0le at budgets b = 0, 3, 4, 6 (+ s0le itself).
import os, sys, json, types
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
os.environ['M'] = 'Qwen3-8B'; vl = open('tests/analysis/verdict_len.py').read(); exec(vl[vl.index('import os'):vl.index('P = []')])
A['cpf'] = (f'save/awq_table/2611301900_{m}_{TAG}_cpfpick', lambda i: i)
out = []
for b in (0, 3, 4, 6):
    a0, _ = arch(S0[0], b); out.append((S0[0], b, 's0le'))
    for nm, (D, f) in A.items():
        if not os.path.exists(D + '/archs.csv'): continue
        a, r = arch(D, f(b))
        if a is None or key(a) == key(a0) or (r.get('same_as_s0le') == 'True') or items(D, f(b)) is None: continue
        out.append((D, f(b), nm))
json.dump(out, open('save/rule/panel_rows.json', 'w')); print(len(out)); [print(b, nm, D.split('_')[-1]) for D, b, nm in out]
