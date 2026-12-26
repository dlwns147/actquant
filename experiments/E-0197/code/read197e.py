"""read197e.py (host): = read197d.py with the bins by the COMPLETED ANSWER of the original (partner p7, frozen before its second run was in; this one is told first). Text of read197d.py: user 12-26 18:33 + partner p6: AL - PF split by how long the uncompressed original needs (ref130_{1,2}, cap 16,384; bin = the later close of its two runs), natural first. Written before any grade of the second seed and before the original's texts were in; the frozen verdict of read197b.py stays beside it.
RULE: main group = items the original has answered by 8,192 in both runs (it fits the budget itself). DYNAMIC BEATS THE STATIC PREFIX there if natural is >= 3 points with its interval above 0 and enforced is not below 0 by its point value; NOT SHOWN (3 points ruled out) if natural's upper end is under 3; else OPEN. No verdict in single bins"""
import os; s = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'read197b.py')).read(); exec(s[:s.index("z = np.array([k[0]")].rstrip('; '))
TE = 248069; c = []
for i in (1, 2):
    o = {r['group']: len(r['gen']) if r['stopped'] and TE in r['gen'] else 10 ** 6 for r in map(json.loads, open(A + f'E-0194/b/ref130_{i}.jsonl'))}; assert len(o) == 410; c.append(np.array([o[k[1]] for k in I]))
b = np.maximum(*c); d = (V['AL'] - V['PF'] + V['QL'] - V['QF']) / 2
for n, lo, hi in (('all', 0, 10 ** 7), ('MAIN: original has answered by 8,192', 0, 8192), ('by 4,096', 0, 4096), ('4,096-8,192', 4096, 8192), ('8,192-16,384', 8192, 16384), ('not by 16,384 in both runs', 16384, 10 ** 7)):
    j = (lo < b) & (b <= hi)
    if j.sum() < 5: print('##', n, j.sum(), 'items, too few'); continue
    x, y = ci(d[j, 0]), ci(d[j, 1]); print('##', n, j.sum(), 'maths', sum(k[0] == 'math' for k, u in zip(I, j) if u), '| natural / enforced, two seeds: lowered when full %.1f / %.1f, static prefix %.1f / %.1f' % (*((V['AL'] + V['QL']) / 2)[j].mean(0), *((V['PF'] + V['QF']) / 2)[j].mean(0)), '| difference', q(x), '/', q(y))
    if n[:4] == 'MAIN': print('READING:', 'DYNAMIC BEATS THE STATIC PREFIX' if x[0] >= 3 and x[1] > 0 and y[0] >= 0 else 'NOT SHOWN (3 points ruled out)' if x[2] < 3 else 'OPEN')
print('END')
