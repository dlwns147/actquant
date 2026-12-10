"""Known-answer checks: paired gap, label rule, letter parser, stop / cap rule at two caps."""
import finalize87 as F, mathscore as M
p = F.paired(dict(enumerate([1, 1, 0, 1])), dict(enumerate([0, 1, 0, 0]))); print('FP [1,1,0,1] - KV2 [0,1,0,0]:', p, 'expected diff +.5, 2/0, sd .577, items 513'); assert (p['diff'], p['fp_only'], p['kv2_only'], p['n_needed']) == (.5, 2, 0, 513)
for x, w in (((.5, .1, 2), 'USE'), ((.5, .2, 2), 'CAPPED'), ((.95, 0, 1), 'TOO EASY'), ((.1, .1, 1), 'TOO HARD'), ((.5, .1, 6), 'COSTLY')): print(x, F.label(*x), w); assert F.label(*x) == w
for t, w in (('so \\boxed{B}', 'B'), ('\\boxed{\\text{C}}', 'C'), ('\\boxed{(D)}', 'D'), ('The answer is A.', 'A'), ('**Answer:** C', 'C'), ('\\boxed{B: 10 eV}', 'B'), ('nothing', None)): print(t, F.letter(t), w); assert F.letter(t) == w
class K:
    def decode(s, t, **k): return ''.join({1: 'is \\boxed{C}', 2: ' \\boxed{7}'}.get(i, 'x') for i in t)
E_ = 151645; TE = 151668
for g, gold, bn, cap, w in (([9, TE, 1, E_], 'C', 'gpqa', 99, 'correct'), ([9, TE, 1, E_], 'A', 'gpqa', 99, 'wrong_answer'), ([9, TE, 1, E_], 'C', 'gpqa', 3, 'cap_after_think'), ([9, 9, 9], 'C', 'gpqa', 3, 'cap_open_think'), ([9, TE, 2, E_], '7', 'aime', 99, 'correct'), ([1, E_], 'C', 'gpqa', 9, 'stop_open_think')):
    r = F.score(dict(model='dense', gen_ids=g, gold=gold, bench=bn), cap, K()); print(g, gold, bn, cap, r['ftype'], w); assert r['ftype'] == w
q = F.paired({i: 1 for i in range(40)}, {i: 1 for i in range(40)}); print('no discordant pair, n 40:', q['n_needed'], 'items, expected ceil(1536.64 / 40) = 39'); assert q['n_needed'] == 39
