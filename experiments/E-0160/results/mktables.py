import json, glob
D = 'data/'
def L(n): return json.load(open(D + n))
out = []
def row(*c): out.append('| ' + ' | '.join(str(x) for x in c) + ' |')
for kind, a, b in (('real prompt-end states (96 rows x 24 layers, 3,072 head-states)', 'stepcmp_real.json', 'stepcmp_rep_real.json'), ('synthetic heavy-tail states (E-0156 p3 generator, seed 0; 3,072 head-states)', 'stepcmp_synth.json', 'stepcmp_rep_synth.json')):
    o, r = L(a), L(b)
    out.append(f'\n**{kind}**: head-states not bit-equal / largest relative error (per head, to its max)\n')
    row('width', 'n', 'scored fq125 (FAST=1) vs T', 'fq125 FAST=0 vs T', 'repo Triton P vs T', 'repaired vs T', 'scored vs P', 'FAST=0 vs P', 'repaired vs P'); row(*['---'] * 9)
    for w in ('2', '4', '6', '8', '16'):
        f = lambda d, k: f"{d[k][w]['unequal']} / {d[k][w]['max_rel']:.2g}"
        row(w, o['F1_vs_T'][w]['n'], f(o, 'F1_vs_T'), f(o, 'F0_vs_T'), f(o, 'P_vs_T'), f(r, 'F1_vs_T'), f(o, 'F1_vs_P'), f(o, 'F0_vs_P'), f(r, 'F1_vs_P'))
    tot = lambda d, k: sum(d[k][w]['unequal'] for w in d[k])
    row('all', 3072, tot(o, 'F1_vs_T'), tot(o, 'F0_vs_T'), tot(o, 'P_vs_T'), tot(r, 'F1_vs_T'), tot(o, 'F1_vs_P'), tot(o, 'F0_vs_P'), tot(r, 'F1_vs_P'))
    out.append(f'\nfirst differing operation vs torch `fit` (integer heads, 2,944 head-states; head-states with any unequal element): ' + '; '.join(f"{k}: " + ', '.join(f"{n}={v['unequal']}" for n, v in o[k].items()) for k in ('first_op_fast0_vs_T', 'first_op_fast1_vs_T')) + '\n')
out.append('\n**2,048-step teacher-forced recurrence, 3 layers x 2 rows x 32 heads x 2,048 steps = 393,216 head-steps** (flips = head-step whose max |difference| / head max exceeds the threshold; E = engine, P = repository Triton reference step, T = torch reference step)\n')
row('path', 'E vs P >1e-4', '>1e-3', '>1e-2', 'E vs P, 2-bit heads >1e-4', 'E vs P, 8-bit >1e-4', 'E vs P, 16-bit >1e-4', 'T vs P >1e-2 (same pairs)', 'max rel (E vs P)'); row(*['---'] * 9)
for n, tag in (('orig_fast1', 'scored fq125 (FAST=1), logical state'), ('orig_fast0', 'fq125 FAST=0, logical state'), ('rep', 'rep: repository codec, logical state'), ('rep2', 'rep2: repository codec, O + queue stored apart')):
    d = L(f'steprec_{n}.json'); s = lambda k, f: sum(r['pairs'][k][f] for r in d)
    bw = lambda w: sum(r['by_width'][w]['flips_E_vs_P'] for r in d if w in r['by_width'])
    row(tag, s('E_vs_P', 'flips'), s('E_vs_P', 'flips_1e3'), s('E_vs_P', 'flips_1e2'), bw('2'), bw('8'), bw('16'), s('T_vs_P', 'flips_1e2'), f"{max(r['pairs']['E_vs_P']['max_rel'] for r in d):.3f}")
print('\n'.join(out))
