"""E-0128 p42 step 1-2 (login node, numpy): group inventory of DG82/J_wiki/G_math/DW82, consensus sets C/N, swap plans S1/S2/S1a bits. cwd E-0128. writes results/probes/p42/{inv.json,bits_S1.npy,bits_S2.npy,bits_S1a.npy,inv.md}"""
import sys, json, numpy as np
sys.argv = ['mkjoint24', 'results/p24/costs24w16.npz', 'results/p29_scratch']
sys.path.insert(0, 'code'); import mkjoint24 as M
SW = M.SW; hb = M.hb
gid = np.zeros(768, int)
for j in range(24):
    for g in range(4): gid[j * 32 + M.rank[j, g * 8:(g + 1) * 8]] = 4 * j + g
L = lambda p: np.load(p)
B = dict(DG82=L('results/p27plans/bits_DG82.npy'), J_wiki=L('results/p35/plans/bits_J_wiki.npy'), G_math=L('results/p35/plans/bits_G_math.npy'), DW82=L('results/p26b/bits_DW82.npy'))
for k, b in B.items():   # group-uniform check
    assert all(len(set(b[gid == g])) == 1 for g in range(96)), k
G = {k: np.array([b[gid == g][0] for g in range(96)]) for k, b in B.items()}
sbytes = lambda b: int(sum(hb(int(x)) for x in b) + M.QPH * 768 + 96)
C = np.where((np.minimum(G['DG82'], G['J_wiki']) > np.maximum(G['G_math'], G['DW82'])))[0]
N = np.where((np.minimum(G['G_math'], G['DW82']) > np.maximum(G['DG82'], G['J_wiki'])))[0]
d = np.load('results/probes/p29/decay.npz'); ld = (-np.exp(d['A_log']) * np.log1p(np.exp(d['dt_bias']))).reshape(-1); mem = 1 / (-ld)
gl = np.array([np.mean(np.log10(mem[gid == g])) for g in range(96)])
o = []; P = lambda s='': (print(s), o.append(s))
P('# p42 step 1: group inventory (96 groups = GDN layer*4 + rank block)'); P()
P('| plan | bytes | hist heads(2/4/6/8/16/32) |\n|---|---|---|')
for k, b in B.items(): P(f'| {k} | {sbytes(b):,} | ' + '/'.join(str(int((b == w).sum())) for w in (2, 4, 6, 8, 16, 32)) + ' |')
P(f'\n|C| (both wiki plans wider than both math plans) = {len(C)}, |N| (both math wider) = {len(N)}')
for nm, S in (('C', C), ('N', N)):
    P(f'\n## {nm}: group (layer.blk): DG82/J_wiki/G_math/DW82 widths, mean log10 memory')
    for g in S: P(f'- g{g} (L{g//4}.{g%4}): {G["DG82"][g]}/{G["J_wiki"][g]}/{G["G_math"][g]}/{G["DW82"][g]}, log10mem {gl[g]:.2f}')
    if len(S):
        P(f'- layers: {sorted(set(int(g)//4 for g in S))}; mean width wiki {np.mean([(G["DG82"][g]+G["J_wiki"][g])/2 for g in S]):.2f} vs math {np.mean([(G["G_math"][g]+G["DW82"][g])/2 for g in S]):.2f}; mean log10 memory {gl[S].mean():.2f} (all groups {gl.mean():.2f})')
        P(f'- GDN layers 0-11: {int((S//4<12).sum())}, 12-23: {int((S//4>=12).sum())}')
CN = np.concatenate([C, N]).astype(int)
def build(base, src, S, name):
    gb = G[base].copy(); gb[S] = G[src][S]
    bits = np.array([gb[gid[h]] for h in range(768)]); return bits, sbytes(bits)
ref = 9078880
def fix(bits, S, target_ref):
    """rebalance: change fewest non-S groups of the base one width step so bytes in [ref*(1-.001), ref] (prefer <= ref)"""
    return bits
res = {}
for name, base, src, S in (('S1', 'DW82', 'DG82', CN), ('S2', 'DG82', 'DW82', CN), ('S1a', 'DW82', 'DG82', CN[(CN // 4) < 12])):
    b, sb = build(base, src, S, name); res[name] = dict(bits=b, sb=sb, S=S, base=base); P(f'\n{name}: base {base}, swapped {len(S)} groups ({len(S)} -> from {src}); bytes {sb:,} (ref {ref:,}, {100*(sb-ref)/ref:+.3f} %)')
np.savez('results/probes/p42/swap_raw.npz', C=C, N=N, CN=CN, **{k + '_bits': v['bits'] for k, v in res.items()}, **{k + '_sb': v['sb'] for k, v in res.items()})
open('results/probes/p42/inv.md', 'w').write('\n'.join(o))
