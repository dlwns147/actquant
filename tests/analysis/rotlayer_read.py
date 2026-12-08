# 11-30 read of tests/rot_layer_probe.py (PROJECT.md 11-30 13:38): per budget, per-layer best rotation setting vs global rotKV; which layers switch, by prune
import sys, numpy as np
sys.path.insert(0, '.')
Z = np.load('save/rotlayer/Qwen3-8B.npz'); S = ['rotKV', 'plainK', 'plainV', 'plainKV']
for b in sorted({k.split('__')[0] for k in Z.files}, key=float):
    E, kp, vp = Z[f'{b}__err'], Z[f'{b}__kp'], Z[f'{b}__vp']; tot = E.sum(0); j = E.argmin(1); best = E.min(1).sum()
    sw = [l for l in range(len(j)) if j[l] != 0]; kplain = [l for l in sw if S[j[l]] in ('plainK', 'plainKV')]; vplain = [l for l in sw if S[j[l]] in ('plainV', 'plainKV')]
    gain = {l: 1 - E[l, j[l]] / E[l, 0] for l in sw}
    print(f'budget {b}: global ' + ' '.join(f'{n} {t / tot[0]:.3f}' for n, t in zip(S, tot)) + f' | per-layer best {best / tot[0]:.3f} | layers switched {len(sw)} / {len(j)}')
    print(f'   K plain in {len(kplain)} layers, K prune there {sorted(kp[kplain].tolist())} (all-layer K prune>=48: {int((kp >= 48).sum())}); V plain in {len(vplain)}, V prune there {sorted(vp[vplain].tolist())}')
    big = sorted(gain, key=lambda l: -gain[l] * E[l, 0])[:5]
    print('   largest absolute gains: ' + ', '.join(f'L{l} {S[j[l]]} kp {kp[l]} vp {vp[l]} -{100 * gain[l]:.0f}% ({100 * (E[l, 0] - E[l, j[l]]) / tot[0]:.1f}% of total)' for l in big))
