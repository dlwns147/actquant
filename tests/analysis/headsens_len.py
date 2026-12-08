# 11-30 does K-quantisation attention error grow with context length? head_sens_probe at 8192 vs 4096 tokens (same arch, bits, last 512 queries)
import sys, numpy as np
sys.path.insert(0, '.')
A, B = np.load('save/headsens/Qwen3-8B_4k8.npz'), np.load('save/headsens/Qwen3-8B_8k.npz'); BI = {2: 0, 3: 1, 4: 2}
for b in sorted({k.split('__')[0] for k in A.files}):
    kb = A[f'{b}__kbits']
    for meas in ('oerr', 'rel', 'kl'):
        ea, eb = A[f'{b}__{meas}'], B[f'{b}__{meas}']
        per_l = [np.median(eb[l, :, BI[int(kb[l])]] / ea[l, :, BI[int(kb[l])]]) for l in range(len(kb))]
        tot = sum(eb[l, :, BI[int(kb[l])]].sum() for l in range(len(kb))) / sum(ea[l, :, BI[int(kb[l])]].sum() for l in range(len(kb)))
        byb = {bb: np.median(eb[..., j] / ea[..., j]) for bb, j in BI.items()}
        print(f'budget {b} {meas:4s}: 8K / 4K error at the arch bits: median layer {np.median(per_l):.2f} (IQR {np.percentile(per_l, 25):.2f}-{np.percentile(per_l, 75):.2f}), total {tot:.2f} | all heads at 2 / 3 / 4 bits {byb[2]:.2f} / {byb[3]:.2f} / {byb[4]:.2f}')
