"""E-0147 p2: plan files. A = E-0146 screened plan_A bits; B = A with L12 h6 2->3 and L1 h25 3->2; REF = all heads 32-bit (fp32 state, untouched by fq125)."""
import numpy as np, torch, json
O = '/SSD/actquant_rloop/E-0147/plans'
C118 = torch.load('/SSD/actquant_rloop/E-0118/calib118.pt', map_location='cpu', weights_only=False)
A = np.load('/SSD/actquant_rloop/E-0146/plans/bits_A.npy'); B = A.copy(); i, j = 12 * 32 + 6, 1 * 32 + 25
assert A[i] == 2 and A[j] == 3; B[i], B[j] = 3, 2; R = np.full_like(A, 32)
D = 128
hb = lambda b: 4*D*D if b == 32 else 2*D*D if b == 16 else b*D*D//8 + 2*D + (2*D*D//32 if b == 2 else 2*D)
by = lambda b: int(sum(hb(int(x)) for x in b) + 2112 * len(b) + 96)
assert by(A) == by(B) == 6998368 and (A != B).sum() == 2
def save(b, fn):
    plan = {}; off = 0
    for nm, H in zip(C118['names'], C118['H']): plan[nm] = (torch.tensor(b[off:off + H]), C118['w'][nm]); off += H
    torch.save({'class': 'GGA', 'bits': 4, 'group': C118['group'], 'pivots': 0, 'candidates': [int(x) for x in C118['widths']], 'plan': plan}, fn)
for n, b in (('A', A), ('B', B), ('R', R)): save(b, f'{O}/plan_{n}.pt'); np.save(f'{O}/bits_{n}.npy', b)
print('ok', by(A), by(B), len(C118['names']), sum(C118['H']))
