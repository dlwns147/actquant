"""CPU test of the driver glue br190b.py: world, rows and reference of test_br190.py (its definitions are executed, not its checks). Rows: 0 HX | 1 rsr | 2 bdr at step 2 | 3 stopq at step 1 | 4 bdr, ends after step 3."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); exec(open(HERE + '/test_br190.py').read().split('\nbase = B9._apply')[0])
base = B9._apply; ref, _, _ = go(base, {3: SCH[3]}); import br190b as BB
BB.G10 = TS.load_mods(('gdn98k', 'gdn98x', 'gdn126s', 'gdn190b')).gdn190b; AL = T1.NAMES + ('f32',); ck = T1.check
same = lambda A, B, n, r, ks: all(torch.equal(T1.raw(A[n]['S'][j, k])[r], T1.raw(B[n]['S'][j, k])[r]) for j in range(NL) for k in ks) and all(torch.equal(a[r], b[r]) for a, b in zip(A[n]['o'], B[n]['o']))
go_r, _, _ = go(B9.apply190, {1: SCH[1], 3: SCH[3]}); S2 = {1: SCH[1], 2: [[2, ['bdr']]], 3: SCH[3], 4: [[2, ['bdr']]]}; new, sl, e = go(B9.apply190, S2)
ck(all(same(ref, new, n, 0, AL) and same(ref, new, n, 3, ('f32',)) for n in range(T_)), 'H1 HX and ST rows beside BDR and RSR rows == br184q step, state and output'); ck(all(same(go_r, new, n, 1, AL) for n in range(T_)) and not same(ref, new, 2, 1, ('codes',)), 'H2 the RSR row is the same with and without BDR rows beside it')
ck(all(same(ref, new, 0, r, AL) and same(ref, new, 1, r, T1.NAMES[1:]) and not torch.equal(ref[1]['S'][j, 'codes'][r], new[1]['S'][j, 'codes'][r]) for r in (2, 4) for j in range(NL)), 'H3 BDR rows: identical before the action; at the first write other codes, same output, queue, factors')
ck(int(new[3]['S'][0, 'mode'][2]) == 4 and int(new[4]['S'][1, 'mode'][4]) == 1 and B9.S.writes[4] == 3, 'H4 modes; an ended BDR row goes back to mode 1'); BB.EPS = float('inf'); lz, _, _ = go(B9.apply190, S2); ck(all(same(ref, lz, n, r, AL) for n in range(T_) for r in (0, 2, 4)), 'H5 eps_B = inf: BDR rows == HX in every step')
print('ALL PASS' if not T1.fails else f'FAILED {T1.fails}'); sys.exit(bool(T1.fails))
