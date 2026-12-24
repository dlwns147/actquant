"""mix68.py (step 68) = cmp191.py (real codec + compensation E191_CMP, RSR) + lin191.py (exact state + mean law E191_LIN) in one run: the law acts in the (row, layer) pairs of mode 0 (stopq@layers), the codec in all others"""
import sys, cmp191 as CP, lin191 as LN
BN = CP.BN; assert LN.BN is BN; i0 = BN.install
def install(): i0(); LN.s0 = BN.ls126.step_ls; assert LN.s0 is CP.step_cmp; BN.ls126.step_ls = LN.step_lin
BN.install = install; BN.EI.build = LN.build
if __name__ == '__main__': BN.main(); CP.finish(sys.argv[sys.argv.index('--out') + 1]); print(f'[mix68] law {LN.PLAN} in the exact layers, layers seen {len(LN.ST)}', flush=True)
