"""chk109.py SPEC...: ledger, 2-bit block counts and switch times of finished step 109 parts against mk109.sim at every token. host"""
import sys,os,numpy as np
N=sys.argv[1:];sys.argv=['x'];sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import mk109 as M
for n in N: q=np.load(M.E+n[1:]+'.jsonl.j107.npz',allow_pickle=True);print(n,'PASS',M.check(q,M.rd(n)['rows']).split('\n')[0])
