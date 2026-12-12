"""E-0098 exec_15: E-0100 production entry on engine98k (= run100j with packed98k: fused state step; --items f1,f2 --name n1,n2 = one pooled run).
Was: exec_14: E-0100 production entry on engine98j (KV group E98_KVG = 128; = run100i with packed98j). Was: exec_13: E-0100 production entry on engine98i (= E-0100 run100g.py with packed98i instead of packed98g; the arms of
E-0100 code/arms100.py: R K K2 S Sb S5 K3S5 K3Sb K2S5 K2Sb). NOT bitwise equal to engine98g rows (D-081): a new E-0100 contrast must run
all its arms on this runner.
usage: E98_KVG=128 python run100k.py --row <arm> --out <dir> --sel smoke|all [--items f] [--name n] [--cap C]"""
import os, sys
import packed98k as packed98j      # first: engine98k -> engine98j -> engine98i -> engine98f sets MF before hyb93b
sys.path.insert(0, os.environ.get('E100C', '/SSD/actquant_rloop/work/rloop/experiments/E-0100/code'))
import arms100                      # patches gen98.resolve with E-0100's arms
if '--rows-json' not in sys.argv: sys.argv += ['--rows-json', 'unused']
assert packed98j.EJ.KVG == int(os.environ.get('E98_KVG', '32'))
packed98j.main()
