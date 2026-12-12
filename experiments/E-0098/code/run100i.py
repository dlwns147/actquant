"""E-0098 exec_13: E-0100 production entry on engine98i (= E-0100 run100g.py with packed98i instead of packed98g; the arms of
E-0100 code/arms100.py: R K K2 S Sb S5 K3S5 K3Sb K2S5 K2Sb). NOT bitwise equal to engine98g rows (D-081): a new E-0100 contrast must run
all its arms on this runner.
usage: python run100i.py --row <arm> --out <dir> --sel smoke|all [--items f] [--name n] [--cap C]"""
import os, sys
import packed98i                    # first: engine98i -> engine98f sets MF before hyb93b
sys.path.insert(0, os.environ.get('E100C', '/SSD/actquant_rloop/work/rloop/experiments/E-0100/code'))
import arms100                      # patches gen98.resolve with E-0100's arms
if '--rows-json' not in sys.argv: sys.argv += ['--rows-json', 'unused']
packed98i.main()
