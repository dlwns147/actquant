"""E-0100 generation entry: python run100.py --row R|K|S|Sb --out <dir> --sel smoke|all [--items f] [--cap n] [--nitems n] [--tag t]   (packed98.main on the arms of arms100)"""
import sys
import arms100, packed98 as P
if '--rows-json' not in sys.argv: sys.argv += ['--rows-json', 'unused']
P.main()
