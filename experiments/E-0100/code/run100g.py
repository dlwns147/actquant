"""E-0100 exec_4 production entry on engine98g: python run100g.py --row R|K|K2|S|Sb|S5 --out <dir> --sel smoke|all [--items f] [--name n] (packed98g.main with the arms of arms100)"""
import sys
import arms100                      # patches gen98.resolve (rows R K K2 S Sb S5); its P.build patch is not used by packed98g
import packed98g
if '--rows-json' not in sys.argv: sys.argv += ['--rows-json', 'unused']
packed98g.main()
