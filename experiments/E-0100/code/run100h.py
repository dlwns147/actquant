"""E-0100 exec_4 production entry on engine98h: python run100g.py --row R|K|K2|S|Sb|S5 --out <dir> --sel smoke|all [--items f] [--name n] (packed98h.main with the arms of arms100)"""
import sys
import packed98h                    # PI fix 12-12: engine98f (via packed98h) must be imported before hyb93b (arms100 -> gen98 imports hyb93b)
import arms100                      # patches gen98.resolve (rows R K K2 S Sb S5); its P.build patch is not used by packed98h
if '--rows-json' not in sys.argv: sys.argv += ['--rows-json', 'unused']
packed98h.main()
