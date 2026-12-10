"""E-0093 step 6 (d) on GPU: accept93.py unchanged, with engine93 replaced by engine93x (fp mode no longer changes the shared
kivi_config), so the fp16 run 'e93:fp,e85' runs both legs in one process.  python accept93d.py <accept93.py args>"""
import os, runpy, sys
import engine93x
sys.modules['engine93'] = engine93x
sys.argv = [os.path.join(os.path.dirname(__file__), 'accept93.py')] + sys.argv[1:]
runpy.run_path(sys.argv[0], run_name='__main__')
