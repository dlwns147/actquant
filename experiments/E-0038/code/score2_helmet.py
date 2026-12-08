"""E-0038 (fix round 4, 12-09): run the unchanged tests/rloop/e0013_score2.py with utils.helmet.HELMET_DIR pointed at the
experiment's HELMET copy (E0038_HELMET_DIR; default /SSD/actquant_rloop/E-0038/HELMET, copied from the prereg's source
/home1/leesangjun/SJ/HELMET: code, scripts, prompts, configs, pydeps and the six tasks' 16K test/demo data). e0013_score2.py reads
UH.HELMET_DIR at run time (load_helmet, test/demo file paths), so setting the module attribute before running it is enough; the
tf5 tree's utils/helmet.py is not edited. pytrec_eval (imported by HELMET utils.py; used only by msmarco, not one of the six tasks):
the vendored build is cp311, gs15 runs python 3.12, so run_verdict.sh puts a cp312 build (/SSD/actquant_rloop/E-0038/pydeps312) on
PYTHONPATH.
usage (cwd = the tf5 tree): python3 -u score2_helmet.py <e0013_score2.py args...>"""
import os, runpy, sys
HD = os.environ.get('E0038_HELMET_DIR', '/SSD/actquant_rloop/E-0038/HELMET')
assert os.path.isfile(f'{HD}/data.py'), f'HELMET copy missing at {HD}'
sys.path.insert(0, os.getcwd())
import utils.helmet as UH
UH.HELMET_DIR = HD
print(f'[score2_helmet] HELMET_DIR={HD}', flush=True)
script = os.path.join(os.getcwd(), 'tests/rloop/e0013_score2.py')
sys.argv = [script] + sys.argv[1:]
runpy.run_path(script, run_name='__main__')
