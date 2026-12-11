"""E-0038 (fix round 4, 12-09): run the unchanged tests/rloop/e0013_score2.py with utils.helmet.HELMET_DIR pointed at the
experiment's HELMET copy (E0038_HELMET_DIR; default /SSD/actquant_rloop/E-0038/HELMET, copied from the prereg's source
/login2-data/leesangjun/SJ/HELMET: code, scripts, prompts, configs, pydeps and the six tasks' 16K test/demo data). e0013_score2.py reads
UH.HELMET_DIR at run time (load_helmet, test/demo file paths), so setting the module attribute before running it is enough; the
tf5 tree's utils/helmet.py is not edited. pytrec_eval (imported by HELMET utils.py; used only by msmarco, not one of the six tasks):
the vendored build is cp311, gs15 runs python 3.12, so run_verdict.sh puts a cp312 build (/SSD/actquant_rloop/E-0038/pydeps312) on
PYTHONPATH.
Evaluator loaders: e0013_score2.py builds LlamaEvaluator with datasets=['chat:gov_report'] (awq_table path). Those loaders feed only
the evaluator's loss / ppl evaluation and the FP-teacher logits it stores at init; e0013_score2.py never reads them and generation is
greedy. gov_report is not cached on gs15 (HF offline; the 12-04 A100 jobs used a copy inside the old docker image), so the wrapper passes
precomputed_train_loaders={} / precomputed_test_loaders={} / datasets=[] (as code/objective_tf5.py does): nothing used by the scorer changes.
Hub kernels off (USE_HUB_KERNELS=0, as objective_tf5.py): gs15 is offline and the kernels are not cached.
usage (cwd = the tf5 tree): python3 -u score2_helmet.py <e0013_score2.py args...>"""
import os, runpy, sys
os.environ.setdefault('USE_HUB_KERNELS', '0')   # as code/objective_tf5.py: no hub kernels (offline; sdpa backend)
HD = os.environ.get('E0038_HELMET_DIR', '/SSD/actquant_rloop/E-0038/HELMET')
assert os.path.isfile(f'{HD}/data.py'), f'HELMET copy missing at {HD}'
sys.path.insert(0, os.getcwd())
import utils.helmet as UH
UH.HELMET_DIR = HD
import evaluator as EV
_init = EV.LlamaEvaluator.__init__
def _init_noloaders(self, *a, **kw):
    kw.update(datasets=[], precomputed_train_loaders={}, precomputed_test_loaders={})
    return _init(self, *a, **kw)
EV.LlamaEvaluator.__init__ = _init_noloaders
print(f'[score2_helmet] HELMET_DIR={HD}; evaluator loaders empty (not used by e0013_score2)', flush=True)
script = os.path.join(os.getcwd(), 'tests/rloop/e0013_score2.py')
sys.argv = [script] + sys.argv[1:]
runpy.run_path(script, run_name='__main__')
