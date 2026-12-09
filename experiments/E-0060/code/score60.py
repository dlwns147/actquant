"""E-0060: run the unchanged tf5-tree tests/rloop/e0013_score2.py (the scorer that produced E-0022's p1 rows) on gs15, with
utils.helmet.HELMET_DIR pointed at the HELMET copy (E0060_HELMET_DIR, default /SSD/actquant_rloop/E-0038/HELMET) and the evaluator's
loss loaders emptied (as E-0038 code/score2_helmet.py: e0013_score2 never reads them; generation is greedy). Nothing in the tf5 tree
is edited.  usage (cwd = the tf5 tree): python3 -u score60.py <e0013_score2.py args...>"""
import os, runpy, sys
os.environ.setdefault('USE_HUB_KERNELS', '0')
HD = os.environ.get('E0060_HELMET_DIR', '/SSD/actquant_rloop/E-0038/HELMET')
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
# tf5 compatibility shim for the on-the-fly AWQ path (--w_method awq, as E-0022 ran it): quant/awq_utils/pre_quant.run_awq propagates the
# calibration activations with `inps = layer(inps, **layer_kwargs)[0]`, written for transformers 4.x where a decoder layer returns a
# tuple. In transformers 5 Qwen3DecoderLayer returns the hidden-state tensor, so `[0]` takes calibration sample 0 and the next layer
# fails (smoke 1: RuntimeError in apply_rotary_pos_emb at layer 1). While run_awq runs (and only then), the decoder layer returns
# (hidden,) as in 4.x; auto_scale already unwraps tuples. The tf5 tree is not edited; generation uses the unpatched layer.
import quant.awq as QA
from transformers.models.qwen3 import modeling_qwen3 as MQ
_run_awq, _fwd = QA.run_awq, MQ.Qwen3DecoderLayer.forward
def _fwd_tuple(self, *x, **kw):
    o = _fwd(self, *x, **kw)
    return o if isinstance(o, tuple) else (o,)
def _run_awq_tf5(*x, **kw):
    MQ.Qwen3DecoderLayer.forward = _fwd_tuple
    try: return _run_awq(*x, **kw)
    finally: MQ.Qwen3DecoderLayer.forward = _fwd
QA.run_awq = _run_awq_tf5
print(f'[score60] HELMET_DIR={HD}; evaluator loaders empty; run_awq tf5 tuple shim on', flush=True)
script = os.path.join(os.getcwd(), 'tests/rloop/e0013_score2.py')
sys.argv = [script] + sys.argv[1:]
runpy.run_path(script, run_name='__main__')
