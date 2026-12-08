"""Debug (11-09): why the routing hook sees no stride call on the stage-1 W-search protocol. Builds the evaluator the way
utils/awq_pool does from a search's results.txt and prints what attention_forward receives on the first calls."""
import ast, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
run = sys.argv[1]
A = {}
for line in open(f'{run}/results.txt'):
    if ': ' in line and not line.startswith('Total time'):
        k, v = line.rstrip('\n').split(': ', 1)
        try:
            A[k] = ast.literal_eval(v)
        except Exception:
            A[k] = v
from model.kv_rotation import enable_kv_rotation, self_test
self_test(); enable_kv_rotation(parts='kv')
from accelerate import Accelerator
from evaluator import LlamaEvaluator
from utils.func import process_dtype
import model.llama_kivi as _lk
config = json.load(open(A['config']))[A['model_name']]; acc = Accelerator()
ev = LlamaEvaluator(config, accelerator=acc, device_map={'': 0}, model_id=f"{A['model_path']}/{A['model_name']}",
                    method={'w': A['w_method'], 'kv': (sys.argv[3].split(',') if len(sys.argv) > 3 else A['kv_method'])}, seqlen=A['seqlen'], min_seqlen=A['min_seqlen'], n_sample=A['n_sample'],
                    datasets=[A['dataset']], dtype=process_dtype('bfloat16'), bits={'w': A['w_bits'], 'k': A['k_bits'], 'v': A['v_bits']},
                    group_size={'w': A['w_group_size'], 'k': A['k_group_size'], 'v': A['v_group_size']}, residual_length=A['residual_length'],
                    attn_sink=A['attn_sink'], k_quant_scheme='channel', v_quant_scheme='token', loss_func='jsd', last_tokens=A['last_tokens'],
                    awq_table=A['awq_table'], route_fisher=(sys.argv[2] if len(sys.argv) > 2 else None))
orig = _lk.attention_forward; seen = []
def af(module, pkv):
    ip, f = orig(module, pkv)
    if len(seen) < 40:
        seen.append((module.layer_idx, type(pkv).__name__, ip, getattr(pkv, 'is_stride', None), getattr(pkv, 'is_prefill', None)))
    return ip, f
_lk.attention_forward = af
import json as _j
st = _j.load(open(os.path.join(run, sorted([f for f in os.listdir(run) if f.startswith('iter_') and f.endswith('.stats')], key=lambda f: int(f[5:-6]))[-1])))
arch = st['archive'][0][0]
print('arch keys', list(arch), list(arch['q']), 'k[0]', arch['q']['k'][0], 'p' in arch, flush=True)
m, _ = ev.eval(acc, arch, 'loss', loss_func='jsd', stride=A['stride'], prefill_prompt=A['prefill_prompt'], score='last')
print('J', m, flush=True)
for s in seen[:40]:
    print('call', s, flush=True)
print('model type', type(ev.model).__name__, 'attn forward module', ev.model.model.layers[0].self_attn.forward.__func__.__module__ if hasattr(ev.model.model.layers[0].self_attn.forward, '__func__') else ev.model.model.layers[0].self_attn.forward.__module__, flush=True)
