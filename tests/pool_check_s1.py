"""Stage-1 worker pool reproduces the in-process measurement (11-07): old path, stored archive values of the 11-01 KV search, A100 vs this GPU type."""
import json, os, sys, numpy as np
sys.path.insert(0, os.getcwd())
from copy import deepcopy
os.environ['KV_STRIDE_KEEP'] = '0'; os.environ['ACTQUANT_KV_ROTATE'] = 'kv'; os.environ['ACTQUANT_KV_ROTATE_BASIS'] = 'hadamard'
from utils.awq_pool import AWQEvalPool
if __name__ == '__main__':
    m = sys.argv[1]; D = sys.argv[2]; fam = 'meta-llama' if 'Llama' in m else 'Qwen'; c = 'config/llama.json' if 'Llama' in m else 'config/qwen2.json'
    s = json.load(open(f'{D}/iter_200.stats')); A = s['archive']; ii = np.linspace(0, len(A) - 1, 8).astype(int)
    cfg = dict(seed=0, config=c, model_name=m, model_path=f'/SSD/huggingface/{fam}', method={'w': ['awq_table'], 'kv': ['kivi', 'think']}, quant_model_paths=[f'/SSD/hqq/{m}_4bit_128gs_1axis_bfloat16'],
               seqlen=8192, min_seqlen=8192, n_sample=8, dataset='chat:gov_report', dtype='bfloat16', bits={'w': [4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
               group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]}, residual_length=128, attn_sink=8, k_quant_scheme='channel', v_quant_scheme='token',
               loss_func='jsd', last_tokens=512, stride=128, prefill_prompt=True, score='last', awq_table=f'save/awq_table/{m}_w234_g128_pileval128x512_asym_bf16', doc_ids=None, keep_last_prefill=True, worker_log_dir=None)
    pool = AWQEvalPool(['0'], cfg, recycle_after=64, max_bundle=2)
    ar = []
    for i in ii:
        a = deepcopy(A[i][0])
        for lin in a['q']['w']: a['q']['w'][lin] = [16] * len(a['q']['w'][lin])
        ar.append(a)
    ys = pool.map(ar); pool.close()
    for i, y in zip(ii, ys): print(f'[poolcheck] {i} stored {A[i][1]:.5f} pool {y:.5f} ln ratio {np.log(y / A[i][1]):+.4f}', flush=True)
