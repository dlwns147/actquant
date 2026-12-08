"""Where does one proxy evaluation spend its time? (search-cost study, 2026-09-24)

Builds the evaluator exactly as the stage-2 search does (AWQ table, KIVI+ThinK, rotation,
the 4-document gov_report margin objective), then for one pool arch times:
  build   AWQTableModel.build (restore FP16 -> apply scales/clips -> pseudo-quant)
  kv      apply_kv (KV-cache reconfiguration)
  eval    evaluator.eval (prefill + chunked answer window + loss)
and runs torch.profiler over one eval to rank CUDA ops by self time (is it matmul, i.e.
the unavoidable forward, or KV fake-quant / rotation / attention overhead?).

    python tests/profile_proxy.py --awq_table <dir> --pool <correlation pool> --idx 90
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from accelerate import Accelerator                                   # noqa: E402
from evaluator import LlamaEvaluator                                 # noqa: E402
from model.kv_rotation import enable_kv_rotation, self_test         # noqa: E402
from utils.func import process_dtype                                 # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--awq_table', required=True)
    p.add_argument('--pool', required=True)
    p.add_argument('--idx', type=int, default=90)
    p.add_argument('--model_path', default='/SSD/huggingface/meta-llama')
    p.add_argument('--model_name', default='Llama-3.1-8B-Instruct')
    p.add_argument('--config', default='config/llama.json')
    p.add_argument('--doc_ids', type=int, nargs='*', default=[12, 2, 29, 27])
    p.add_argument('--n_sample', type=int, default=32)
    p.add_argument('--seqlen', type=int, default=8192)
    p.add_argument('--stride', type=int, default=32)
    p.add_argument('--last_tokens', type=int, default=128)
    p.add_argument('--no_rotate', action='store_true')
    a = p.parse_args()

    if not a.no_rotate:
        self_test(); enable_kv_rotation(parts='kv')
    config = json.load(open(a.config))[a.model_name]
    acc = Accelerator()
    arch = json.load(open(os.path.join(a.pool, f'result_{a.idx}.json')))['arch']
    t0 = time.time()
    ev = LlamaEvaluator(
        config, accelerator=acc, device_map={'': 0}, model_id=f'{a.model_path}/{a.model_name}',
        method={'w': ['awq_table'], 'kv': ['kivi', 'think']},
        seqlen=a.seqlen, min_seqlen=a.seqlen, n_sample=a.n_sample, datasets=['chat:gov_report'],
        dtype=process_dtype('bfloat16'), bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
        group_size={'w': 128, 'k': [[32, 64, 128]] * 2 + [[128]], 'v': [[32, 64, 128]] * 2 + [[128]]},
        residual_length=128, attn_sink=8, k_quant_scheme='channel', v_quant_scheme='token',
        loss_func='margin', last_tokens=a.last_tokens, awq_table=a.awq_table, doc_ids=a.doc_ids or None)
    print(f'[profile] evaluator setup (model load + teacher logits + table): {time.time() - t0:.1f}s', flush=True)

    def sync():
        torch.cuda.synchronize()

    def one(tag):
        sync(); t = time.time(); ev.awq_tm.build(arch['q']['w']); sync(); tb = time.time() - t
        t = time.time(); ev.apply_kv(arch); sync(); tk = time.time() - t
        t = time.time()
        m, _ = ev.eval(acc, arch, 'loss', loss_func='margin', stride=a.stride, prefill_prompt=True)
        sync(); te = time.time() - t
        print(f'[profile] {tag}: build {tb:.2f}s  apply_kv {tk:.3f}s  eval {te:.2f}s  '
              f'-> value {list(m.values())[0]:.5f}', flush=True)
        return te

    one('cold'); one('warm')
    # eval split: same eval with the answer window scored in ONE chunk (stride = window)
    t = time.time()
    ev.eval(acc, arch, 'loss', loss_func='margin', stride=a.last_tokens, prefill_prompt=True); sync()
    print(f'[profile] eval with stride={a.last_tokens} (one answer chunk): {time.time() - t:.2f}s', flush=True)

    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        ev.eval(acc, arch, 'loss', loss_func='margin', stride=a.stride, prefill_prompt=True); sync()
    print(prof.key_averages().table(sort_by='self_cuda_time_total', row_limit=25), flush=True)
    print(prof.key_averages().table(sort_by='self_cpu_time_total', row_limit=15), flush=True)


if __name__ == '__main__':
    main()
