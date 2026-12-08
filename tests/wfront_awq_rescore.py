"""Does the W-axis stage 1 (scored with HQQ) order its competitive archs the way the
DEPLOYED AWQ quantizer would? (findings 69-71 follow-up)

Purpose: stage 2 can only recombine W allocations that stage 1 kept. If HQQ misorders
2-bit W configs at a given wbits, the W front itself is biased and AWQ-scored stage 2
cannot recover what stage 1 dropped -> the W-axis stage 1 would also need AWQ scoring.

Design: from a W-axis archive take, in each of --bins wbits bins, the --per_bin archs
with the LOWEST HQQ loss (the set whose order decides front membership). Re-measure each
with this script's own evaluator under --w_method hqq AND awq_table (two jobs, same arch
list, same protocol -> the comparison is the quantizer only; the hqq job also checks that
the archive value reproduces). Output: <out>/<w_method>.jsonl, one row per arch.

    python tests/wfront_awq_rescore.py --stats <W iter_N.stats> --w_method awq_table \
        --awq_table save/awq_table/<...> --out save/awq_table/wfront_rescore
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from accelerate import Accelerator                         # noqa: E402
from evaluator import LlamaEvaluator                       # noqa: E402
from utils.func import get_net_info, process_dtype         # noqa: E402


def pick(archive, bins, per_bin):
    w = np.array([a[2] for a in archive]); y = np.array([a[1] for a in archive])
    edges = np.linspace(w.min(), w.max(), bins + 1)
    out = []
    for b in range(bins):
        ix = np.where((w >= edges[b]) & (w <= edges[b + 1] if b == bins - 1 else w < edges[b + 1]))[0]
        ix = ix[np.isfinite(y[ix])]
        out += ix[np.argsort(y[ix])][:per_bin].tolist()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--stats', required=True)
    p.add_argument('--w_method', choices=['hqq', 'awq_table'], required=True)
    p.add_argument('--awq_table', default=None)
    p.add_argument('--quant_model_paths', nargs='*', default=[])
    p.add_argument('--model_path', default='/SSD/huggingface/meta-llama')
    p.add_argument('--model_name', default='Llama-3.1-8B-Instruct')
    p.add_argument('--config', default='config/llama.json')
    p.add_argument('--dtype', default='bfloat16')
    p.add_argument('--bins', type=int, default=20)
    p.add_argument('--per_bin', type=int, default=8)
    p.add_argument('--out', required=True)
    args = p.parse_args()

    s = json.load(open(args.stats))
    proto, archive = s['protocol'], s['archive']
    idx = pick(archive, args.bins, args.per_bin)
    config = json.load(open(args.config))[args.model_name]
    acc = Accelerator()
    ev = LlamaEvaluator(
        config, accelerator=acc, device_map={'': 0},
        model_id=f'{args.model_path}/{args.model_name}',
        method={'w': [args.w_method], 'kv': ['kivi']},
        quant_model_paths=args.quant_model_paths,
        seqlen=proto['seqlen'], min_seqlen=proto['min_seqlen'], n_sample=proto['n_sample'],
        datasets=[proto['dataset']], dtype=process_dtype(args.dtype),
        bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
        group_size={'w': 128, 'k': [[128]], 'v': [[128]]},
        residual_length=proto['residual_length'], attn_sink=proto['attn_sink'],
        k_quant_scheme='channel', v_quant_scheme='token', loss_func=proto['loss_func'],
        last_tokens=proto['last_tokens'], score=proto.get('score', 'last'),
        awq_table=args.awq_table)
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f'{args.w_method}.jsonl')
    done = set()
    if os.path.exists(path):
        done = {json.loads(l)['archive_idx'] for l in open(path) if l.strip()}
    with open(path, 'a') as f:
        for n, i in enumerate(idx):
            if i in done:
                continue
            arch = archive[i][0]
            m, _ = ev.eval(acc, arch, 'loss', loss_func=proto['loss_func'], stride=proto['stride'],
                           prefill_prompt=proto['prefill_prompt'], score=proto.get('score', 'last'))
            y = float(list(m.values())[0])
            f.write(json.dumps({'archive_idx': i, 'wbits': archive[i][2], 'archive_loss': archive[i][1],
                                'loss': y}) + '\n'); f.flush()
            print(f'[wfront] {args.w_method} {n + 1}/{len(idx)} idx {i} wbits {archive[i][2]:.3f} '
                  f'archive {archive[i][1]:.4f} measured {y:.4f}', flush=True)


if __name__ == '__main__':
    main()
