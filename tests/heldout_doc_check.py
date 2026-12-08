"""Is the W-axis front's high-bit truncation real, or the search fitting its 4 documents?
(finding 84) Re-measure selected archs of a stage-1 archive on HELD-OUT gov_report documents
(same protocol, same quantizer, rotation as in the search). If the uniform-4-bit arch beats
the archive's 'best' 3.4-bit arch on held-out documents, the front above ~3.4 bits was cut
by selection on noise, not by the model.

    python tests/heldout_doc_check.py --stats <W iter_200.stats> --awq_table <dir> \
        --doc_ids <held-out ids> --out <json>
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from accelerate import Accelerator                                   # noqa: E402
from evaluator import LlamaEvaluator                                 # noqa: E402
from model.kv_rotation import enable_kv_rotation, self_test         # noqa: E402
from utils.func import process_dtype                                 # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--stats', required=True)
    p.add_argument('--awq_table', required=True)
    p.add_argument('--doc_ids', type=int, nargs='+', required=True)
    p.add_argument('--model_path', default='/SSD/huggingface/meta-llama')
    p.add_argument('--model_name', default='Llama-3.1-8B-Instruct')
    p.add_argument('--config', default='config/llama.json')
    p.add_argument('--per_bin', type=int, default=3)
    p.add_argument('--out', required=True)
    p.add_argument('--n_sample', type=int, default=None, help='document pool size (default: the archive protocol)')
    p.add_argument('--kv_method', default='kivi', choices=['kivi', 'fp16'],
                   help='fp16 = W-only damage (is the W front resolvable without the KV4 floor?)')
    p.add_argument('--loss_funcs', nargs='+', default=None, help='default: the archive loss; several = one pass each')
    a = p.parse_args()

    s = json.load(open(a.stats)); A = s['archive']; proto = s['protocol']
    w = np.array([x[2] for x in A]); y = np.array([x[1] for x in A])
    pick = []
    for lo in np.arange(2.85, 4.26, 0.2):                   # best per_bin archs per 0.2-bit bin
        ix = np.where((w >= lo) & (w < lo + 0.2))[0]
        pick += ix[np.argsort(y[ix])][:a.per_bin].tolist()
    uni4 = [i for i, x in enumerate(A)
            if set(v for lin in x[0]['q']['w'].values() for v in lin) == {4}]
    pick = sorted(set(pick + uni4))

    self_test(); enable_kv_rotation(parts='kv')
    config = json.load(open(a.config))[a.model_name]
    acc = Accelerator()
    ev = LlamaEvaluator(
        config, accelerator=acc, device_map={'': 0}, model_id=f'{a.model_path}/{a.model_name}',
        method={'w': ['awq_table'], 'kv': [a.kv_method]},
        seqlen=proto['seqlen'], min_seqlen=proto['min_seqlen'], n_sample=a.n_sample or proto['n_sample'],
        datasets=[proto['dataset']], dtype=process_dtype('bfloat16'),
        bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
        group_size={'w': 128, 'k': [[128]], 'v': [[128]]},
        residual_length=proto['residual_length'], attn_sink=proto['attn_sink'],
        k_quant_scheme='channel', v_quant_scheme='token', loss_func=proto['loss_func'],
        last_tokens=proto['last_tokens'], awq_table=a.awq_table, doc_ids=a.doc_ids)
    rows = []
    lfs = a.loss_funcs or [proto['loss_func']]
    for i in pick:
        row = dict(idx=i, wbits=A[i][2], search_loss=A[i][1], uniform4=i in uni4, kv_method=a.kv_method)
        for lf in lfs:
            m, _ = ev.eval(acc, A[i][0], 'loss', loss_func=lf, stride=proto['stride'],
                           prefill_prompt=proto['prefill_prompt'], score=proto.get('score', 'last'))
            row['heldout_' + lf] = float(list(m.values())[0])
        row['heldout_loss'] = row['heldout_' + lfs[0]]
        rows.append(row)
        print(f"[heldout] idx {i} wbits {A[i][2]:.3f} search {A[i][1]:.4f} held-out "
              + ' '.join(f"{lf} {row['heldout_' + lf]:.4f}" for lf in lfs)
              + f"{'  <- uniform 4-bit' if i in uni4 else ''}", flush=True)
    json.dump(rows, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
