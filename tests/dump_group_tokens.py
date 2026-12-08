"""Dump the scored-window copy structure of one metric GROUP (finding 38), standalone.

NOTE: correlation.py now writes the same file (utils.data.write_token_ref) the first
time a job builds that group, so this script is only needed for a group no job will
build, or to regenerate one.

CPU only: tokenizer + data loaders, no model, no GPU. The documents a group scores
are arch-independent (fixed corpus, data_seed and layout), so ONE run of this
serves every arch's per-token dump written by kind='token_stats' tasks — the rows
line up by (document index, position inside the scored window), which is exactly
how both walk the loader.

Per scored position it records:
    token_id   the reference token being predicted
    is_copy    1 if that token already occurred earlier in the same sequence
    dist       tokens back to its previous occurrence (0 = first occurrence)
    in_answer  1 if the previous occurrence is inside the scored window itself
That is the retrieval/copy structure KV-cache quantization is expected to break,
so `JSD on copy tokens` and friends can be scored offline from existing dumps.

    python tests/dump_group_tokens.py --model_path /SSD/huggingface/meta-llama \
        --model_name Llama-3.1-8B-Instruct --group B_lt128_chat_n32
writes save/token_ref/<model>_<group>.npz
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.data import get_loader, get_tokenizer, copy_structure, token_ref_path  # noqa: E402
from utils.metric_specs import GROUPS                     # noqa: E402


def dump_group(model_path, model_name, group, seed=0, out_dir='save/token_ref'):
    spec = GROUPS[group]
    model_id = f'{model_path}/{model_name}'
    tokenizer = get_tokenizer(model_id)
    data_seed = int(spec.get('data_seed', seed))
    payload = {}
    for dataset in spec['datasets']:
        loader = get_loader(dataset, model=model_id, n_sample=spec['n_sample'],
                            batch_size=1, train=True, seed=data_seed,
                            seqlen=spec['seqlen'], min_seqlen=spec['min_seqlen'],
                            answer_tokens=spec['last_tokens'])
        r = copy_structure(loader, spec['last_tokens'])
        payload.update({f'{dataset}|{k}': v for k, v in r.items()})
        print(f"[token_ref] {group}/{dataset}: {int(r['doc'].max()) + 1} sequences, "
              f"{len(r['doc'])} scored positions, copy {r['is_copy'].mean() * 100:.1f}% "
              f"(previous occurrence inside the scored window: "
              f"{r['in_answer'][r['is_copy'] == 1].mean() * 100:.1f}%)")
    os.makedirs(out_dir, exist_ok=True)
    path = token_ref_path(model_name, group, out_dir)
    np.savez_compressed(path, **payload)
    print(f'[token_ref] -> {path}')
    return path


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model_path', default='/SSD/huggingface/meta-llama')
    ap.add_argument('--model_name', default='Llama-3.1-8B-Instruct')
    ap.add_argument('--group', required=True, help='metric_specs GROUPS key, e.g. B_lt128_chat_n32')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out_dir', default='save/token_ref')
    a = ap.parse_args()
    dump_group(a.model_path, a.model_name, a.group, a.seed, a.out_dir)
