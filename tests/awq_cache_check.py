"""Does the AWQ result cache (quant/awq.py, AWQ_CACHE=<dir>) reproduce a fresh AWQ run exactly? (2026-10-08)

Three builds of the same mixed-precision W arch through get_quantized_model (the path correlation.py takes):
  1. AWQ_CACHE set, empty dir  -> AWQ search runs, result stored
  2. AWQ_CACHE unset           -> AWQ search runs again (is AWQ itself deterministic on this GPU?)
  3. AWQ_CACHE set             -> cache hit, no search
Prints the max |difference| of every linear weight 1 vs 2 and 1 vs 3, and the wall time of each build. Pass = 1 vs 3
exactly 0 (the cache is a faithful replay); 1 vs 2 tells whether per-job AWQ was ever bit-reproducible.
    python tests/awq_cache_check.py --arch_csv <archs.csv> --idx 0 [--model_name ...]
"""
import argparse, csv, json, os, shutil, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from quant.model import get_quantized_model


def weights(model):
    return {n: m.weight.detach().to('cpu', copy=True) for n, m in model.named_modules()
            if isinstance(m, torch.nn.Linear) and 'lm_head' not in n}


def build(args, cfg, arch, cache):
    if cache: os.environ['AWQ_CACHE'] = cache
    else: os.environ.pop('AWQ_CACHE', None)
    t = time.time()
    model = get_quantized_model('awq', arch=arch, model_name=f'{args.model_path}/{args.model_name}', device_map=DM,
                                group_size=128, dtype='auto', config=cfg)
    W = weights(model); dt = time.time() - t
    del model; torch.cuda.empty_cache()
    return W, dt


def maxdiff(A, B):
    return max(float((A[k].float() - B[k].float()).abs().max()) for k in A)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--arch_csv', required=True)
    p.add_argument('--idx', type=int, default=0)
    p.add_argument('--model_path', default='/SSD/huggingface/meta-llama')
    p.add_argument('--model_name', default='Llama-3.1-8B-Instruct')
    p.add_argument('--config', default='config/llama.json')
    p.add_argument('--cache', default='save/awq_cache_test')
    a = p.parse_args()
    cfg = json.load(open(a.config))[a.model_name]
    from utils.func import init_accelerator                        # the device map correlation.py uses (one GPU)
    DM = init_accelerator('0', cfg)[1]
    row = list(csv.DictReader(open(a.arch_csv)))[a.idx]
    arch = json.loads(row['arch_json'])['q']['w']
    shutil.rmtree(a.cache, ignore_errors=True)
    W1, t1 = build(a, cfg, arch, a.cache)
    W2, t2 = build(a, cfg, arch, None)
    W3, t3 = build(a, cfg, arch, a.cache)
    print(f'[awq-cache-check] build time: miss+store {t1:.0f} s | no cache {t2:.0f} s | hit {t3:.0f} s')
    print(f'[awq-cache-check] max |W| diff: fresh vs fresh {maxdiff(W1, W2):.3g} | cached vs fresh {maxdiff(W1, W3):.3g} '
          f'({len(W1)} linears)')
