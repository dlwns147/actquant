"""determinism_probe.py — token-level determinism probe for the post_search eval path.

Mirrors run_final's evaluator construction, samples second_search arch 296 (the same
arch that jobs 582146/582147 selected), and does GREEDY generation on a fixed long
prompt several times to localise where (if anywhere) nondeterminism enters:

  run1 vs run2 : SAME quantized model, regenerate            -> pure generation determinism
  run3         : RE-SAMPLE (re-quantize qeft) then generate  -> online-quant determinism
  (cross-node) : compare the saved token files from n57 vs n58 -> hardware/kernel determinism

Saves generated token ids to determinism_probe_out/<node>.json so a second run on a
different node can be diffed offline.
"""
import os, json, socket, argparse
import torch

from post_search import build_parser
from utils.func import init_run, configure_model_cache
from utils.data import get_tokenizer
from evaluator import LlamaEvaluator

STATS = ('save/second_search/2606231052_Llama-3.1-8B-Instruct_joint_hqq_kivi_think_'
         'rbf_doe500_it200n50_sk8_s0/iter_200.stats')
ARCH_IDX = 296
OUT_DIR = 'determinism_probe_out'
MODEL_PATH = '/SSD/huggingface/meta-llama'
MODEL_NAME = 'Llama-3.1-8B-Instruct'
OUTLIER = ('outlier/Llama-3.1-8B-Instruct/w16_r32_64_96_128_wikitext2/outlier.pth')


def build_args():
    # mirror post_search.sh exactly for the eval-relevant knobs
    argv = [
        '--gpu_id', '0', '--model_path', MODEL_PATH, '--model_name', MODEL_NAME,
        '--config', 'config/llama.json', '--dtype', 'bfloat16',
        '--w_method', 'qeft', '--kv_method', 'kivi', 'think',
        '--w_bits', '2', '3', '4', '--k_bits', '2', '4', '--v_bits', '2', '4',
        '--w_group_size', '128', '--k_group_size', '128', '--k_group_size', '128',
        '--v_group_size', '128', '--v_group_size', '128',
        '--residual_length', '128', '--attn_sink', '8',
        '--k_quant_scheme', 'channel', '--v_quant_scheme', 'token',
        '--outlier_path', OUTLIER, '--seed', '0',
        '--metric', 'ppl', '--loss_func', 'cross_entropy',
        '--datasets', 'wikitext2', '--n_token', '16384',
        '--second_expr', STATS,
    ]
    return build_parser().parse_args(argv)


def make_evaluator(args, ctx):
    model_id = f'{args.model_path}/{args.model_name}'
    return LlamaEvaluator(
        ctx.config, accelerator=ctx.accelerator, model_id=model_id,
        method={'w': args.w_method, 'kv': args.kv_method},
        quant_model_paths=args.quant_model_paths,
        outlier=torch.load(args.outlier_path) if args.outlier_path else None,
        seqlen=args.seqlen, min_seqlen=args.min_seqlen, n_sample=args.n_sample,
        datasets=args.datasets, device_map=ctx.device_map, dtype=ctx.dtype,
        bits={'w': args.w_bits, 'k': args.k_bits, 'v': args.v_bits},
        group_size=ctx.group_size, residual_length=args.residual_length,
        attn_sink=args.attn_sink,
        k_quant_scheme=args.k_quant_scheme, v_quant_scheme=args.v_quant_scheme,
        loss_func=args.loss_func, last_tokens=args.last_tokens,
        use_key_token=args.use_key_token, trunc_len=args.trunc_len,
        sliding_window=args.sliding_window, alpha=args.alpha, beta=args.beta,
        key_token_path=args.key_token_path), model_id


def long_prompt(tok):
    # ~3k-token code-ish prompt (lcc is the noisiest LongBench task → most likely to
    # surface divergence). Fixed text → deterministic input.
    block = ("def solve(a, b):\n    # accumulate a running total over the inputs\n"
             "    total = 0\n    for i in range(len(a)):\n"
             "        total += a[i] * b[i] + (a[i] - b[i])\n"
             "    return total\n\n"
             "class Graph:\n    def __init__(self, n):\n        self.n = n\n"
             "        self.adj = [[] for _ in range(n)]\n"
             "    def add_edge(self, u, v, w):\n        self.adj[u].append((v, w))\n\n")
    text = block * 80
    ids = tok(text, return_tensors='pt').input_ids
    return ids[:, :3000]


@torch.no_grad()
def gen(model, input_ids):
    out = model.generate(input_ids=input_ids.to(model.device),
                         max_new_tokens=256, num_beams=1, do_sample=False,
                         temperature=1.0)
    return out[0, input_ids.shape[1]:].tolist()


def first_div(a, b):
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return -1 if len(a) == len(b) else n


def main():
    node = os.environ.get('SLURMD_NODENAME', socket.gethostname())
    print(f"[probe] node={node}")
    args = build_args()
    ctx = init_run(args)
    tok = get_tokenizer(f'{args.model_path}/{args.model_name}')
    archive = json.load(open(STATS))['archive']
    arch = archive[ARCH_IDX][0]
    print(f"[probe] arch{ARCH_IDX} stored jsd={archive[ARCH_IDX][1]:.6f} "
          f"w={archive[ARCH_IDX][2]:.4f} effkv={archive[ARCH_IDX][3]:.4f}")

    evaluator, model_id = make_evaluator(args, ctx)
    inp = long_prompt(tok)
    print(f"[probe] prompt tokens={inp.shape[1]}")

    # run1, run2: same quantized model
    model = evaluator.sample(arch)
    configure_model_cache(args, model, use_cache=True)
    g1 = gen(model, inp)
    g2 = gen(model, inp)
    # run3: re-sample (re-quantize qeft) then generate
    model3 = evaluator.sample(arch)
    configure_model_cache(args, model3, use_cache=True)
    g3 = gen(model3, inp)

    print(f"[probe] run1==run2 (same model, regen)      : {g1==g2}  first_div={first_div(g1,g2)}")
    print(f"[probe] run1==run3 (re-quantize qeft)        : {g1==g3}  first_div={first_div(g1,g3)}")
    print(f"[probe] g1[:16]={g1[:16]}")
    print(f"[probe] g3[:16]={g3[:16]}")

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, f'{node}.json'), 'w') as f:
        json.dump(dict(node=node, g1=g1, g2=g2, g3=g3,
                       jsd=archive[ARCH_IDX][1]), f)
    print(f"[probe] saved {OUT_DIR}/{node}.json")


if __name__ == '__main__':
    main()
