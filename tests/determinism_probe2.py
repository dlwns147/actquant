"""determinism_probe2.py — context-LENGTH sweep for cross-node determinism.

probe v1 showed: at 3000-token ctx, quant + generation + cross-node are all
bit-identical. But the real LongBench lcc divergence (582146 n57 vs 582147 n58,
lcc 64.70 vs 48.58) happens on real code prompts. Hypothesis: the divergence is
context-length triggered (attention-kernel dispatch differs across nodes at long
ctx). This probe quantizes ONCE (re-quant proven deterministic), then greedily
generates at several context lengths and saves the tokens so n57/n58 can be diffed
per length → locate the length threshold where cross-node determinism breaks.
"""
import os, json, socket
import torch

from post_search import build_parser
from utils.func import init_run, configure_model_cache
from utils.data import get_tokenizer
from evaluator import LlamaEvaluator

STATS = ('save/second_search/2606231052_Llama-3.1-8B-Instruct_joint_hqq_kivi_think_'
         'rbf_doe500_it200n50_sk8_s0/iter_200.stats')
ARCH_IDX = 296
OUT_DIR = 'determinism_probe2_out'
MODEL_PATH = '/SSD/huggingface/meta-llama'
MODEL_NAME = 'Llama-3.1-8B-Instruct'
OUTLIER = 'outlier/Llama-3.1-8B-Instruct/w16_r32_64_96_128_wikitext2/outlier.pth'
CTX_LENS = [3000, 6000, 9000, 12000]
GEN = 200


def build_args():
    argv = ['--gpu_id', '0', '--model_path', MODEL_PATH, '--model_name', MODEL_NAME,
            '--config', 'config/llama.json', '--dtype', 'bfloat16',
            '--w_method', 'qeft', '--kv_method', 'kivi', 'think',
            '--w_bits', '2', '3', '4', '--k_bits', '2', '4', '--v_bits', '2', '4',
            '--w_group_size', '128', '--k_group_size', '128', '--k_group_size', '128',
            '--v_group_size', '128', '--v_group_size', '128',
            '--residual_length', '128', '--attn_sink', '8',
            '--k_quant_scheme', 'channel', '--v_quant_scheme', 'token',
            '--outlier_path', OUTLIER, '--seed', '0',
            '--metric', 'ppl', '--loss_func', 'cross_entropy',
            '--datasets', 'wikitext2', '--n_token', '16384', '--second_expr', STATS]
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
        attn_sink=args.attn_sink, k_quant_scheme=args.k_quant_scheme,
        v_quant_scheme=args.v_quant_scheme, loss_func=args.loss_func,
        last_tokens=args.last_tokens, use_key_token=args.use_key_token,
        trunc_len=args.trunc_len, sliding_window=args.sliding_window,
        alpha=args.alpha, beta=args.beta, key_token_path=args.key_token_path)


def base_ids(tok):
    block = ("def solve(a, b):\n    total = 0\n    for i in range(len(a)):\n"
             "        total += a[i] * b[i] + (a[i] - b[i])\n    return total\n\n"
             "class Graph:\n    def __init__(self, n):\n        self.n = n\n"
             "        self.adj = [[] for _ in range(n)]\n"
             "    def add_edge(self, u, v, w):\n        self.adj[u].append((v, w))\n\n")
    return tok(block * 400, return_tensors='pt').input_ids


@torch.no_grad()
def gen(model, ids):
    out = model.generate(input_ids=ids.to(model.device), max_new_tokens=GEN,
                         num_beams=1, do_sample=False, temperature=1.0)
    return out[0, ids.shape[1]:].tolist()


def main():
    node = os.environ.get('SLURMD_NODENAME', socket.gethostname())
    args = build_args()
    ctx = init_run(args)
    tok = get_tokenizer(f'{args.model_path}/{args.model_name}')
    arch = json.load(open(STATS))['archive'][ARCH_IDX][0]
    evaluator = make_evaluator(args, ctx)
    model = evaluator.sample(arch)
    configure_model_cache(args, model, use_cache=True)
    full = base_ids(tok)
    res = {}
    for L in CTX_LENS:
        if full.shape[1] < L:
            continue
        g = gen(model, full[:, :L])
        res[L] = g
        print(f"[probe2] node={node} ctx={L} gen[:12]={g[:12]}")
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, f'{node}.json'), 'w') as f:
        json.dump(dict(node=node, res=res), f)
    print(f"[probe2] saved {OUT_DIR}/{node}.json")


if __name__ == '__main__':
    main()
