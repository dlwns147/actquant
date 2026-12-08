"""determinism_probe3.py — distinguish quant-weight vs forward-FP reproducibility.

Token-level probes (probe1/2) only compared argmax → insensitive. This probe
compares, across two processes/nodes:
  (1) a checksum of ALL quantized weights/buffers after evaluator.sample(arch)
      → are the QEFT-quantized weights bit-identical across processes?
  (2) the raw logits of a single forward pass on a fixed prompt
      → max |Δlogit| across runs (FP-level ~1e-5 vs weight-level ~1e-2 vs 0)
No generation needed. Save to determinism_probe3_out/<node>.json for cross-run diff.
"""
import os, json, socket, hashlib
import torch

from post_search import build_parser
from utils.func import init_run, configure_model_cache
from utils.data import get_tokenizer
from evaluator import LlamaEvaluator

STATS = ('save/second_search/2606231052_Llama-3.1-8B-Instruct_joint_hqq_kivi_think_'
         'rbf_doe500_it200n50_sk8_s0/iter_200.stats')
ARCH_IDX = 296
OUT_DIR = 'determinism_probe3_out'
MODEL_PATH = '/SSD/huggingface/meta-llama'
MODEL_NAME = 'Llama-3.1-8B-Instruct'
OUTLIER = 'outlier/Llama-3.1-8B-Instruct/w16_r32_64_96_128_wikitext2/outlier.pth'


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


def weight_fingerprint(model):
    """Per-tensor float64-sum checksum + a global blake2 hash over raw bytes of
    every param and buffer. Bit-identical weights → identical hash."""
    h = hashlib.blake2b(digest_size=16)
    fsum = 0.0
    n = 0
    for name, t in list(model.named_parameters()) + list(model.named_buffers()):
        if t is None or t.numel() == 0:
            continue
        x = t.detach()
        # float64 running sum (order-stable per tensor) + byte hash
        try:
            fsum += float(x.double().sum().item())
        except Exception:
            fsum += float(x.float().sum().item())
        h.update(x.float().cpu().contiguous().numpy().tobytes())
        n += 1
    return dict(nten=n, fsum=fsum, hash=h.hexdigest())


def main():
    node = os.environ.get('SLURMD_NODENAME', socket.gethostname())
    args = build_args()
    ctx = init_run(args)
    tok = get_tokenizer(f'{args.model_path}/{args.model_name}')
    arch = json.load(open(STATS))['archive'][ARCH_IDX][0]
    evaluator = make_evaluator(args, ctx)
    model = evaluator.sample(arch)

    fp = weight_fingerprint(model)
    print(f"[probe3] node={node} WEIGHT nten={fp['nten']} fsum={fp['fsum']!r} hash={fp['hash']}")

    # single deterministic forward (no generation, no cache) → raw logits
    configure_model_cache(args, model, use_cache=False)
    text = ("The quick brown fox jumps over the lazy dog. " * 50 +
            "In computer science, a binary search tree is a data structure that ")
    ids = tok(text, return_tensors='pt').input_ids.to(model.device)
    with torch.no_grad():
        out = model(ids)
        logits = out.logits[0, -1].float().cpu()
    top = torch.topk(logits, 5)
    print(f"[probe3] node={node} LOGIT last-pos argmax={int(top.indices[0])} "
          f"top5_idx={top.indices.tolist()} top5_val={[round(v,6) for v in top.values.tolist()]}")
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, f'{node}.json'), 'w') as f:
        json.dump(dict(node=node, weight=fp,
                       logit_top5_idx=top.indices.tolist(),
                       logit_top5_val=top.values.tolist(),
                       logit_full_sum=float(logits.double().sum().item()),
                       logit_argmax=int(top.indices[0])), f)
    print(f"[probe3] saved {OUT_DIR}/{node}.json")


if __name__ == '__main__':
    main()
