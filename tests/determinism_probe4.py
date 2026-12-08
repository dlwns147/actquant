"""determinism_probe4.py — does generation on REAL lcc input diverge run-to-run?

probe1/2 showed same-process regen is identical on SYNTHETIC input; probe3 showed
weights+single-forward logits are bit-identical cross-node. Yet real LongBench lcc
predictions differ 288/300 between two runs. Hypothesis: a data-dependent
nondeterministic op in the decode/KIVI-cache path that only flips on real
low-confidence inputs. This probe builds the EXACT LongBench lcc prompt for a few
samples and greedily generates TWICE in the SAME process (+ saves tokens for
cross-node diff). If same-process regen differs on real input -> nondeterministic
op confirmed.
"""
import os, json, socket
import torch
from datasets import load_dataset

from post_search import build_parser
from utils.func import init_run, configure_model_cache
from utils.data import get_tokenizer
from evaluator import LlamaEvaluator
from utils.longbench import _prepare_prompt

STATS = ('save/second_search/2606231052_Llama-3.1-8B-Instruct_joint_hqq_kivi_think_'
         'rbf_doe500_it200n50_sk8_s0/iter_200.stats')
ARCH_IDX = 296
OUT_DIR = 'determinism_probe4_out'
MODEL_PATH = '/SSD/huggingface/meta-llama'
MODEL_NAME = 'Llama-3.1-8B-Instruct'
OUTLIER = 'outlier/Llama-3.1-8B-Instruct/w16_r32_64_96_128_wikitext2/outlier.pth'
LB_CONFIG = 'utils/longbench_config'
N_SAMPLES = 6
MAX_GEN = 64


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


@torch.no_grad()
def gen(model, ids):
    out = model.generate(input_ids=ids, max_new_tokens=MAX_GEN, num_beams=1,
                         do_sample=False, temperature=1.0)
    return out[0, ids.shape[1]:].tolist()


def main():
    node = os.environ.get('SLURMD_NODENAME', socket.gethostname())
    args = build_args()
    ctx = init_run(args)
    tok = get_tokenizer(f'{args.model_path}/{args.model_name}')
    model2maxlen = json.load(open(os.path.join(LB_CONFIG, 'model2maxlen.json')))
    dataset2prompt = json.load(open(os.path.join(LB_CONFIG, 'dataset2prompt.json')))
    max_length = model2maxlen[MODEL_NAME]
    prompt_format = dataset2prompt['lcc']

    arch = json.load(open(STATS))['archive'][ARCH_IDX][0]
    evaluator = make_evaluator(args, ctx)
    model = evaluator.sample(arch)
    configure_model_cache(args, model, use_cache=True)

    data = load_dataset('THUDM/LongBench', 'lcc_e', split='test')
    out = []
    for i in range(N_SAMPLES):
        prompt = _prepare_prompt(tok, data[i], max_length, prompt_format, 'lcc', MODEL_NAME)
        ids = tok(prompt, truncation=False, return_tensors='pt').input_ids.to(model.device)
        g1 = gen(model, ids)
        g2 = gen(model, ids)                       # SAME process, regen
        same = (g1 == g2)
        fd = next((j for j in range(min(len(g1), len(g2))) if g1[j] != g2[j]), -1)
        print(f"[probe4] node={node} sample={i} ctxlen={ids.shape[1]} "
              f"same_process_regen={'IDENTICAL' if same else f'DIFFER@{fd}'}")
        out.append(dict(i=i, ctxlen=int(ids.shape[1]), g1=g1, g2=g2, same=same))
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, f'{node}.json'), 'w') as f:
        json.dump(dict(node=node, out=out), f)
    print(f"[probe4] saved {OUT_DIR}/{node}.json")


if __name__ == '__main__':
    main()
