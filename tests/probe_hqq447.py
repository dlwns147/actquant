"""probe_hqq447.py — isolate W(qeft) vs KV as the cause of arch447's ppl spike.

arch447 (uniform 4-bit W, 0 outliers, AGGRESSIVE KV: 2-bit V x7 + prune64) benchmarks
to ppl ~12.5 despite low search JSD. Is it (a) a QEFT 0-outlier W bug, or (b) the
aggressive KV? Test: quantize arch447's W ONCE (qeft), then measure ppl with
  (1) the ORIGINAL aggressive KV   -> should reproduce ~12.5
  (2) a CLEAN KV (all 4-bit gs128, no prune) by overwriting kivi_config in place
      (NO W re-quant) -> if ppl drops to ~7-8, the W is FINE and KV is the cause;
      if it stays ~12, the qeft W is the culprit.
Matches the 260628 protocol: answer-phase ppl (prefill_prompt, last_tokens=512, stride128).
"""
import os, sys, json, copy
# tests/ 에 있으므로 상위(search/)를 import 경로에 추가
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import torch
from post_search import build_parser
from utils.func import init_run, configure_model_cache
from evaluator import LlamaEvaluator

STATS = ('save/second_search/2606231052_Llama-3.1-8B-Instruct_joint_hqq_kivi_think_'
         'rbf_doe500_it200n50_sk8_s0/iter_200.stats')
ARCH_IDX = 447
MODEL_PATH = '/SSD/huggingface/meta-llama'; MODEL_NAME = 'Llama-3.1-8B-Instruct'
OUTLIER = 'outlier/Llama-3.1-8B-Instruct/w16_r32_64_96_128_wikitext2/outlier.pth'


def build_args():
    argv = ['--gpu_id','0','--model_path',MODEL_PATH,'--model_name',MODEL_NAME,
            '--config','config/llama.json','--dtype','bfloat16',
            '--w_method','hqq','--kv_method','kivi','think',
            '--w_bits','2','3','4','--k_bits','2','4','--v_bits','2','4',
            '--w_group_size','128','--k_group_size','128','--k_group_size','128',
            '--v_group_size','128','--v_group_size','128',
            '--residual_length','128','--attn_sink','8',
            '--k_quant_scheme','channel','--v_quant_scheme','token',
            '--outlier_path',OUTLIER,'--seed','0',
            '--metric','ppl','--loss_func','cross_entropy',
            '--datasets','wikitext2','c4','--n_token','16384','--n_sample','128',
            '--seqlen','2048','--min_seqlen','2048',
            '--stride','128','--prefill_prompt','--last_tokens','512',
            '--second_expr',STATS]
    return build_parser().parse_args(argv)


def measure(args, ctx, evaluator, arch, tag):
    m,_ = evaluator.eval(ctx.accelerator, arch, 'ppl', model=evaluator.model,
                         loss_func='cross_entropy', stride=128, prefill_prompt=True)
    print(f"[probe_wkv] {tag}: ppl = {dict(m)}")
    return m


def main():
    args = build_args(); ctx = init_run(args)
    arch = json.load(open(STATS))['archive'][ARCH_IDX][0]
    model_id = f'{args.model_path}/{args.model_name}'
    evaluator = LlamaEvaluator(
        ctx.config, accelerator=ctx.accelerator, model_id=model_id,
        method={'w':args.w_method,'kv':args.kv_method}, quant_model_paths=['/SSD/hqq/Llama-3.1-8B-Instruct_2bit_128gs_1axis_bfloat16','/SSD/hqq/Llama-3.1-8B-Instruct_3bit_128gs_1axis_bfloat16','/SSD/hqq/Llama-3.1-8B-Instruct_4bit_128gs_1axis_bfloat16'],
        outlier=torch.load(args.outlier_path), seqlen=args.seqlen,
        min_seqlen=args.min_seqlen, n_sample=args.n_sample, datasets=args.datasets,
        device_map=ctx.device_map, dtype=ctx.dtype,
        bits={'w':args.w_bits,'k':args.k_bits,'v':args.v_bits},
        group_size=ctx.group_size, residual_length=args.residual_length,
        attn_sink=args.attn_sink, k_quant_scheme=args.k_quant_scheme,
        v_quant_scheme=args.v_quant_scheme, loss_func=args.loss_func,
        last_tokens=args.last_tokens)

    # (1) original arch447: qeft 4-bit W + AGGRESSIVE KV
    evaluator.sample(arch)
    configure_model_cache(args, evaluator.model, use_cache=True)
    measure(args, ctx, evaluator, arch, "HQQ W + aggressive KV")

    # (2) SAME quantized W, overwrite kivi_config to CLEAN KV (all 4-bit, gs128, no prune)
    L = len(arch['q']['k'])
    kc = evaluator.model.config.kivi_config
    kc.k_bits = [4]*L; kc.v_bits = [4]*L
    kc.k_group_size = [128]*L; kc.v_group_size = [128]*L
    kc.k_pruning_dim = [0]*L; kc.v_pruning_dim = [0]*L
    # arch with clean KV so get_net_info/eval bookkeeping matches (W untouched)
    arch_clean = copy.deepcopy(arch)
    arch_clean['q']['k'] = [[4,128]]*L; arch_clean['q']['v'] = [[4,128]]*L
    arch_clean['p'] = {'k':[0]*L, 'v':[0]*L}
    configure_model_cache(args, evaluator.model, use_cache=True)
    measure(args, ctx, evaluator, arch_clean, "HQQ W + clean KV")
    print("[probe_wkv] DONE")


if __name__ == '__main__':
    main()
