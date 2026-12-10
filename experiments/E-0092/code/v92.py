"""E-0092 vLLM engine for the project arms (venv /SSD/actquant_rloop/venv_vllm).
  build(arm) -> vllm.LLM with: weights (fp16 = original Qwen3-8B BF16; w4* = the E-0085 AWQ-table W4 export, dequantized
  BF16), the KIVI fake-quant KV hook (kvq.py) configured for the arm, Triton attention backend (FLASH_ATTN cannot run on this driver, see kvq.install_vllm), in-process engine core,
  no prefix caching, no chunked prefill (max_num_batched_tokens = max_model_len), piecewise CUDA graphs (attention and the
  hook run eagerly between graph pieces).
Smoke / timing CLI:
  python code/v92.py --arm w4kv2 --n 8 --max_tokens 1024 --out results/smoke/vllm_w4kv2.jsonl [--gpu_util 0.38]"""
import argparse, json, os, sys, time
os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING', '0')
os.environ.setdefault('HF_HUB_OFFLINE', '1'); os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kvq

BASE = '/SSD/huggingface/Qwen/Qwen3-8B'
W4 = '/SSD/actquant_rloop/E-0092/qwen3-8b-w4'
ARMS = {'fp16': (BASE, None), 'w4': (W4, None), 'w4kv4': (W4, (4, 4)), 'w4kv3': (W4, (4, 3)), 'w4kv2': (W4, (4, 2)),
        'kv4': (BASE, (4, 4)), 'kv3': (BASE, (3, 3)), 'kv2': (BASE, (2, 2))}


def build(arm, gpu_util=0.38, kv_gib=16, max_model_len=20480, max_num_seqs=128, arch_q=None, weights=None, seed=0, backend='TRITON_ATTN', model=None, **kw):
    """model: override the weight path (smoke on a small model when the 8B does not fit the shared GPU); kw: extra LLM args."""
    path, kv = ARMS.get(arm, (weights, None))
    path = model or path
    kvq.install_vllm(backend)
    if arch_q is not None: kvq.configure(arch_q)
    elif kv is not None:
        import json as _j
        kvq.configure(kv=kv, n_layers=_j.load(open(f'{path}/config.json'))['num_hidden_layers'])
    else: kvq.CFG['on'] = False
    from vllm import LLM
    return LLM(model=path, tokenizer=model or BASE, dtype='bfloat16', attention_backend=backend, enable_prefix_caching=False,
               enable_chunked_prefill=False, max_num_batched_tokens=max_model_len, max_model_len=max_model_len,
               gpu_memory_utilization=gpu_util, kv_cache_memory_bytes=int(kv_gib * 2**30), max_num_seqs=max_num_seqs, compilation_config={'cudagraph_mode': 'PIECEWISE'},
               seed=seed, max_logprobs=20, **kw)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--arm', required=True); ap.add_argument('--n', type=int, default=8)
    ap.add_argument('--max_tokens', type=int, default=1024); ap.add_argument('--out', required=True); ap.add_argument('--gpu_util', type=float, default=0.38)
    ap.add_argument('--kv_gib', type=float, default=16); ap.add_argument('--max_model_len', type=int, default=20480)
    ap.add_argument('--items', default='/SSD/actquant_rloop/work/rloop/experiments/E-0085/results/items/math.json')
    a = ap.parse_args(); t0 = time.time()
    import torch
    from vllm import SamplingParams
    llm = build(a.arm, gpu_util=a.gpu_util, kv_gib=a.kv_gib, max_model_len=a.max_model_len); t_load = time.time() - t0
    tok = llm.get_tokenizer(); SUF = '\nPlease reason step by step, and put your final answer within \\boxed{}.'
    items = json.load(open(a.items))[:a.n]
    prompts = [tok.apply_chat_template([{'role': 'user', 'content': x['problem'] + SUF}], tokenize=False, add_generation_prompt=True, enable_thinking=True) for x in items]
    ids = [tok(p, add_special_tokens=False).input_ids for p in prompts]
    sp = SamplingParams(temperature=0, max_tokens=a.max_tokens, logprobs=2, ignore_eos=False)
    s0 = dict(kvq.STATS); t1 = time.time()
    outs = llm.generate([{'prompt_token_ids': x} for x in ids], sp, use_tqdm=False)
    dt = time.time() - t1; ds = {k: kvq.STATS[k] - s0[k] for k in s0}
    ntok = sum(len(o.outputs[0].token_ids) for o in outs)
    # expected hook work: positions written per request = prompt + generated - 1 (the last sampled token is never fed back)
    Ns = [len(i) + len(o.outputs[0].token_ids) - 1 for i, o in zip(ids, outs)]
    exp = dict(prefill_tok=sum(len(i) for i in ids), v_tok=sum(max(0, N - kvq.R - kvq.SINK) for N in Ns), k_blk=sum(N // kvq.R for N in Ns))
    with open(a.out, 'w') as f:
        for x, i, o in zip(items, ids, outs):
            c = o.outputs[0]; lp = [sorted(d.values(), key=lambda z: z.rank) for d in c.logprobs]
            f.write(json.dumps(dict(arm=a.arm, id=x['id'], prompt_len=len(i), n_tokens=len(c.token_ids), finish=c.finish_reason, gen_ids=list(c.token_ids),
                                    margins=[round(z[0].logprob - z[1].logprob, 3) if len(z) > 1 else None for z in lp], text=c.text)) + '\n')
    summ = dict(arm=a.arm, hook_on=kvq.CFG['on'], n=len(items), max_tokens=a.max_tokens, gen_tokens=ntok, sec=dt, tok_per_s=ntok / dt, load_sec=t_load,
                hook_stats=ds, hook_expected=exp, hook_counts_match=all(ds[k] == exp[k] for k in exp) if kvq.CFG['on'] else None,
                peak_torch_gib=torch.cuda.max_memory_allocated() / 2**30, finish=[o.outputs[0].finish_reason for o in outs])
    print('SUMMARY ' + json.dumps(summ), flush=True)
    with open(a.out.replace('.jsonl', '.summary.json'), 'w') as f: json.dump(summ, f, indent=1)
