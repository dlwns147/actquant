"""E-0169 p2: bf16 teacher traces (original Qwen3.5-4B weights, plain vLLM, no state/KV quantization), thinking ON, T=1.0 top_p .95 top_k 20, cap 16384.
usage: gen169.py prompts.json OUT.jsonl SHARD NSHARD   (rows appended on finish; resumable by id)"""
import json, os, sys, time
os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING', '0'); os.environ.setdefault('VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE', '0')
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
from transformers import AutoTokenizer
M = '/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B'; IM_END = 151645; CAP = 16384
pf, out, sh, ns = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
its = [x for x in json.load(open(pf)) if x['idx'] % ns == sh]
done = {json.loads(l)['id'] for l in open(out)} if os.path.exists(out) else set()
its = [x for x in its if x['id'] not in done]
tok = AutoTokenizer.from_pretrained(M)
ids = {x['id']: tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids for x in its}
MML = (max(len(v) for v in ids.values()) + CAP + 16 + 1023) // 1024 * 1024
llm = LLM(model=M, dtype='bfloat16', max_model_len=MML, gpu_memory_utilization=0.85, max_num_seqs=128, max_num_batched_tokens=MML, enable_prefix_caching=False, enable_chunked_prefill=False,
          mamba_ssm_cache_dtype='float32', seed=0, limit_mm_per_prompt={'image': 0, 'video': 0}, attention_backend='TRITON_ATTN', compilation_config={'cudagraph_mode': 'PIECEWISE'})
eng = llm.llm_engine; by = {}
for x in its:
    sp = SamplingParams(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, max_tokens=CAP, seed=169000 + x['idx'], stop_token_ids=[IM_END], skip_special_tokens=False, detokenize=False)
    eng.add_request(x['id'], TokensPrompt(prompt_token_ids=ids[x['id']]), sp); by[x['id']] = x
t0 = time.time(); n = 0
while n < len(by):
    for o in eng.step():
        if not o.finished: continue
        n += 1; x = by[o.request_id]; g = list(o.outputs[0].token_ids); stop = bool(g) and g[-1] in (IM_END, tok.eos_token_id)
        open(out, 'a').write(json.dumps(dict(id=x['id'], idx=x['idx'], n_in=len(ids[x['id']]), n_gen=len(g), gen_ids=g, ended=stop, seed=169000 + x['idx'])) + '\n')
        if n % 16 == 0: print(f'[gen169] {n}/{len(by)} {time.time() - t0:.0f}s', flush=True)
print('[gen169] done', n, time.time() - t0, flush=True)
