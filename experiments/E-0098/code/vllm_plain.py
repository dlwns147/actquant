"""E-0098 exec_16 reference ceiling: stock vLLM (venv /SSD/actquant_rloop/venvs/vllm, vLLM 0.35.0) bf16 Qwen3.5-4B (env M4B) on the bench98t
workload: the same 512 MATH items (bench98t.ITEMS order, first 512 distinct ids), chat template with thinking, cap 16,384, temperature 1,
top-k 20, top-p 0.95 (E-0100 sampler constants; vLLM's own RNG, seed per item). tok/s = generated tokens / generate() wall.
usage (vLLM venv python, PYTHONPATH unset): vllm16.py <out.json> [n=512] [max_num_seqs=512]"""
import json, os, sys, time
os.environ.setdefault("VLLM_ATTENTION_BACKEND", "TRITON_ATTN")
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
def main():
    from vllm import LLM, SamplingParams
    out = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 512; mns = int(sys.argv[3]) if len(sys.argv) > 3 else 512
    ITEMS = ['/SSD/actquant_rloop/work/rloop/experiments/E-0090/results/items/items.json',
             '/SSD/actquant_rloop/work/rloop/experiments/E-0097/results/items/new200.json', '/SSD/actquant_rloop/E-0100/short200.json']
    its, seen = [], set()
    for f in ITEMS:
        for x in json.load(open(f)):
            if x['id'] not in seen: seen.add(x['id']); its.append(x)
    its = its[:n]
    t0 = time.time()
    llm = LLM(model=os.environ['M4B'], dtype='bfloat16', max_model_len=16384 + 1024, max_num_seqs=mns, gpu_memory_utilization=0.90, seed=0, limit_mm_per_prompt={'image': 0, 'video': 0}, attention_backend='TRITON_ATTN')
    tok = llm.get_tokenizer(); tl = time.time() - t0
    prompts = [tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True) for x in its]
    sps = [SamplingParams(temperature=1.0, top_k=20, top_p=0.95, max_tokens=16384, seed=int(x['idx'])) for x in its]
    t1 = time.time(); res = llm.generate(prompts, sps); wall = time.time() - t1
    ntok = [len(r.outputs[0].token_ids) for r in res]
    rec = dict(engine='vllm-' + __import__('vllm').__version__, dtype='bf16', n=len(its), cap=16384, max_num_seqs=mns, load_s=tl, wall=wall, tok=sum(ntok),
               tok_per_s=sum(ntok) / wall, mean_len=sum(ntok) / len(ntok), hit_cap=sum(1 for t in ntok if t >= 16384), prompt_tok=sum(len(r.prompt_token_ids) for r in res))
    json.dump(dict(rec, lens=ntok), open(out, 'w'))
    print(json.dumps(rec), flush=True)

if __name__ == '__main__':
    main()
