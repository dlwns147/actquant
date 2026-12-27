"""q9_text.py (step 155 D; vLLM venv): the texts the 9B writes itself, from the non-benchmark prompts of the 4B work: the 200 prompts of E-0190/specs/dEE_0.json (160 math, 40 struct; hid n...) and the 24 calibration prompts of
E-0187/specs/rec_cal_0{0,1}.json (16 math, 8 struct). Model: the 9B with W4 (BF16 checkpoint of part A), KV and state uncompressed (the 4B's texts came from our engine with W4, 3-bit KV and exact state: a difference).
Sampling as q9_ref.py (temperature 1, top_k 20, top_p .95, seed of the row), at most 12,288 new tokens -> E-0194/q9/text/texts.jsonl (hid, set, task, seed, prompt_ids, gen). A finished file is not made again."""
import json, os
os.environ.setdefault('VLLM_WORKER_MULTIPROC_METHOD', 'spawn')
A = '/SSD/actquant_rloop/'; CAP = 12288


def prompts():
    P = {}
    for f in ('E-0187/specs/rec_cal_00.json', 'E-0187/specs/rec_cal_01.json'):
        for x in json.load(open(A + f))['rows']:
            if x['meta']['arm'] == 'R0': P.setdefault(x['meta']['hid'], dict(hid=x['meta']['hid'], set='cal', task=x['meta']['task'], seed=int(x['seed']), prompt_ids=x['prompt_ids']))
    assert len(P) == 24, len(P)
    for x in json.load(open(A + 'E-0190/specs/dEE_0.json'))['rows']:
        P.setdefault(x['meta']['hid'], dict(hid=x['meta']['hid'], set='dEE', task=x['meta']['task'], seed=int(x['seed']), prompt_ids=x['prompt_ids']))
    assert len(P) == 224 and len({tuple(x['prompt_ids']) for x in P.values()}) == 224
    return list(P.values())


def main():
    out = A + 'E-0194/q9/text/texts.jsonl'; M = A + 'E-0194/q9/q35_9b_w4awqclipstd_bf16'
    if os.path.exists(out): print('[q9text] finished before'); return
    os.makedirs(os.path.dirname(out), exist_ok=True); P = prompts()
    from vllm import LLM, SamplingParams
    llm = LLM(model=M, dtype='bfloat16', max_model_len=CAP + 4096, max_num_seqs=112, gpu_memory_utilization=.9, seed=0, limit_mm_per_prompt={'image': 0, 'video': 0}, attention_backend='TRITON_ATTN')
    res = llm.generate([dict(prompt_token_ids=x['prompt_ids']) for x in P], [SamplingParams(temperature=1.0, top_k=20, top_p=.95, max_tokens=CAP, seed=x['seed'], stop_token_ids=[248046]) for x in P])
    with open(out + '.part', 'w') as f:
        for x, r in zip(P, res): f.write(json.dumps(dict(x, gen=list(r.outputs[0].token_ids), stopped=r.outputs[0].finish_reason == 'stop')) + '\n')
    os.replace(out + '.part', out)
    n = [len(r.outputs[0].token_ids) for r in res]
    print(f'[q9text] DONE: {len(n)} texts, at least 1281 / 2048 / 8192 tokens: {sum(l >= 1281 for l in n)} / {sum(l >= 2048 for l in n)} / {sum(l >= 8192 for l in n)}')


if __name__ == '__main__': main()
