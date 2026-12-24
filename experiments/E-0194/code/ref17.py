"""ref17.py MODEL(w16|w4) OUT [n]: step 17 reference, NOTHING compressed but (for w4) the weights: stock vLLM, BF16 state and KV. The 200 development prompts (spec rows' prompt_ids and seeds), penalty 0 then 1.5, max 32,768 tokens (so unfinished at 16,384 and at the card's 32,768 both come from one run)"""
import json,os,sys,time
os.environ.setdefault('VLLM_WORKER_MULTIPROC_METHOD','spawn')
def main():
    from vllm import LLM,SamplingParams
    R='/SSD/actquant_rloop/';w,out=sys.argv[1:3];n=int(sys.argv[3]) if len(sys.argv)>3 else 200;rows=[x for h in 'ab' for x in json.load(open(R+f'E-0191/specs/fL22_0{h}.json'))['rows']][:n]
    llm=LLM(model=os.environ['M4B'] if w=='w16' else R+'models/q35_4b_w4awqclipstd_bf16',dtype='bfloat16',max_model_len=32768+1024,max_num_seqs=200,gpu_memory_utilization=.9,seed=0,limit_mm_per_prompt={'image':0,'video':0},attention_backend='TRITON_ATTN')
    cap=300 if n<200 else 32768
    for p in(0.0,1.5):
        t=time.time();res=llm.generate([dict(prompt_token_ids=x['prompt_ids']) for x in rows],[SamplingParams(temperature=1.0,top_k=20,top_p=.95,presence_penalty=p,max_tokens=cap,seed=int(x['seed']),stop_token_ids=[248046]) for x in rows])
        with open(f'{out}_{p:g}.jsonl','w') as f:
            for x,r in zip(rows,res): g=list(r.outputs[0].token_ids);f.write(json.dumps(dict(group=x['group'],meta=x['meta'],gen=g,stopped=r.outputs[0].finish_reason=='stop',seed=x['seed']))+'\n')
        L=[len(r.outputs[0].token_ids) for r in res];print(f'[ref17] {w} penalty {p}: rows {len(L)} mean {sum(L)/len(L):.0f} at cap {sum(l>=cap for l in L)} {sum(L)/(time.time()-t):.0f} tok/s',flush=True)
if __name__=='__main__': main()
