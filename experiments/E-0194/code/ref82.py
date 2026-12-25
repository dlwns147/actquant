"""ref82.py [smoke]: the wholly uncompressed model (original BF16 weights, BF16 state and KV, stock vLLM, as ref17.py) on the 634 benchmark items, seeds of bHC and bHC2, no penalty, cap 16,384 -> E-0194/b/ref82_{1,2}.jsonl. Splits the items into those the original finishes within 16,384 tokens and the rest (user 12-25)"""
import json,os,sys,time
os.environ.setdefault('VLLM_WORKER_MULTIPROC_METHOD','spawn')
def main():
    from vllm import LLM,SamplingParams
    R='/SSD/actquant_rloop/';sm=sys.argv[1:]==['smoke'];llm=LLM(model=os.environ['M4B'],dtype='bfloat16',max_model_len=16384+4096,max_num_seqs=200,gpu_memory_utilization=.9,seed=0,limit_mm_per_prompt={'image':0,'video':0},attention_backend='TRITON_ATTN')
    for s,z in((1,''),(2,'2')):
        rows=[x for k in range(8) for x in json.load(open(R+f'E-0191/specs/bHC{z}_{k:02d}.json'))['rows']];assert len(rows)==634;rows=rows[:8] if sm else rows;cap=300 if sm else 16384;t=time.time()
        res=llm.generate([dict(prompt_token_ids=x['prompt_ids']) for x in rows],[SamplingParams(temperature=1.0,top_k=20,top_p=.95,max_tokens=cap,seed=int(x['seed']),stop_token_ids=[248046]) for x in rows])
        with open(R+f'E-0194/b/ref82{"smoke" if sm else ""}_{s}.jsonl','w') as f:
            for x,r in zip(rows,res): g=list(r.outputs[0].token_ids);f.write(json.dumps(dict(group=x['group'],meta=x['meta'],gen=g,stopped=r.outputs[0].finish_reason=='stop',seed=x['seed']))+'\n')
        L=[len(r.outputs[0].token_ids) for r in res];print(f'[ref82] seed set {s}: rows {len(L)} mean {sum(L)/len(L):.0f} at cap {sum(l>=cap for l in L)} {sum(L)/(time.time()-t):.0f} tok/s',flush=True)
if __name__=='__main__': main()
