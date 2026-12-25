"""ref87.py: step 87, the wholly uncompressed model (as ref82.py) writes the forced answers of d87_REF.json from its own prefixes -> E-0194/b/d87_REF.jsonl (gen = prefix + answer)"""
import json,os
os.environ.setdefault('VLLM_WORKER_MULTIPROC_METHOD','spawn')
def main():
    from vllm import LLM,SamplingParams
    R='/SSD/actquant_rloop/';llm=LLM(model=os.environ['M4B'],dtype='bfloat16',max_model_len=16384+4096,max_num_seqs=100,gpu_memory_utilization=.9,seed=0,limit_mm_per_prompt={'image':0,'video':0},attention_backend='TRITON_ATTN');rows=json.load(open(R+'E-0191/specs/d87_REF.json'))['rows']
    res=llm.generate([dict(prompt_token_ids=x['prompt_ids']+x['hist']) for x in rows],[SamplingParams(temperature=1.0,top_k=20,top_p=.95,max_tokens=x['n_end']-x['t_b'],seed=int(x['seed']),stop_token_ids=[248046]) for x in rows])
    with open(R+'E-0194/b/d87_REF.jsonl','w') as f:
        for x,r in zip(rows,res): f.write(json.dumps(dict(rid=x['rid'],group=x['group'],gen=x['hist']+list(r.outputs[0].token_ids),st=[0],stopped=r.outputs[0].finish_reason=='stop'))+'\n')
    json.dump(dict(rows=len(rows)),open(R+'E-0194/b/d87_REF.jsonl.info.json','w'));print('[ref87] rows',len(rows),flush=True)
if __name__=='__main__': main()
