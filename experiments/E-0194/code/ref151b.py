"""ref151.py SHARD (step 151b: ref151.py on pool151b; step 151, copy of ref147.py with 24,576 new tokens, on the 348 items of pool147 of which not both runs ended by 6,144; vLLM venv; copy of ref140.py: only the folder, the names and the cap differ): the wholly uncompressed original (BF16 weights, KV and state) on one shard of pool147: two seeds an item, sampling, engine and stop rule of ref140.py, stopped at 6,144 new tokens (ref140: 24,576) -> E-0194/panel151b/ref_SHARD.jsonl, written whole at the end; a finished shard is not run again. First a smoke in the same engine: 8 texts, 300 tokens"""
import json,os,sys,time
os.environ.setdefault('VLLM_WORKER_MULTIPROC_METHOD','spawn')
def main():
    k=int(sys.argv[1]);P='/SSD/actquant_rloop/E-0194/panel151b/';O=P+f'ref_{k:02d}.jsonl';CAP=24576;TE=248069
    X=[json.loads(l) for l in open(P+f'shards/shard_{k:02d}.jsonl')];rows=[(x,s) for s in(1,2) for x in X];assert len({x['group'] for x in X})==len(X) and max(len(x['prompt_ids']) for x in X)<4096
    if os.path.exists(O):
        n=sum(1 for _ in open(O));assert n==len(rows),(O,n,len(rows));print(f'[ref151b] shard {k} finished before: {n} texts, not run again');return
    from vllm import LLM,SamplingParams
    llm=LLM(model=os.environ['M4B'],dtype='bfloat16',max_model_len=CAP+4096,max_num_seqs=100,gpu_memory_utilization=.9,seed=0,limit_mm_per_prompt={'image':0,'video':0},attention_backend='TRITON_ATTN')
    def run(rows,cap):
        t=time.time();r=llm.generate([dict(prompt_token_ids=x['prompt_ids']) for x,_ in rows],[SamplingParams(temperature=1.0,top_k=20,top_p=.95,max_tokens=cap,seed=int(x[f'seed{s}']),stop_token_ids=[248046]) for x,s in rows]);o=[]
        for (x,s),q in zip(rows,r): assert list(q.prompt_token_ids)==x['prompt_ids'];g=list(q.outputs[0].token_ids);o.append(dict(group=x['group'],run=s,seed=x[f'seed{s}'],gen=g,stopped=q.outputs[0].finish_reason=='stop'))
        for q in o: assert (q['stopped'] and len(q['gen'])<=cap) or len(q['gen'])==cap,(q['group'],len(q['gen']))
        n=[len(q['gen']) for q in o];return o,f'texts {len(n)} mean {sum(n)/len(n):.0f} at cap {sum(not q["stopped"] for q in o)} {sum(n)/(time.time()-t):.0f} tok/s {time.time()-t:.0f} s'
    print(f'[ref151b] shard {k} smoke:',run(rows[:4]+rows[-4:],300)[1],flush=True)
    o,m=run(rows,CAP)
    with open(O+'.part','w') as f: f.writelines(json.dumps(q)+'\n' for q in o)
    os.replace(O+'.part',O);print(f'[ref151b] shard {k} DONE:',m,flush=True)
if __name__=='__main__': main()
