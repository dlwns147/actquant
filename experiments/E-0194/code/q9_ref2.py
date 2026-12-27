"""q9_ref2.py POOL SHARD (step 155, part E2; vLLM venv; = q9_ref.py on other items): the uncompressed original 9B on shard SHARD of POOL (panel140 or panel151b, their shards/ files, both seeds of the file), stopped at 32,768 new tokens -> E-0194/q9/ref/POOL_SHARD.jsonl. Lengths only: nothing is graded. A finished shard is not run again"""
import filecmp,json,os,sys,time
os.environ.setdefault('VLLM_WORKER_MULTIPROC_METHOD','spawn')
def main():
    pool=sys.argv[1];k=int(sys.argv[2]);assert pool in('panel140','panel151b');R='/SSD/actquant_rloop/';M='/SSD/huggingface/Qwen/Qwen3.5-9B';CAP=32768;P=R+'E-0194/q9/ref/';os.makedirs(P,exist_ok=True)
    for f in('tokenizer.json','tokenizer_config.json','chat_template.jinja'): assert filecmp.cmp(f'{M}/{f}',f'/SSD/huggingface/Qwen/Qwen3.5-4B/{f}',shallow=False),f
    O=P+f'{pool}_{k:02d}.jsonl'
    if os.path.exists(O): print(f'[q9ref2] {pool} {k} finished before, not run again');return
    X=[json.loads(l) for l in open(R+f'E-0194/{pool}/shards/shard_{k:02d}.jsonl')];rows=[(dict(x,seed=x[f'seed{s}'],meta={q:x[q] for q in('item','idx','task','gold','level','subject')}),s) for s in(1,2) for x in X]
    assert max(len(x['prompt_ids']) for x,_ in rows)<4096
    from vllm import LLM,SamplingParams
    llm=LLM(model=M,dtype='bfloat16',max_model_len=CAP+4096,max_num_seqs=100,gpu_memory_utilization=.9,seed=0,limit_mm_per_prompt={'image':0,'video':0},attention_backend='TRITON_ATTN')
    def run(rows,cap):
        t=time.time();res=llm.generate([dict(prompt_token_ids=x['prompt_ids']) for x,_ in rows],[SamplingParams(temperature=1.0,top_k=20,top_p=.95,max_tokens=cap,seed=int(x['seed']),stop_token_ids=[248046]) for x,_ in rows]);o=[]
        for (x,s),r in zip(rows,res): assert list(r.prompt_token_ids)==x['prompt_ids'];o.append((s,dict(run=s,group=x['group'],meta=x['meta'],gen=list(r.outputs[0].token_ids),stopped=r.outputs[0].finish_reason=='stop',seed=x['seed'])))
        n=[len(q['gen']) for _,q in o];return o,f'texts {len(n)} mean {sum(n)/len(n):.0f} at cap {sum(l>=cap for l in n)} with </think> {sum(248069 in q["gen"] for _,q in o)} {sum(n)/(time.time()-t):.0f} tok/s {time.time()-t:.0f} s'
    print(f'[q9ref2] {pool} {k} smoke:',run(rows[:4]+rows[-4:],300)[1],flush=True)
    o,m=run(rows,CAP)
    with open(O+'.part','w') as f: f.writelines(json.dumps(q)+'\n' for z,q in o)
    os.replace(O+'.part',O)
    print(f'[q9ref2] {pool} {k} DONE:',m,flush=True)
if __name__=='__main__': main()
