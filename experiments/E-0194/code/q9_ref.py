"""q9_ref.py SHARD(0..3) (step 155, part E; vLLM venv; = ref82.py on Qwen3.5-9B): the uncompressed original 9B (BF16 weights, KV, state) on every 4th of the 634 development items, both seed sets (bHC, bHC2), sampling and stop rule of
ref82.py, stopped at 32,768 new tokens (ref82: 16,384) -> E-0194/q9/ref/ref82_{1,2}_SHARD.jsonl (format of ref82_{1,2}.jsonl). Prompt ids are those of the specs: the 9B's tokenizer and chat template files are byte-equal to the 4B's (checked here).
A finished shard is not run again. First a smoke in the same engine: 8 texts, 300 tokens. Lengths only: nothing is graded."""
import filecmp,json,os,sys,time
os.environ.setdefault('VLLM_WORKER_MULTIPROC_METHOD','spawn')
def main():
    k=int(sys.argv[1]);assert 0<=k<4;R='/SSD/actquant_rloop/';M='/SSD/huggingface/Qwen/Qwen3.5-9B';CAP=32768;P=R+'E-0194/q9/ref/';os.makedirs(P,exist_ok=True)
    for f in('tokenizer.json','tokenizer_config.json','chat_template.jinja'): assert filecmp.cmp(f'{M}/{f}',f'/SSD/huggingface/Qwen/Qwen3.5-4B/{f}',shallow=False),f
    O={s:P+f'ref82_{s}_{k}.jsonl' for s in(1,2)}
    if all(os.path.exists(o) for o in O.values()): print(f'[q9ref] shard {k} finished before, not run again');return
    rows=[]
    for s,z in((1,''),(2,'2')):
        X=[x for j in range(8) for x in json.load(open(R+f'E-0191/specs/bHC{z}_{j:02d}.json'))['rows']];assert len(X)==634;rows+=[(x,s) for x in X[k::4]]
    assert max(len(x['prompt_ids']) for x,_ in rows)<4096
    from vllm import LLM,SamplingParams
    llm=LLM(model=M,dtype='bfloat16',max_model_len=CAP+4096,max_num_seqs=100,gpu_memory_utilization=.9,seed=0,limit_mm_per_prompt={'image':0,'video':0},attention_backend='TRITON_ATTN')
    def run(rows,cap):
        t=time.time();res=llm.generate([dict(prompt_token_ids=x['prompt_ids']) for x,_ in rows],[SamplingParams(temperature=1.0,top_k=20,top_p=.95,max_tokens=cap,seed=int(x['seed']),stop_token_ids=[248046]) for x,_ in rows]);o=[]
        for (x,s),r in zip(rows,res): assert list(r.prompt_token_ids)==x['prompt_ids'];o.append((s,dict(group=x['group'],meta=x['meta'],gen=list(r.outputs[0].token_ids),stopped=r.outputs[0].finish_reason=='stop',seed=x['seed'])))
        n=[len(q['gen']) for _,q in o];return o,f'texts {len(n)} mean {sum(n)/len(n):.0f} at cap {sum(l>=cap for l in n)} with </think> {sum(248069 in q["gen"] for _,q in o)} {sum(n)/(time.time()-t):.0f} tok/s {time.time()-t:.0f} s'
    print(f'[q9ref] shard {k} smoke:',run(rows[:4]+rows[-4:],300)[1],flush=True)
    o,m=run(rows,CAP)
    for s in(1,2):
        with open(O[s]+'.part','w') as f: f.writelines(json.dumps(q)+'\n' for z,q in o if z==s)
        os.replace(O[s]+'.part',O[s])
    print(f'[q9ref] shard {k} DONE:',m,flush=True)
if __name__=='__main__': main()
