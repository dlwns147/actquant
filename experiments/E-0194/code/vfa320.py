"""vfa320.py NAME (vLLM venv): uncompressed model continues the token lists of specs/NAME.json {rows: rid, prompt_ids (prompt + forced text), seed, max} -> b/NAME.jsonl (rid, gen, stopped). Model, settings, sampling as ref306b.py"""
import json,os,sys,time
os.environ.setdefault('VLLM_WORKER_MULTIPROC_METHOD','spawn')
A='/SSD/actquant_rloop/'
def main():
    n=sys.argv[1];O=A+f'E-0194/b/{n}.jsonl';assert not os.path.exists(O),O+' is on file';X=json.load(open(A+f'E-0191/specs/{n}.json'))['rows'];from vllm import LLM,SamplingParams
    llm=LLM(model=A+'models/q35_4b_w4awqclipstd_bf16',dtype='bfloat16',max_model_len=max(len(x['prompt_ids'])+x['max'] for x in X)+64,max_num_seqs=100,gpu_memory_utilization=.9,seed=0,limit_mm_per_prompt={'image':0,'video':0},attention_backend='TRITON_ATTN')
    t=time.time();r=llm.generate([dict(prompt_token_ids=x['prompt_ids']) for x in X],[SamplingParams(temperature=1.0,top_k=20,top_p=.95,max_tokens=x['max'],seed=x['seed'],stop_token_ids=[248046]) for x in X])
    with open(O+'.part','w') as f:
        for x,q in zip(X,r): f.write(json.dumps(dict(rid=x['rid'],gen=list(q.outputs[0].token_ids),stopped=q.outputs[0].finish_reason=='stop'))+'\n')
    os.replace(O+'.part',O);print(f'[vfa320] {n}: {len(X)} answers, {sum(not q.outputs[0].finish_reason=="stop" for q in r)} at the limit, {time.time()-t:.0f} s',flush=True);print('[vfa320] DONE',flush=True)
if __name__=='__main__': main()
