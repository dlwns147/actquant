"""gate322.py NAME DIR [N] (vLLM venv): uncompressed model in DIR answers specs/NAME.json {stop, samp, rows} -> b/NAME.jsonl (rid, gen, stopped); N = only every (rows // N)-th row (smoke, written beside)"""
import json,os,sys,time
os.environ.setdefault('VLLM_WORKER_MULTIPROC_METHOD','spawn');A='/SSD/actquant_rloop/'
def main():
    n,d=sys.argv[1:3];k=int(sys.argv[3]) if len(sys.argv)>3 else 0;S=json.load(open(A+f'E-0191/specs/{n}.json'));X=S['rows'];X=X[::len(X)//k] if k else X;O=A+f'E-0194/b/{n}'+('_smoke' if k else '')+'.jsonl';assert k or not os.path.exists(O),O+' is on file'
    if k: X=[dict(x,max=512) for x in X]
    from vllm import LLM,SamplingParams
    llm=LLM(model=d,dtype='bfloat16',max_model_len=max(len(x['prompt_ids'])+x['max'] for x in X)+64,max_num_seqs=100,gpu_memory_utilization=.9,seed=0,enable_prefix_caching=False)
    t=time.time();r=llm.generate([dict(prompt_token_ids=x['prompt_ids']) for x in X],[SamplingParams(max_tokens=x['max'],seed=x['seed'],stop_token_ids=S['stop'],**S['samp']) for x in X])
    with open(O+'.part','w') as f:
        for x,q in zip(X,r): f.write(json.dumps(dict(rid=x['rid'],gen=list(q.outputs[0].token_ids),stopped=q.outputs[0].finish_reason=='stop'))+'\n')
    os.replace(O+'.part',O);s=time.time()-t;print(f'[gate322] {n}: {len(X)} answers, {sum(q.outputs[0].finish_reason!="stop" for q in r)} at the limit, {s:.0f} s, {sum(len(q.outputs[0].token_ids) for q in r)/s:.0f} tok/s',flush=True)
    if k: [print(repr(q.outputs[0].text[:300])) for q in r]
    print('[gate322] DONE',flush=True)
if __name__=='__main__': main()
