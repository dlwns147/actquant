"""ref266.py (vLLM venv, Slurm; from ref151b.py): step 266 arm A: W4 weights as in every arm, BF16 state and KV, on the rows of q179t66A.json; sampling and stop as ref17.py -> E-0194/b/ref266_A.jsonl. First 4 texts x 300 tokens in the same engine"""
import json,os,time
os.environ.setdefault('VLLM_WORKER_MULTIPROC_METHOD','spawn')
def main():
    A='/SSD/actquant_rloop/';O=A+'E-0194/b/ref266_A.jsonl';assert not os.path.exists(O),O+' is on file';X=json.load(open(A+'E-0191/specs/q179t66A.json'))['rows'];CAP=X[0]['n_end']
    from vllm import LLM,SamplingParams
    llm=LLM(model=A+'models/q35_4b_w4awqclipstd_bf16',dtype='bfloat16',max_model_len=CAP+6144,max_num_seqs=100,gpu_memory_utilization=.9,seed=0,limit_mm_per_prompt={'image':0,'video':0},attention_backend='TRITON_ATTN')
    def run(X,cap):
        t=time.time();r=llm.generate([dict(prompt_token_ids=x['prompt_ids']) for x in X],[SamplingParams(temperature=1.0,top_k=20,top_p=.95,max_tokens=cap,seed=x['seed'],stop_token_ids=[248046]) for x in X]);o=[]
        for x,q in zip(X,r): assert list(q.prompt_token_ids)==x['prompt_ids'];o.append(dict(rid=x['rid'],group=x['group'],gen=list(q.outputs[0].token_ids),stopped=q.outputs[0].finish_reason=='stop'))
        n=sum(len(q['gen']) for q in o);print(f'[ref266] {len(o)} texts, mean {n/len(o):.0f} tokens, at the limit {sum(not q["stopped"] for q in o)}, {n/(time.time()-t):.0f} tok/s, {time.time()-t:.0f} s',flush=True);return o
    run(X[:4],300);o=run(X,CAP)
    with open(O+'.part','w') as f: f.writelines(json.dumps(q)+'\n' for q in o)
    os.replace(O+'.part',O);print('[ref266] DONE',flush=True)
if __name__=='__main__': main()
