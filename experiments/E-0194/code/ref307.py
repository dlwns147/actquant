"""ref307.py K (vLLM venv, gs14 through gs14vllm307.sh, 4 parts): STEP 307 stage 1, the uncompressed model (W4 weights) on LongGenBench 16K (2409.02076, its Dataset_short.json, first 25 of each of 4 scenarios; the other 300 stay unseen)
 chat template, thinking OFF, the benchmark's start of the answer ("#*# Week 1 (...):") put before the reply; sampling as every arm of ours (T 1, top-k 20, top-p .95), natural end, limit 24,576 tokens
 FROZEN gate before any output: ends >= 85 %, completion rate >= 85, instructions met of all asked (STIC-2 of the paper) 10 to 85 %. ROOM (stage 2): uncompressed - X at .50 >= 4 points of STIC-2 with the interval above 0"""
import json,os,time,sys
os.environ.setdefault('VLLM_WORKER_MULTIPROC_METHOD','spawn');A='/SSD/actquant_rloop/';CAP=24576
def main():
    K=int(sys.argv[1]);O=A+f'E-0194/b/ref307_U{K}.jsonl';assert not os.path.exists(O);from vllm import LLM,SamplingParams
    X=json.load(open(A+'E-0194/tasks306/lgb/items307.json'))[K::4]
    llm=LLM(model=A+'models/q35_4b_w4awqclipstd_bf16',dtype='bfloat16',max_model_len=CAP+4096,max_num_seqs=100,gpu_memory_utilization=.9,seed=0,limit_mm_per_prompt={'image':0,'video':0},attention_backend='TRITON_ATTN');T=llm.get_tokenizer()
    for x in X:
        t=T.apply_chat_template([dict(role='user',content=x['prompt'])],tokenize=False,add_generation_prompt=True,enable_thinking=False)+x['prefix'];x['prompt_ids']=T(t,add_special_tokens=False)['input_ids']
    print('[ref307] prompt ends with',repr(t[-120:]),flush=True);t0=time.time()
    r=llm.generate([dict(prompt_token_ids=x['prompt_ids']) for x in X],[SamplingParams(temperature=1.0,top_k=20,top_p=.95,max_tokens=CAP,seed=x['seed'],stop_token_ids=[248046]) for x in X])
    with open(O+'.part','w') as f:
        for x,q in zip(X,r): g=list(q.outputs[0].token_ids);f.write(json.dumps(dict({k:x[k] for k in('id','task','type','number','prefix','checks_once','checks_range','checks_periodic','prompt_ids','seed')},gen=g,stopped=q.outputs[0].finish_reason=='stop',text=x['prefix']+T.decode(g,skip_special_tokens=False)))+'\n')
    os.replace(O+'.part',O);print(f'[ref307] DONE {len(X)} {time.time()-t0:.0f} s',flush=True)
if __name__=='__main__': main()
