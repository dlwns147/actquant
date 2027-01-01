"""ref408.py NAME.. (step 408, user 01-01 18:03; vLLM venv): W4 ALONE, state and KV as the model keeps them (BF16 KV, its own state), on the items of the main comparison. NAME = a spec E-0191/specs/NAME.json: its prompts and seeds, each row to its own n_end, or to 24,576 for KOR logic (kl). KOR rows are drawn twice with new seeds (+5,000,000, +6,000,000), since their own seeds chose the class. Same sampling as the engine (temperature 1, top k 20, top p .95, end 248046) -> E-0194/b/ref408_NAME.jsonl, written whole"""
import json,os,sys,time
os.environ.setdefault('VLLM_WORKER_MULTIPROC_METHOD','spawn')
def main():
    from vllm import LLM,SamplingParams
    A='/SSD/actquant_rloop/';llm=None
    for n in sys.argv[1:]:
        O=A+f'E-0194/b/ref408_{n}.jsonl';assert not os.path.exists(O),O+' is on file';D=json.load(open(A+f'E-0191/specs/{n}.json'))['rows'];kor=n.startswith('q179kl')
        X=[dict(rid=y['rid']+(f'+{s}' if kor else ''),p=y['prompt_ids'],seed=int(y['seed'])+s,cap=24576 if kor else y['n_end'],lim=y['n_end'],meta={k:v for k,v in y['meta'].items() if k!='tab'}) for s in((5000000,6000000) if kor else (0,)) for y in D];assert len({x['rid'] for x in X})==len(X)
        if llm is None: llm=LLM(model=A+'models/q35_4b_w4awqclipstd_bf16',dtype='bfloat16',max_model_len=24576+8192,max_num_seqs=100,gpu_memory_utilization=.9,seed=0,limit_mm_per_prompt={'image':0,'video':0},attention_backend='TRITON_ATTN');T=llm.get_tokenizer()
        def run(X,c=None):
            t=time.time();r=llm.generate([dict(prompt_token_ids=x['p']) for x in X],[SamplingParams(temperature=1.0,top_k=20,top_p=.95,max_tokens=c or x['cap'],seed=x['seed'],stop_token_ids=[248046]) for x in X]);o=[dict(rid=x['rid'],prompt_ids=x['p'],seed=x['seed'],lim=x['lim'],cap=x['cap'],meta=x['meta'],gen=list(q.outputs[0].token_ids),stopped=q.outputs[0].finish_reason=='stop') for x,q in zip(X,r)]
            for q in o: q['text']=T.decode(q['gen'],skip_special_tokens=False)
            m=sum(len(q['gen']) for q in o);print(f'[ref408] {n}: {len(o)} texts, mean {m/len(o):.0f} tokens, not ended {sum(not q["stopped"] for q in o)}, {m/(time.time()-t):.0f} tok/s, {time.time()-t:.0f} s',flush=True);return o
        run(X[:2]+X[-2:],200);o=run(X)
        with open(O+'.part','w') as f: f.writelines(json.dumps(q)+'\n' for q in o)
        os.replace(O+'.part',O)
    print('[ref408] DONE',flush=True)
if __name__=='__main__': main()
