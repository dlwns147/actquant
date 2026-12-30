"""ref306.py (vLLM venv, Slurm; step 306, user 12-30 16:5x "why only maths"): can the UNCOMPRESSED 4B (W4 weights, BF16 state and KV) do a published long-output task that is not maths? One sample, natural end, sampling as every arm
 lcb   LiveCodeBench v6, easy + medium only (the benchmark's own labels, chosen before any output), 95 problems of 2025, prompt of tasks99.py; graded by its hidden tests (lcb99.py)
 gpqa  GPQA-Diamond, 198 questions, options shuffled once (seed 306); exact letter
FROZEN gate, counted at 16,384 new tokens (generated to 24,576 to see the lengths): ends >= 85 %, right 50 to 85 %, wrong among ended >= 15 % (else it measures only the end, as maths and puzzles do), median length 4K to 16K. A task that fails one is not used"""
import json,os,time,csv,random
os.environ.setdefault('VLLM_WORKER_MULTIPROC_METHOD','spawn')
A='/SSD/actquant_rloop/';O=A+'E-0194/b/ref306_U.jsonl';CAP=24576;G='/SSD/huggingface/'
SYS='You are an expert Python programmer. You will be given a question (problem specification) and will generate a correct Python program that matches the specification and passes all tests.'
def lcb():
    o=[]
    for r in map(json.loads,open(A+'E-0099/data/livecodebench_data/test6.jsonl')):
        if r['difficulty'] not in('easy','medium'): continue
        q=f"### Question:\n{r['question_content']}\n\n"
        if r['starter_code']: q+=f"### Format: You will use the following starter code to write the solution to the problem and enclose your code within delimiters.\n```python\n{r['starter_code']}\n```\n\n"
        else: q+='### Format: Read the inputs from stdin solve the problem and write the answer to stdout (do not directly test on the sample inputs). Enclose your code within delimiters as follows. Ensure that when the python program runs, it reads the inputs, runs the algorithm and writes output to STDOUT.\n```python\n# YOUR CODE HERE\n```\n\n'
        o.append(dict(id=f"lcb|{r['question_id']}",task='lcb',gold=r['question_id'],level=r['difficulty'],messages=[dict(role='system',content=SYS),dict(role='user',content=q+'### Answer: (use the provided format with backticks)\n\n')]))
    return o
def gpqa():
    o=[]
    for i,r in enumerate(csv.DictReader(open(G+'datasets/Idavidrein__gpqa/gpqa_diamond.csv',encoding='utf-8'))):
        c=[r['Correct Answer'],r['Incorrect Answer 1'],r['Incorrect Answer 2'],r['Incorrect Answer 3']];p=list(range(4));random.Random(306000+i).shuffle(p)
        q=r['Question'].strip()+'\n\n'+'\n'.join(f"{'ABCD'[k]}) {c[j].strip()}" for k,j in enumerate(p))+'\n\nPlease show your choice in the answer field with only the choice letter, e.g., "answer": "C".'
        o.append(dict(id=f'gpqa|{i}',task='gpqa',gold='ABCD'[p.index(0)],level=r['High-level domain'],messages=[dict(role='user',content=q)]))
    return o
def main():
    import sys;global O;k6=int(sys.argv[1]);O=O.replace('.jsonl',f'{k6}.jsonl')  # one of 6 parts: every 6th item, seeds stay with the item
    assert not os.path.exists(O),O+' is on file';from vllm import LLM,SamplingParams
    X=json.load(open(A+'E-0194/tasks306/items.json'));assert len(X)==653,len(X)  # all five tasks, mk306.py (r3923 stopped here: the E-0099 folder is a link out of the job's view)
    llm=LLM(model=A+'models/q35_4b_w4awqclipstd_bf16',dtype='bfloat16',max_model_len=CAP+8192,max_num_seqs=100,gpu_memory_utilization=.9,seed=0,limit_mm_per_prompt={'image':0,'video':0},attention_backend='TRITON_ATTN');T=llm.get_tokenizer()
    for k,x in enumerate(X):
        x['k']=k
        t=T.apply_chat_template(x['messages'],tokenize=False,add_generation_prompt=True,enable_thinking=True);x['prompt_ids']=T(t,add_special_tokens=False)['input_ids'];assert x['seed']==3060000+k and len(x['prompt_ids'])<8192,(x['id'],len(x['prompt_ids']))
        if k in(0,95,293,413,533): print('[ref306] prompt ends with',repr(t[-60:]),len(x['prompt_ids']),flush=True)
    X=[x for x in X if x['k']%6==k6]
    def run(X,cap):
        t=time.time();r=llm.generate([dict(prompt_token_ids=x['prompt_ids']) for x in X],[SamplingParams(temperature=1.0,top_k=20,top_p=.95,max_tokens=cap,seed=x['seed'],stop_token_ids=[248046]) for x in X]);o=[]
        for x,q in zip(X,r): g=list(q.outputs[0].token_ids);o.append(dict({k:x[k] for k in('id','task','gold','level','prompt_ids','seed')},gen=g,stopped=q.outputs[0].finish_reason=='stop',text=T.decode(g,skip_special_tokens=False)))
        n=sum(len(q['gen']) for q in o);print(f'[ref306] {len(o)} texts, mean {n/len(o):.0f} tokens, at the limit {sum(not q["stopped"] for q in o)}, {n/(time.time()-t):.0f} tok/s, {time.time()-t:.0f} s',flush=True);return o
    run(X[:2]+X[-2:],300);o=run(X,CAP)
    with open(O+'.part','w') as f: f.writelines(json.dumps(q)+'\n' for q in o)
    os.replace(O+'.part',O);print('[ref306] DONE',flush=True)
if __name__=='__main__': main()
