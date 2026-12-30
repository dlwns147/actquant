"""judge307.py OUT.json ROWS.jsonl.. (vLLM venv, Slurm): LongGenBench checks. Blocks and prompts word for word as the benchmark's eval.py; judge Llama-3.1-8B-Instruct as in the paper (their code names the 70B), chat template, GREEDY (theirs samples at .95: ours must give one answer for one block). A block that stands twice: the first. Rows need id, arm (or file name), type, number, checks_*, text
 -> per row: done (blocks 1..number found), for each check [kind, number, found, yes]"""
import json,re,sys,os
os.environ.setdefault('VLLM_WORKER_MULTIPROC_METHOD','spawn')
D='/SSD/actquant_rloop/E-0194/tasks306/lgb/';src=open(D+'eval.py.txt').read();i=src.index('def parse_blocks');j=src.index('# 定义评估准确性的函数');ns=dict(re=re);exec(src[i:j],ns);assert 'create_prompts' in ns
def main():
    out,files=sys.argv[1],sys.argv[2:];assert not os.path.exists(out);R=[];P=[];W=[]
    for f in files:
        for l in open(f):
            x=json.loads(l);B=ns['parse_blocks'](x['text'].split('#*#'),x['type']);c=[]
            for kind in('once','range','periodic'):
                p,ids=ns['create_prompts'](x['checks_'+kind],B);h=dict(zip(ids,p))
                for n in x['checks_'+kind]:
                    n=int(n);c.append([kind,n,int(n in h),0])
                    if n in h: P.append(h[n]);W.append(c[-1])
            R.append(dict(file=os.path.basename(f),id=x['id'],arm=x.get('arm','U'),type=x['type'],number=x['number'],done=sum(k in B for k in range(1,x['number']+1)),stopped=x['stopped'],finished='*** finished' in x['text'],n=len(x['gen']) if 'gen' in x else x['n'],words=len(x['text'].split()),checks=c))
    from vllm import LLM,SamplingParams
    llm=LLM(model='/SSD/huggingface/meta-llama/Llama-3.1-8B-Instruct',dtype='bfloat16',max_model_len=16384,gpu_memory_utilization=.85,seed=0);T=llm.get_tokenizer();I=[T.apply_chat_template([dict(role='user',content=p)],add_generation_prompt=True,tokenize=True) for p in P];I=[(q if isinstance(q,list) else list(q['input_ids']))[-15000:] for q in I]
    o=llm.generate([dict(prompt_token_ids=q) for q in I],SamplingParams(temperature=0,max_tokens=8));odd=0
    for w,q in zip(W,o): t=q.outputs[0].text.strip().lower();w[3]=int('yes' in t);odd+=not t.startswith(('yes','no'))
    json.dump(R,open(out+'.part','w'));os.replace(out+'.part',out);print('[judge307] rows',len(R),'checks',len(P),'answers neither yes nor no',odd,flush=True)
if __name__=='__main__': main()
