"""mkgate322e.py KEY = mkgate322c.py + Falcon-H1R-7B: the form its own template renders, no begin mark since its template has none, sampling of its card; counters answer at once = an empty think block
mkgate322c.py KEY (host; = mkgate322.py with the Falcon entry filled in: no sampling on its card, temperature .1 as its makers advise): step 322 a, gate of an UNCOMPRESSED small hybrid of another family on our tasks -> specs/gate322_KEY.json (rid, prompt_ids, seed, max, task, item)
Prompts = our Qwen prompts decoded, chat marks cut off, put in the model's own chat form: counters (100 texts of ucd318, answer at once, max 14,336), KOR logic (first 100 of ref306b_T1, thinking on), maths + puzzles (the 200 N8 items of q179b50N0, thinking on); max 16,384
FROZEN 12-31 02:5x, before output: a model PASSES if it ends >= 85 % and is right >= 40 % on at least one task whose median answer is >= 3,000 tokens. Sampling = the model's own card"""
import json,sys,tokenizers
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';H='/data-store1/leesangjun/SSD/huggingface/'
im=lambda s,on,off:(lambda u,t:s+'<|im_start|>user\n'+u+'<|im_end|>\n<|im_start|>assistant\n'+(on if t else off))
tr=lambda u,t:' <|begin_of_text|> <|im_start|>user\n'+u+'<|im_end|>\n  <|im_start|>assistant\n'
A7,B7="<|im_start|>system\nYou are Falcon, a helpful AI assistant created by Technology Innovation Institute (TII). To answer the user's question, you first think about the reasoning process and then provide the user with the answer. The reasoning process is enclosed within <think> </think> tags, i.e., <think> reasoning process here </think> answer here.\n<|im_end|>\n<|im_start|>user\n",'<|im_end|>\n<|im_start|>assistant\n'
C={'h1r7':dict(dir='tiiuae/Falcon-H1R-7B',f=lambda u,t:A7+u+B7+('' if t else '<think>\n\n</think>\n\n'),stop=[11,228],samp=dict(temperature=.6,top_p=.95)),
   'tinyr':dict(dir='tiiuae/Falcon-H1-Tiny-R-0.6B',f=tr,stop=[11,228],samp=dict(temperature=.6,top_p=.95)),
   'nemo4b':dict(dir='nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16',f=im('<|im_start|>system\n<|im_end|>\n','<think>\n','<think></think>'),stop=[2,11],samp=dict(temperature=1.0,top_p=.95)),
   'falc15':dict(dir='tiiuae/Falcon-H1-1.5B-Deep-Instruct',f=im('<|begin_of_text|>','',''),stop=[11,228],samp=dict(temperature=.1))}
def main(k,suf=''):
    c=C[k];Q=tokenizers.Tokenizer.from_file(D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');T=tokenizers.Tokenizer.from_file(H+c['dir']+'/tokenizer.json');R=[]
    def user(ids):
        s=Q.decode(ids,skip_special_tokens=False);a='<|im_start|>user\n';assert s.startswith(a),s[:60];s=s[len(a):];return s[:s.rindex('<|im_end|>\n<|im_start|>assistant')]
    def add(task,item,ids,seed,mx,think): R.append(dict(rid=f'{task}|{item}',task=task,item=item,prompt_ids=T.encode(c['f'](user(ids),think),add_special_tokens=False).ids,seed=seed,max=mx))
    for i,x in enumerate(json.load(open(D+'E-0191/specs/ucd318.json'))['rows']): add('cnt',i,x['prompt_ids'],x['seed'],14336,0)
    for q in [q for q in map(json.loads,open(D+'E-0194/b/ref306b_T1.jsonl')) if q['level']=='logic'][:100]: add('kor',q['id'],q['prompt_ids'],q['seed'],16384,1)
    for r in json.load(open(D+'E-0191/specs/q179b50N0.json'))['rows']: add(r['meta']['task'],r['meta']['item'],r['prompt_ids'],r['seed'],16384,1)
    json.dump(dict(model=k,stop=c.get('stop'),samp=c['samp'],rows=R),open(D+f'E-0191/specs/gate322_{k}{suf}.json','x'));print(k,len(R),'rows; longest prompt',max(len(r['prompt_ids']) for r in R));print(repr(T.decode(R[100]['prompt_ids'],skip_special_tokens=False)[:120]),repr(T.decode(R[100]['prompt_ids'],skip_special_tokens=False)[-120:]))
if __name__=='__main__': main(*sys.argv[1:])
