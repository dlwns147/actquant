"""mk270.py (host python3): step 270, a PUBLISHED long-output task for the content loss of step 268: LongProc countdown 8K (release 673ec4c2): four numbers, a depth-first search written out whole (about 6,700 tokens), set length, no thinking; going back up the search needs the option list and number set the model itself wrote many lines before
 100 of its 200 items (seed 270), released prompt with its two examples, model's chat format with an empty think block, one sample, sampling as everywhere (T 1, top_k 20, top_p .95), natural end, at most 12,288 new tokens
 SCORES the released ones: accuracy (final solution right) and partial accuracy (share of the reference search done before the first wrong action)
FROZEN before output: GATE A ends by itself >= 90 % and accuracy >= 70 % (on file, E-0099, greedy, 6 items: BF16 5 of 6, KV 2 bit 0 of 6); else dropped. Then the arms Z, Y, F of step 268 and the contest of step 269 (X, X shuffled, PM-KVQ at the cap where PM-KVQ holds the longest reference + 5 %)"""
import json,os,sys,random
H=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,H);import numpy as np,tokenizers
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';R=D+'E-0099/data/longproc_data/repo/';SP=D+'E-0191/specs/';sys.path.insert(0,R)
def load():
    import longproc.longproc_data as L;d,ev=L._load_countdown_data('countdown_8k',R+'data');tok=tokenizers.Tokenizer.from_file(D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json')
    pick=sorted(np.random.default_rng(270).permutation(len(d['data']))[:100].tolist());return d,ev,tok,pick
def main():
    d,ev,tok,pick=load();n=lambda t:tok.encode(t,add_special_tokens=False).ids;P=[];Z=json.load(open(SP+'q179t68A.json'));rows=[]
    for k,i in enumerate(pick):
        x=d['data'][i];ids=n('<|im_start|>user\n'+d['prompt_template'].format(nums=x['nums'],target=x['target']).strip()+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n');m=ev(x['reference_output'],dict(item=x))[0];assert m['accuracy']==1
        g=len(n(x['reference_output']));P.append((len(ids),g));r=json.loads(json.dumps(Z['rows'][k]));r.update(prompt_ids=ids,group=f'cd8k_{i:03d}',rid=f'cd8k_{i:03d}_79t70A',seed=2700000+i,n_end=12288);r['meta'].update(item=f'longproc|countdown_8k|{i}',idx=i,task='cd',label='step270',arm='d79t70A',last=len(ids)+12288,len0=g);rows.append(r)
    f=SP+'q179t70A.json';assert not os.path.exists(f);json.dump(dict(Z,rows=rows),open(f,'w'));P=np.array(P);print('prompt tokens',P[:,0].min(),P[:,0].max(),'reference tokens min median max',P[:,1].min(),np.median(P[:,1]),P[:,1].max());open(os.path.join(H,'..','sample270.txt'),'w').write(tok.decode(rows[0]['prompt_ids'])[-900:]+'\n=====\n'+d['data'][pick[0]]['reference_output'][:1500])
if __name__=='__main__': main()
