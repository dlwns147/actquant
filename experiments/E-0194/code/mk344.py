"""mk344.py (host): step 344 = the frozen branch 'OPEN: 100 more texts once' of step 339: 100 NEW counter texts (seed 344, none of 304, 305, 318), the same four arms (EF, E8, ZF, C8) and our queue G beside them. Prompt and gold lengths are the same for every text, so caps, tables and stops of the step 339 / kd1G specs hold unchanged; only prompt, seed and names differ.
FROZEN 12-31 15:2x before output: 200 texts pooled (both sets equal weight, bootstrap within set), window = lines all of EE, E8, Z4, C8 wrote, at 10,881 tokens.
(1) lever: EE - C8 point >= 1.9 and lower end > 0; no lever: upper end < 1.9; else 'not settled', and NO further texts: the two parts are told as sizes.
(2) if lever: part by repair (p173): Z4 - C8 state, E8 - C8 KV, half of EE - C8 and above 0; neither = joint damage.
(3) cuts: C8 - G on the new set alone (independent third estimate) and with 305b, 318 pooled over 300 texts: lower end > 0 = the cuts cost content; upper end < 1.9 = less than M.
(4) what can be returned at all: EE - G pooled over 200, on lines both wrote and over all 720 lines."""
import json,os,numpy as np,tokenizers,mk304 as A,mk268 as M,mk305,mk318c as S8
P='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/';src=S8.src;ns={};exec(compile(src[src.index('def gen(i):'):src.index('def prompt(')].replace(A.a,'np.random.default_rng([344,i])'),'gen344','exec'),dict(np=np,N=720,K=M.K),ns);gen=ns['gen']
def main():
    tok=tokenizers.Tokenizer.from_file(M.D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');T=lambda t:tok.encode(t,add_special_tokens=False).ids;I=[gen(i) for i in range(100)]
    seen={str(f(i)) for f in(A.gen,mk305.gen,S8.gen) for i in range(100)};assert not any(str(x) in seen for x in I) and len({str(x) for x in I})==100
    f=lambda x:T('<|im_start|>user\n'+M.prompt(*x)+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n');ids=[f(x) for x in I];G=[len(T(M.gold(*x))) for x in I]
    for a,o in(('EF','kvEF'),('E8','kvE8'),('ZF','kvZF'),('C8','kvC8'),('1G','kd1G')):
        n='q179ky'+a;D=json.load(open(P+f'q179{o}.json'))
        for r in D['rows']:
            i=int(r['rid'].split('_')[1])%900;m=r['meta'];assert r['prompt_ids']==f(S8.gen(i)) and r['seed']==3180000+i and len(ids[i])==len(r['prompt_ids']) and m.get('len0',G[i])==G[i];q=r['rid']
            r['rid']=q.split('_79')[0]+'_79ky'+a if not q.startswith('cnt_9') else q.split('_79')[0]+'_79kyC8';r.update(prompt_ids=ids[i],seed=3440000+i);m['label']='step344'
            if 'item' in m: m['item']=f'counters720e|{i}'
        assert len({r['rid'] for r in D['rows']})==len(D['rows']);json.dump(D,open(P+n+'.json','x'));print(n,len(D['rows']),D['mf'],D['rows'][0]['rid'],D['rows'][0]['meta']['arm'],D['rows'][0]['n_end'])
if __name__=='__main__': main()
