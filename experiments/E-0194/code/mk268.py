"""mk268.py (host): step 268, INTERLEAVED COUNTERS: a long-output task whose steps need the model's OWN old output at varied distance (ToM tracking failed its gate: the reference itself gets 33 %)
 Task   20 counters with start values; a program of 420 lines, each adds or takes 1 to 9 from one counter (values stay 10 to 99); the model writes one line a step "57. F: 23 + 4 = 27" and nothing else. Only the changed counter is written, so the value a step needs stands where that counter was last written: the distance follows how often a counter is used (chances fall by .82 a counter), from 1 to several hundred lines, independent of the position in the text
 Rule   RECALL slip = left number is not the arm's own last result of that counter (or the start value); OP slip = counter, sign or amount not as in the program (read from the prompt); SUM slip = wrong arithmetic; missing lines apart. Length is set by the task
 DIAGNOSTIC of our own (seed 268), not a benchmark: it shows a mechanism; claims need a published task too
 Arms   as step 266 (A reference, B 8 / 4, C 8 / 2, F forgetting recipe, Xz 8 / 4 by X's rule, Xd 2 / 4, Xe 2 / 2, Xy 8 / 2), then the contest at equal reach
FROZEN: GATE A ends by itself >= 95 % and recall slips <= 5 a 100 lines. State content loss: D - Z recall slips lower end > 0; KV: Y - Z; BY DISTANCE: slope of the extra recall slips over log2 lag, lower end > 0. Forgetting costs old content if F - Z recall slips lower end > 0 (whole recipe)"""
import json,os,sys,site
H=os.path.dirname(os.path.abspath(__file__));sys.path+=[site.getusersitepackages(),H];import numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';SP=D+'E-0191/specs/';N,K,NI=420,20,100
def gen(i):
    r=np.random.default_rng([268,i]);L=list('ABCDEFGHIJKLMNOPQRSTUVWXYZ');r.shuffle(L);L=L[:K];p=.82**np.arange(K);p/=p.sum();v={c:int(r.integers(20,90)) for c in L};s=dict(v);P=[];last=None
    for n in range(N):
        while 1:
            c=L[r.choice(K,p=p)]
            if c!=last: break
        last=c;k=int(r.integers(1,10));g='+' if r.random()<.5 else '-'
        if v[c]+k>99: g='-'
        if v[c]-k<10: g='+'
        P.append((c,g,k));v[c]+=k if g=='+' else -k
    return s,P
def prompt(s,P):
    a=', '.join(f'{c} = {s[c]}' for c in sorted(s));b='\n'.join(f'{n+1}. {c} {g} {k}' for n,(c,g,k) in enumerate(P))
    return f"There are {K} counters with these start values:\n{a}\n\nBelow is a program of {N} steps. Each step changes one counter: \"5. Q + 3\" means that step 5 adds 3 to counter Q, \"6. R - 2\" that step 6 takes 2 from counter R.\n\n{b}\n\nRun the program from step 1 to step {N}. For every step write exactly one line with the step number, the counter, its present value, the change and the new value, in this form:\n5. Q: 41 + 3 = 44\nDo not skip or merge steps, do not write anything else, and stop after step {N}."
def gold(s,P):
    v=dict(s);o=[]
    for n,(c,g,k) in enumerate(P): w=v[c]+(k if g=='+' else -k);o.append(f'{n+1}. {c}: {v[c]} {g} {k} = {w}');v[c]=w
    return '\n'.join(o)
def main():
    import tokenizers;tok=tokenizers.Tokenizer.from_file(D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');I=[gen(i) for i in range(NI)];T=lambda t:tok.encode(t,add_special_tokens=False).ids
    ids=[T('<|im_start|>user\n'+prompt(*x)+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n') for x in I];G=[len(T(gold(*x))) for x in I];print('prompt tokens',min(map(len,ids)),max(map(len,ids)),'gold tokens',min(G),max(G));lag=[]
    for s,P in I:
        l={}
        for n,(c,_,_) in enumerate(P):
            if c in l: lag.append(n-l[c])
            l[c]=n
    print('lag in lines, 10 50 90 99 100 %:',np.percentile(lag,[10,50,90,99,100]).round(),'tokens a line %.1f'%(np.mean(G)/N))
    for a in('A','B','C','F','Xz','Xd','Xe','Xy'):
        d=json.load(open(SP+f'q179t66{a}.json'));assert len(d['rows'])==NI
        for i,r in enumerate(d['rows']):
            p0=len(r['prompt_ids']);p=len(ids[i]);m=r['meta'];r.update(prompt_ids=ids[i],group=f'cnt_{i:03d}',rid=f'cnt_{i:03d}_79t68{a}',seed=2680000+i,n_end=12288);m.update(item=f'counters|{i}',idx=i,task='cnt',label='step268',arm='d79t68'+a,last=p+12288,len0=G[i])
            if m.get('tab'): assert [n for n,_ in m['tab']]==[p0];m['tab']=[[p,m['tab'][0][1]]]
        f=SP+f'q179t68{a}.json';assert not os.path.exists(f);json.dump(d,open(f,'w'))
    open(os.path.join(H,'..','sample268.txt'),'w').write(prompt(*I[0])[:1500]+'\n....\n'+gold(*I[0])[:600])
if __name__=='__main__': main()
