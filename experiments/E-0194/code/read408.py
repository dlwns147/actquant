"""read408.py rows|read (step 408, rule frozen in plan.md 01-01 18:04; this reader written 18:1x before any output was opened). W4 ALONE = state and KV as the model keeps them (vLLM) on the items of the main comparison
 rows (container aqrl_e187, CPU, same env as g407.py): grades maths and puzzles with read179a.py's own score(); -> results/side408_{r,u,v}.json. KOR rows -> kor408_rows.jsonl for box306.sh
 read (host): END INSIDE THE WALL: ended and tokens <= the item's .50 wall (wall407_*.json), W4 alone (2 draws) - Oz (2 draws, nothing lowered, our engine), 200 items a cell, mean of the three lengths, 95 %: >= 3 above 0 = START CODES LENGTHEN; upper end < 3 = the rest is W4 and the prompt form; else open
 Beside: W4 alone - Og; right at the target length, W4 alone - Oz, - Og(.60) (what any allocation could still win); tokens of texts both end
 LIMITS told with it: other engine (vLLM draws its random numbers another way, so a draw is not paired token by token), Oz at 60 slots; the items were chosen by the uncompressed model's own length on other draws
 CORRECTED 01-01 18:2x on p199, before this reader was run: the wall files hold the last block boundary the walk affords; generation runs on through that block, and all 906 memory-cut Og and Ov texts end exactly 128 tokens past it. The wall used is + 128"""
import json,sys,os
H=os.path.dirname(os.path.abspath(__file__))
if sys.argv[1]=='rows':
    f=H+'/g407.py';s=open(f).read();av=sys.argv;sys.argv=[f,'none'];__file__=f
    try: exec(compile(s,f,'exec'),globals())
    except SystemExit: pass
    from transformers import AutoTokenizer
    T8=AutoTokenizer.from_pretrained(A+'models/q35_4b_w4awqclipstd_bf16');O8=E
    for c8,lim8 in(('r',5120),('u',12288),('v',24576)):
        S8={};W8={'math':[],'zebra':[]}
        for k8 in '01':
            for q in map(json.loads,open(O8+f'ref408_q179{c8}50Og{k8}.jsonl')):
                m=q['meta'];i=q['rid'].split('_')[0]+'#'+q['rid'][-1];assert i not in S8 and i[-1] in '12';S8[i]=dict(task=m['task'],p=len(q['prompt_ids']),seed=q['seed'],n=len(q['gen']),stopped=bool(q['stopped']),nothink=bool(q['stopped'] and te() not in q['gen']))
                W8[m['task']].append(dict(model='hybrid',bench=m['task'],task=m['task'],arm=f'ref408{c8}',seed=q['seed'],id=i,idx=m['idx'],gold=m['gold'],gen_ids=q['gen'],hit_cap=not q['stopped'],prompt_len=0,n_tokens=len(q['gen']),n_gen=len(q['gen']),text=T8.decode(q['gen'],skip_special_tokens=False)))
        assert len(S8)==400
        for t,w in W8.items():
            for i,y in score(w,f'ref408{c8}',t,lim8).items(): assert y['n_gen']==S8[i]['n'] and y['hit_cap']==(not S8[i]['stopped']);S8[i]['right']=float(y['value']>0 and not y['hit_cap'])
        json.dump(dict(rows=S8),open(O8+f'results/side408_{c8}.json','x'));print(c8,len(S8),'graded; ended without </think>',sum(x['nothink'] for x in S8.values()))
    sys.exit()
import numpy as np
B='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/side';g=np.random.default_rng(0);R=lambda f:json.load(open(B+f+'.json'))['rows'];X1,X2,X3=[],[],[]
ci=lambda b,p=2.5:'[%.2f, %.2f]'%tuple(np.percentile(b,(p,100-p)))
word=lambda d,b,p=2.5:'YES' if d>=3 and np.percentile(b,p)>0 else 'NO (upper end < 3)' if np.percentile(b,100-p)<3 else 'OPEN'
for c,n in(('r','4K'),('u','8K'),('v','16K')):
    W={int(k):v+128 for k,v in json.load(open(f"wall407_{c}50.json")).items()};Q,Z,G,S=R('408_'+c),R(f'_q179{c}50Oz'),R(f'_q179{c}50Og'),R(f'_q179{c}60Og');J=sorted({i[:-2] for i in Q});assert len(J)==200 and len(Q)==400 and set(Q)==set(Z)==set(G)==set(S);I=g.integers(200,size=(20000,200));T=np.array([Z[j+'#1']['task'] for j in J])
    m=lambda x,k,wall:100*np.array([np.mean([bool(x[j+s][k]) and (not wall or x[j+s]['n']<=W[x[j+s]['p']]) for s in('#1','#2')]) for j in J])
    a=m(Q,'stopped',1)-m(Z,'stopped',1);h=m(Q,'stopped',1)-m(G,'stopped',1);r=m(Q,'right',0)-m(Z,'right',0);r6=m(Q,'right',0)-m(S,'right',0);X1.append((a.mean(),a[I].mean(1)));X2.append((r.mean(),r[I].mean(1)));X3.append((r6.mean(),r6[I].mean(1)))
    L=lambda x:np.exp(np.mean([np.log(Q[i]['n']/x[i]['n']) for i in Q if Q[i]['stopped'] and x[i]['stopped']]))
    print(n,'ended inside the wall: W4 alone %.1f, nothing lowered %.1f, method %.1f'%tuple(m(x,'stopped',1).mean() for x in(Q,Z,G)),'| START W4 - Oz %+.2f'%a.mean(),ci(a[I].mean(1)),'(maths %+.1f, puzzles %+.1f)'%tuple(a[T==t].mean() for t in('math','zebra')),'| W4 - method %+.2f'%h.mean(),ci(h[I].mean(1)))
    print('    right at target length: W4 alone %.1f, nothing lowered %.1f, method .60 %.1f, method .50 %.1f'%tuple(m(x,'right',0).mean() for x in(Q,Z,S,G)),'| W4 - Oz %+.2f'%r.mean(),ci(r[I].mean(1)),'| W4 - method .60 %+.2f'%r6.mean(),ci(r6[I].mean(1)),'| tokens, both end, W4 / Oz %.3f, W4 / method %.3f'%(L(Z),L(G)),'| right among ended W4 %.1f, Oz %.1f'%tuple(100*np.mean([x[i]['right'] for i in x if x[i]['stopped']]) for x in(Q,Z)))
for t,X in(('START CODES, ended inside the wall, mean of three lengths',X1),('beside: right at target length, W4 alone - nothing lowered',X2),('beside: right, W4 alone - method at .60',X3)): d=np.mean([x[0] for x in X]);b=np.mean([x[1] for x in X],0);print(t,'%+.2f'%d,ci(b),word(d,b) if X is X1 else '')
