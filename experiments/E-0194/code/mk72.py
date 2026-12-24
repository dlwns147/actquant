"""mk72.py gen | read dev | read fresh: step 72. gen: specs t72_{C1,C2,G1}.json = never-used puzzles of 5-6 houses to 4,200 tokens, sched of step 71. read SET: t72r_SET{0..4}.json, exact reader: 5 arms x 132 large puzzles, thinking cut at min(4,096, own </think>) + opened table (tail of mk65.py), dealt so that a puzzle's arms stay together. Container"""
import json,glob,sys,os
B='/SSD/actquant_rloop/' if os.path.exists('/SSD/actquant_rloop/E-0191/specs/bfz_HC_00.json') else '/data-store1/leesangjun/SSD/SJ/actquant_rloop/';R=B+'E-0191/specs/';TE=248069;jl=lambda f:map(json.loads,open(f));big=lambda x:x['meta']['task']=='zebra' and len(x['meta']['gold']['rows'])>=5
SP={a:{r['group']:r for i in range(7) for r in json.load(open(R+f'bfz_{a}_0{i}.json'))['rows'] if big(r)} for a in('F1u','HC')};assert set(SP['F1u'])==set(SP['HC']) and len(SP['HC'])==132
if sys.argv[1]=='gen':
    for n,a,p in(('C1','F1u','F1'),('C2','F1u','F1'),('G1','HC','HX1017')):
        o=[dict(r,rid=k+'_'+n,actions=[],sched=[[1,['rsr']],[2,['stopq@8,9,10,11,12,13,14,15']]],n_end=4200,meta=dict(r['meta'],plan=n)) for k,r in SP[a].items()];json.dump(dict(plan=p,rows=o),open(R+f't72_{n}.json','w'));print(n,len(o))
else:
    from tokenizers import Tokenizer
    T=Tokenizer.from_file(B+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');tail=lambda m:[TE]+T.encode('\n\n{\n    "reasoning": "As worked out above.",\n    "solution": {\n        "House 1": {\n            "'+m['gold']['header'][1]+'": "',add_special_tokens=False).ids
    W=sys.argv[2];ds={r['group']:r for i in range(4) for r in json.load(open(R+f't68_K1_{i}.json'))['rows'] if big(r)};assert len(ds)==132;Q=ds if W=='dev' else SP['HC'];F={}
    for n,d,v in(('F1u','E-0194/b/F1u_0[0-7].jsonl','E-0194/b/bfz_F1u_0?.jsonl'),('HC','E-0194/b/HC_0[0-7].jsonl','E-0194/b/bfz_HC_0?.jsonl'),*((a,f'E-0191/out/f/t71_{a}_?.jsonl',f'E-0191/out/f/t72_{a}.jsonl') for a in('C1','C2','G1'))):
        g={r['group']:(r['gen'],r['prompt_ids'],r['seed']) for f in sorted(glob.glob(B+(d if W=='dev' else v))) for r in jl(f) if r['group'] in Q};assert len(g)==132,(n,len(g));F[n]=g
    o=[[] for _ in range(5)];early=[]
    for i,(k,r) in enumerate(Q.items()):
        for n in F:
            g,p,sd=F[n][k];assert p==r['prompt_ids'] and sd==r['seed'],(n,k);c=g[:4096];cl=TE in c;c=c[:c.index(TE)] if cl else c;
            if not cl and len(c)<4096: assert c[-1]==248046,(n,k,len(c),c[-3:]);c=c[:-1];cl=True;early.append((n,k,len(c)))   # end token inside the thinking: the project's end rule, </think> in its place
            h=c+tail(r['meta'])
            o[i%5].append(dict(rid=f'{k}@{n}72',group=k,prompt_ids=p,hist=h,t_b=len(h),kind='Q',klref=None,actions=['stopq@'+','.join(map(str,range(24)))],after='free',seed=r['seed'],n_end=len(h)+800,sched=[],meta=dict(r['meta'],arm=n,t0=len(c),closed=int(cl),set=W)))
    for i,x in enumerate(o): print(early if i==0 else '');json.dump(dict(plan='HX1017',rows=x),open(R+f't72r_{W}{i}.json','w'));print(i,len(x),'closed',{n:sum(y['meta']['closed'] for y in x if y['meta']['arm']==n) for n in F})
