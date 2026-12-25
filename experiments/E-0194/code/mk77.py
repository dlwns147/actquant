"""mk77.py gen | read: step 77. gen: t77_{K1,J1}_{0,1}.json = the 264 puzzles of 5-6 houses (132 development, 132 never-used until step 62) to 8,200 generated tokens, layers 8-15 freed (map t73_K0, run194t77.sh). read: t77r_{0..7}.json, exact reader: thinking of F1u, HC, K1, J1 (264) and EE, DB7u (132 development) cut at 8,192 or its close + opened table. Host"""
import json,glob,sys
from tokenizers import Tokenizer
B='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';R=B+'E-0191/specs/';TE=248069;EOS=248046;jl=lambda f:map(json.loads,open(f));big=lambda x:x['meta']['task']=='zebra' and len(x['meta']['gold']['rows'])>=5;M=8192
Q={r['group']:dict(r,meta=dict(r['meta'],set='fresh')) for i in range(7) for r in json.load(open(R+f'bfz_F1u_0{i}.json'))['rows'] if big(r)};assert len(Q)==132
Q.update({r['group']:dict(r,meta=dict(r['meta'],set='dev')) for i in range(4) for r in json.load(open(R+f't68_K1_{i}.json'))['rows'] if big(r)});assert len(Q)==264;I=sorted(Q)
if sys.argv[1]=='gen':
    for n,p in(('K1','F1'),('J1','HX1017')):
        for h in(0,1): o=[dict(Q[k],rid=f'{k}_{n}77',hist=[],t_b=1,actions=[],sched=[[1,['rsr']],[2,['stopq@8,9,10,11,12,13,14,15']]],after='free',n_end=8200) for k in I[h::2]];json.dump(dict(plan=p,rows=o),open(R+f't77_{n}_{h}.json','w'));print(n,h,len(o))
else:
    T=Tokenizer.from_file(B+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');tail=lambda m:[TE]+T.encode('\n\n{\n    "reasoning": "As worked out above.",\n    "solution": {\n        "House 1": {\n            "'+m['gold']['header'][1]+'": "',add_special_tokens=False).ids
    F={}
    for n,ps in(('F1u',('E-0194/b/F1u_0[0-7]','E-0194/b/bfz_F1u_0?')),('HC',('E-0194/b/HC_0[0-7]','E-0194/b/bfz_HC_0?')),('K1',('E-0191/out/f/t77_K1_?',)),('J1',('E-0191/out/f/t77_J1_?',)),('DB7u',('E-0194/b/DB7u_0[0-7]',))): F[n]={r['group']:(r['gen'],r['prompt_ids'],r['seed']) for p in ps for f in sorted(glob.glob(B+p+'.jsonl')) for r in jl(f) if r['group'] in Q}
    F['EE']={r['id']:(r['gen_ids'],None,r['seed']) for r in jl(B+'E-0187/results/rows_EE_zebra.jsonl') if r['id'] in Q};print({n:len(g) for n,g in F.items()});assert all(len(F[n])==(132 if n in('EE','DB7u') else 264) for n in F)
    o=[[] for _ in range(8)]
    for i,k in enumerate(I):
        for n in F:
            if k not in F[n]: continue
            g,p,sd=F[n][k];assert(p is None or p==Q[k]['prompt_ids']) and sd==Q[k]['seed'],(n,k);c=g[:M];e=min([c.index(x) for x in(TE,EOS) if x in c],default=None);assert e is not None or len(c)==M,(n,k,len(c));c=c if e is None else c[:e];h=c+tail(Q[k]['meta'])
            o[i%8].append(dict(rid=f'{k}@{n}77',group=k,prompt_ids=Q[k]['prompt_ids'],hist=h,t_b=len(h),kind='Q',klref=None,actions=['stopq@'+','.join(map(str,range(24)))],after='free',seed=sd,n_end=len(h)+800,sched=[],meta=dict(Q[k]['meta'],arm=n,t0=len(c),closed=int(e is not None))))
    for i,x in enumerate(o): json.dump(dict(plan='HX1017',rows=x),open(R+f't77r_{i}.json','w'))
    print([len(x) for x in o],'closed',{n:sum(y['meta']['closed'] for x in o for y in x if y['meta']['arm']==n) for n in F})
