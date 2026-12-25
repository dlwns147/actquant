"""mk74.py: step 74. (a) t74r_{0..15}.json, exact reader (run191u ZERO): 414 development puzzles of 2-4 houses x F1u, HC, K1, EE (exact state), thinking cut at 1,024 and 2,048 generated tokens (or its own close) + opened table; a text closed by 1,024 is read once and counts at both cuts. (b) t74_{F,H}.json: step 73's 137 puzzles, thinking written by the EXACT state to 4,096 or its close, forced. Host"""
import json,glob
from tokenizers import Tokenizer
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';R=D+'E-0191/specs/';TE=248069;EOS=248046;jl=lambda f:map(json.loads,open(f))
T=Tokenizer.from_file(D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');tail=lambda m:[TE]+T.encode('\n\n{\n    "reasoning": "As worked out above.",\n    "solution": {\n        "House 1": {\n            "'+m['gold']['header'][1]+'": "',add_special_tokens=False).ids
P=[json.load(open(R+f't68_K1_{i}.json'))['rows'] for i in range(4)];Q={r['group']:r for x in P for r in x};G={}
for n,p in(('F1u','E-0194/b/F1u_0[0-7]'),('HC','E-0194/b/HC_0[0-7]'),('K1','E-0191/out/f/t68_K1_[0-3]')): G[n]={r['group']:(r['gen'],r['prompt_ids'],r['seed']) for f in sorted(glob.glob(D+p+'.jsonl')) for r in jl(f) if r['group'] in Q}
G['EE']={r['id']:(r['gen_ids'],None,r['seed']) for r in jl(D+'E-0187/results/rows_EE_zebra.jsonl') if r['id'] in Q}
def cut(g,m):   # thinking up to m tokens or its close; end token inside the thinking counts as a close
    c=g[:m];i=min([c.index(x) for x in(TE,EOS) if x in c],default=None);assert i is not None or len(c)==m;return(c if i is None else c[:i]),i is not None
o=[[] for _ in range(16)];cnt={};I=[k for k in Q if len(Q[k]['meta']['gold']['rows'])<=4]
for i,k in enumerate(I):
    r=Q[k]
    for n in G:
        g,p,sd=G[n][k];assert(p is None or p==r['prompt_ids']) and sd==r['seed'],(n,k);a=[]
        for m in(1024,2048):
            c,cl=cut(g,m)
            if m==2048 and a and a[0]: continue
            a.append(cl);h=c+tail(r['meta']);cnt[n,m]=cnt.get((n,m),0)+1
            o[i%16].append(dict(rid=f'{k}@{n}@{m}',group=k,prompt_ids=r['prompt_ids'],hist=h,t_b=len(h),kind='Q',klref=None,actions=['stopq@'+','.join(map(str,range(24)))],after='free',seed=sd,n_end=len(h)+500,sched=[],meta=dict(r['meta'],arm=n,cut=m,t0=len(c),closed=int(cl))))
for i,x in enumerate(o): json.dump(dict(plan='HX1017',rows=x),open(R+f't74r_{i}.json','w'))
print('puzzles',len(I),'rows per part',[len(x) for x in o],cnt)
f=[]
for r in P[0]:
    g=G['EE'][r['group']][0][:4096];c=TE in g;g=g[:g.index(TE)+1] if c else g
    if not c and len(g)<4096: g=g[:-1]
    f.append(dict(r,rid=r['group']+'_74',hist=g,t_b=len(g),after='forced',actions=[],n_end=len(g),meta=dict(r['meta'],writer='EE',closed=int(c))))
for n,p in(('F','F1'),('H','HX1017')): json.dump(dict(plan=p,rows=f),open(R+f't74_{n}.json','w'))
print('forced',len(f),'closed',sum(x['meta']['closed'] for x in f),'tokens',sum(x['t_b'] for x in f))
