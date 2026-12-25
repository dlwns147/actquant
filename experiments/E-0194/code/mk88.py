"""mk88.py end | force Q...(X H D A): step 88 specs. end (host): texts of fz8_{D,A} that ended inside the thinking before 8,192: end token replaced by </think>, then free to 8,192 -> e88_{D,A}.json. force (container): HX, HC (rows_fzHX / fzHC, end rule included), DB7, A2u (fz8 + e88) still thinking at 7,392 -> </think> + opened answer (mk85.py's tails) -> d88_{X,H,D,A}_{i}.json; arm in meta.arm85 = fzHX, fzHC, fzDB7, fzA2u"""
import json,os,sys
B=next(p for p in('/data-store1/leesangjun/SSD/SJ/actquant_rloop/','/SSD/actquant_rloop/') if os.path.exists(p+'E-0194/b/results'));R=B+'E-0191/specs/';E=B+'E-0194/b/';TE=248069;T0=7392;KS=[f'0{i}' for i in range(7)]+['m0','m1','m2','m3'];X=[248069,271,332,18770,21134,332,271,13682,198,59,76367,90]
def slim(f):
    assert os.path.exists(f+'.info.json'),f
    for l in open(f): i,e=l.index('"st": ['),l.rindex('"stopped"');yield json.loads(l[:i]+l[e:])
def nat(a):
    S={};G={}
    for k in KS: J=json.load(open(R+f'fz8_{a}_{k}.json'));S.update({x['group']:x for x in J['rows']});G.update({r['group']:r for r in slim(E+f'fz8_{a}_{k}.jsonl')})
    assert len(S)==len(G)==746,(a,len(S),len(G));return S,G,J['plan']
if sys.argv[1]=='end':
    for a in('D','A'):
        S,G,p=nat(a);o=[]
        for k,g in G.items():
            h=list(g['gen'])
            if not g['stopped'] or TE in h: continue
            assert h[-1] in(248046,248044);h[-1]=TE;x=S[k];x.update(rid=k+'_'+a+'88e',hist=h,t_b=len(h),after='free');o.append(x)
        print(a,'ended inside the thinking',len(o));json.dump(dict(plan=p,rows=o),open(R+f'e88_{a}.json','w')) if o else None
    sys.exit()
from transformers import AutoTokenizer
T=AutoTokenizer.from_pretrained(B+'models/q35_4b_w4awqclipstd_bf16')
def tail(m): return [TE]+T.encode('\n\n{\n    "reasoning": "As worked out above.",\n    "solution": {\n        "House 1": {\n            "'+m['gold']['header'][1]+'": "',add_special_tokens=False)
SP={x['group']:x for k in KS for x in json.load(open(R+f'fz8_D_{k}.json'))['rows']};assert len(SP)==746
for q,n,p in(('X','fzHX','HX1017'),('H','fzHC','HX1017'),('D','fzDB7','DB7'),('A','fzA2u','A2')):
    if q not in sys.argv[2:]: continue
    if q in'XH': g={r['id']:(r['gen_ids'],r['seed']) for t in('math','zebra') for r in map(json.loads,open(E+f'results/rows_{n}_{t}.jsonl'))}
    else:
        _,G,_=nat(q);g={k:(r['gen'],SP[k]['seed']) for k,r in G.items()};f=E+f'e88_{q}.jsonl'
        if os.path.exists(R+f'e88_{q}.json'): g.update({r['group']:(r['gen'],SP[r['group']]['seed']) for r in slim(f)})
    assert set(g)==set(SP),(n,len(g));o=[]
    for k in sorted(g):
        h,sd=g[k];assert sd==SP[k]['seed'],k
        if len(h)<=T0 or TE in h[:T0]: continue
        x=json.loads(json.dumps(SP[k]));z=x['meta']['task']=='zebra';h=h[:T0]+(tail(x['meta']) if z else X);x.update(rid=k+'@'+n,hist=h,t_b=len(h),n_end=T0+800 if z else len(h)+64,after='free',actions=[],sched=[[1,['rsr']]]);x['meta'].update(t0=T0,arm85=n);o.append(x)
    N=-(-len(o)//100)
    for i in range(N): json.dump(dict(plan=p,rows=o[i::N]),open(R+f'd88_{q}_{i}.json','w'))
    print(n,'forced',len(o),'in',N)
