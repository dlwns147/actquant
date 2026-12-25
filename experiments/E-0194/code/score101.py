"""score101.py grade (container) | read (host): step 101, frozen reading of plan.md: 200 hard maths, end after </think> free to 8,192 (d101) against the opened box (d88); last box, official grader or equal value (geq.py)"""
import sys,os,json,re,glob,subprocess,math,numpy as np
A=next(p for p in('/data-store1/leesangjun/SSD/SJ/actquant_rloop/','/SSD/actquant_rloop/') if os.path.exists(p+'E-0194/b/results'));od=A+'E-0194/b/results/';Q=dict(X='fzHX',H='fzHC',D='fzDB7',A='fzA2u',V='fzDB7v')
rd=lambda f:list(map(json.loads,open(od+f)))
if sys.argv[1]=='grade':
    from score194h import Tk
    for q,n in Q.items():
        w=[]
        for f in sorted(glob.glob(A+f'E-0191/specs/d101_{q}_*.json')):
            S={x['rid']:x for x in json.load(open(f))['rows']};g_=A+'E-0194/b/'+os.path.basename(f)[:-5]+'.jsonl';assert os.path.exists(g_+'.info.json');G={}
            for l in open(g_): i,e=l.index('"st": ['),l.rindex('"stopped"');r=json.loads(l[:i]+l[e:]);G[r['rid']]=r
            assert set(G)==set(S)
            for k,x in S.items():
                g=G[k]['gen'];assert g[:x['t_b']]==x['hist'] and len(g)<=8192;z=[248069]+g[x['t_b']-1:];w.append(dict(model='hybrid',bench='math',task='math',arm='d101'+q,seed=x['seed'],id=x['group'],idx=x['meta']['idx'],gold=x['meta']['gold'],gen_ids=z,hit_cap=not G[k]['stopped'],prompt_len=0,n_tokens=len(z),n_gen=len(z),text=Tk.decode(z,skip_special_tokens=False)))
        fn=od+f'rows_d101{q}_math.jsonl';open(fn,'w').writelines(json.dumps(x)+'\n' for x in w);subprocess.run([sys.executable,A+'E-0169/p3/score169.py',fn,'--task','math','--out',od+f'pu_d101{q}_math.jsonl'],check=True,stdout=subprocess.DEVNULL);print(q,len(w),'cut',sum(x['hit_cap'] for x in w))
    sys.exit()
g=open(os.path.dirname(os.path.abspath(__file__))+'/geq.py').read();exec(g[g.index('def val('):g.index('new={a:0')])
def eq(r):
    x=lb(r['text'].split('</think>')[-1]);a,b=val(r['gold']),None if x is None else val(x);return a is not None and b is not None and abs(a-b)<1e-6*max(1,abs(a))
def ok(rows,pu): T={r['id']:r for r in rd(rows)};return {u['id']:bool(u['value']>0 or eq(T[u['id']])) for u in rd(pu)},T
P={};fr={};info={}
for q,n in Q.items():
    na,T=ok(f'rows_{n}_math.jsonl',f'pu_{n}_math.jsonl');na={k:v and T[k]['n_gen']<=8192 and not T[k]['hit_cap'] for k,v in na.items()};bx,_=ok(f'rows_d88{n}_math.jsonl',f'pu_d88{n}_math.jsonl');f,TF=ok(f'rows_d101{q}_math.jsonl',f'pu_d101{q}_math.jsonl');assert set(f)==set(bx) and len(na)==200
    P[q,'box'],P[q,'free']=({k:100.*z.get(k,v) for k,v in na.items()} for z in(bx,f));info[q]=dict(forced=len(f),no_box=sum(lb(r['text'].split('</think>')[-1]) is None for r in TF.values()),cut=sum(r['hit_cap'] for r in TF.values()),median_tokens=int(np.median([r['n_gen'] for r in TF.values()])))
I=sorted(P['X','box']);rg=np.random.default_rng(0);v=lambda q,e:np.array([P[q,e][k] for k in I]);c=lambda d:(d.mean(),*np.percentile(d[rg.integers(0,200,(10000,200))].mean(1),(2.5,97.5)));s=lambda t:'%+.1f [%.1f, %.1f]'%t
for q in Q: print(q,'opened box %.1f, free answer %.1f, change'%(v(q,'box').mean(),v(q,'free').mean()),s(c(v(q,'free')-v(q,'box'))),info[q])
for a,b in(('A','H'),('X','D'),('A','V'),('H','V')):
    x,y=(c(v(a,e)-v(b,e)) for e in('box','free'));d=c(v(a,'free')-v(b,'free')-v(a,'box')+v(b,'box'));print(a,'-',b,'box',s(x),'free',s(y),'change',s(d))
    if a=='A' and b=='H': print('   FROZEN','BOX ARTEFACT' if d[0]>=3 and y[1]<=0<=y[2] else 'NOT THE BOX' if y[0]<=-4 else 'OPEN')
