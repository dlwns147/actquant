"""score99.py (= score88.py for arm V = DB7 + compensation; own files) natural | grade (container) | read (host): step 99, frozen reading of plan.md; maths answers re-checked by value (geq.py) in every arm. step 88, frozen reading of plan.md: the 746 never-used items, one seed. natural = final194-style grading of fz8_{D,A} with end-rule texts e88 -> pu_fzDB7, pu_fzA2u; grade = forced answers d88_*"""
import sys,os,json,re,glob,subprocess,numpy as np
A=next(p for p in('/data-store1/leesangjun/SSD/SJ/actquant_rloop/','/SSD/actquant_rloop/') if os.path.exists(p+'E-0194/b/results'));od=A+'E-0194/b/results'
if sys.argv[1]=='natural':
    from transformers import AutoTokenizer
    T=AutoTokenizer.from_pretrained(A+'models/q35_4b_w4awqclipstd_bf16')
    def slim(f):
        assert os.path.exists(f+'.info.json'),f
        for l in open(f): i,e=l.index('"st": ['),l.rindex('"stopped"');yield json.loads(l[:i]+l[e:])
    for q,n in(('V','fzDB7v'),):
        G={r['group']:r for k in [f'0{i}' for i in range(7)]+['m0','m1','m2','m3'] for r in slim(A+f'E-0194/b/fz8_{q}_{k}.jsonl')};e=0
        if os.path.exists(A+f'E-0191/specs/e88_{q}.json'):
            for r in slim(A+f'E-0194/b/e88_{q}.jsonl'): G[r['group']]=r;e+=1
        assert len(G)==746
        for t in('math','zebra'):
            w=[dict(model='hybrid',bench=t,task=t,arm=n,seed=r['seed'],id=k,idx=r['meta']['idx'],gold=r['meta']['gold'],gen_ids=r['gen'],hit_cap=not r['stopped'],prompt_len=0,n_tokens=len(r['gen']),n_gen=len(r['gen']),text=T.decode(r['gen'],skip_special_tokens=False)) for k,r in sorted(G.items()) if r['meta']['task']==t]
            fn=f'{od}/rows_{n}_{t}.jsonl';open(fn,'w').writelines(json.dumps(x)+'\n' for x in w);subprocess.run([sys.executable,A+'E-0169/p3/score169.py',fn,'--task',t,'--out',f'{od}/pu_{n}_{t}.jsonl'],check=True,stdout=subprocess.DEVNULL)
        print(n,'natural graded, end rule',e)
    sys.exit()
if sys.argv[1]=='grade':
    from score194h import box,Tk,IM
    n_=lambda s:re.sub(r'[^a-z0-9]','',str(s).lower());W={};info={}
    for f in sorted(glob.glob(A+'E-0191/specs/d88_V_*.json')):
        j=os.path.basename(f)[:-5];g_=A+f'E-0194/b/{j}.jsonl'
        if not os.path.exists(g_+'.info.json'): raise SystemExit('not in '+j)
        S={x['rid']:x for x in json.load(open(f))['rows']};n=0
        Gs={}
        for l in open(g_): i,e=l.index('"st": ['),l.rindex('"stopped"');r=json.loads(l[:i]+l[e:]);Gs[r['rid']]=r
        assert set(Gs)==set(S),(j,len(Gs),len(S))
        for k,x in S.items():
            r=Gs[k];m=x['meta'];t=m['task'];g=r['gen'];assert g[:x['t_b']]==x['hist'],k;a=m['arm85'];I=info.setdefault((a,t),[0,0]);I[0]+=1
            if t=='zebra':
                s=Tk.decode(g[m['t0']:],skip_special_tokens=True);s=s[s.index('{'):] if '{' in s else ''
                try: o,_=json.JSONDecoder().raw_decode(s)
                except Exception: o=None
                I[1]+=o is None;z=Tk.encode('</think>\n\n'+(json.dumps(o) if o else s),add_special_tokens=False)
            else: b,ok=box(Tk.decode(g[x['t_b']:],skip_special_tokens=True));I[1]+=not ok;z=Tk.encode('</think>\n\n$$\n\\boxed{'+b+'}\n$$',add_special_tokens=False)+[IM]
            W.setdefault((a,t),[]).append(dict(model='hybrid',bench=t,task=t,arm='d88'+a,seed=x['seed'],id=x['group'],idx=m['idx'],gold=m['gold'],gen_ids=z,hit_cap=False,prompt_len=0,n_tokens=len(z),n_gen=len(z),text=Tk.decode(z,skip_special_tokens=False)))
    out={}
    for (a,t),w in W.items():
        fn=f'{od}/rows_d88{a}_{t}.jsonl';open(fn,'w').writelines(json.dumps(x)+'\n' for x in w);subprocess.run([sys.executable,A+'E-0169/p3/score169.py',fn,'--task',t,'--out',f'{od}/pu_d88{a}_{t}.jsonl'],check=True,stdout=subprocess.DEVNULL)
        v={u['id']:100.*(u['value']>0) for u in map(json.loads,open(f'{od}/pu_d88{a}_{t}.jsonl'))};assert len(v)==len(w);out.setdefault(a,{}).update({t+'|'+k:x for k,x in v.items()})
    json.dump(dict(forced=out,info={'|'.join(k):v for k,v in info.items()}),open(od+'/d88V_forced.json','w'));print('graded',{a:len(v) for a,v in out.items()});sys.exit()
g=open(os.path.dirname(os.path.abspath(__file__))+'/geq.py').read();exec('import math\n'+g[g.index('def val('):g.index('new={a:0')])
AR=dict(A2u='fzA2u',V='fzDB7v',DB7='fzDB7',HX='fzHX',HC='fzHC');J=json.load(open(od+'/d88_forced.json'));J2=json.load(open(od+'/d88V_forced.json'));F={**J['forced'],**J2['forced']};print('forced V: number, answers not closed',J2['info']);rg=np.random.default_rng(0)
rd=lambda f:list(map(json.loads,open(od+'/'+f)));P={};RW={};ch={}
def eq(r):
    x=lb(r['text'].split('</think>')[-1]);
    if x is None: return False
    a,b=val(r['gold']),val(x);return a is not None and b is not None and abs(a-b)<1e-6*max(1,abs(a))
for a,n in AR.items():
    P[a]={}
    for t in('math','zebra'):
        T={r['id']:r for r in rd(f'rows_{n}_{t}.jsonl')};TF={r['id']:r for r in rd(f'rows_d88{n}_{t}.jsonl')}
        for u in rd(f'pu_{n}_{t}.jsonl'):
            k=(t,u['id']);o=u['value']>0 and u['n_gen']<=8192 and not u['hit_cap'];e=o or (t=='math' and T[u['id']]['n_gen']<=8192 and not T[u['id']]['hit_cap'] and eq(T[u['id']]));j=t+'|'+u['id']
            f0=F[n][j]>0 if j in F[n] else o;f=(f0 or (t=='math' and eq(TF[u['id']]))) if j in F[n] else e
            P[a][k]=(100.*o,100.*f0,100.*e,100.*f)
    ch[a]=[int(sum(y[i+2]>y[i] for y in P[a].values())) for i in(0,1)]
I0=sorted(P['HX']);assert all(set(p)==set(I0) and len(p)==746 for p in P.values());H={('zebra',r['id']):len(r['gold']['rows']) for r in rd('rows_fzHX_zebra.jsonl')};print('answers equal in value but graded wrong (natural, deadline)',ch)
def c(d): j=rg.integers(0,len(d),(10000,len(d)));return d.mean(),*np.percentile(d[j].mean(1),(2.5,97.5))
q=lambda t:'%+.2f [%.2f, %.2f]'%t;K={}
for v,o in(('frozen grader',0),('value-checked',2)):
    print('=====',v)
    for n,I in(('all',I0),('maths',[k for k in I0 if k[0]=='math']),('puzzles',[k for k in I0 if k[0]=='zebra']),('5-6 houses',[k for k in I0 if k[0]=='zebra' and H[k]>=5])):
        V=lambda a,f:np.array([P[a][k][o+f] for k in I]);print('##',n,len(I),' | '.join('%s %.1f / %.1f'%(a,V(a,0).mean(),V(a,1).mean()) for a in AR))
        for a,b in(('A2u','V'),('V','DB7'),('HC','V')): K[v,n,a,b]=(c(V(a,0)-V(b,0)),c(V(a,1)-V(b,1)));print('    %s - %s natural %s | deadline %s'%(a,b,*map(q,K[v,n,a,b])))
x=K['frozen grader','all','A2u','V'];print('FROZEN','THE SCORE WINS' if x[1][1]>0 else 'WINS BY STOPPING ONLY' if x[0][1]>0 else 'NO CREDIT TO THE SCORE')
