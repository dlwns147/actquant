"""score97.py (= score93.py; e = end rule on puzzles) natural ARM... | grade ARM... (container) | read (host): step 93, frozen reading of plan.md: mean laws alone (D0r, H0r) and the exact state (ZERO) on the 746 never-used items, one seed (= score88.py)"""
import sys,os,json,re,glob,subprocess,numpy as np
A=next(p for p in('/data-store1/leesangjun/SSD/SJ/actquant_rloop/','/SSD/actquant_rloop/') if os.path.exists(p+'E-0194/b/results'));od=A+'E-0194/b/results'
if sys.argv[1]=='natural':
    from transformers import AutoTokenizer
    T=AutoTokenizer.from_pretrained(A+'models/q35_4b_w4awqclipstd_bf16')
    def slim(f):
        assert os.path.exists(f+'.info.json'),f
        for l in open(f): i,e=l.index('"st": ['),l.rindex('"stopped"');yield json.loads(l[:i]+l[e:])
    for q,n in((a,'n97'+a) for a in sys.argv[2:]):
        G={r['group']:r for k in ([f'0{i}' for i in range(7)]+(['m0','m1','m2','m3'] if os.path.exists(A+f'E-0194/b/n97_{q}_m3.jsonl.info.json') else [])) for r in slim(A+f'E-0194/b/n97_{q}_{k}.jsonl')};e=0
        if os.path.exists(A+f'E-0194/b/n97_{q}_e.jsonl.info.json'):
            for r in slim(A+f'E-0194/b/n97_{q}_e.jsonl'): G[r['group']]=r;e+=1
        assert len(G) in(546,746)
        for t in('math','zebra'):
            if t=='math' and len(G)==546: continue
            w=[dict(model='hybrid',bench=t,task=t,arm=n,seed=r['seed'],id=k,idx=r['meta']['idx'],gold=r['meta']['gold'],gen_ids=r['gen'],hit_cap=not r['stopped'],prompt_len=0,n_tokens=len(r['gen']),n_gen=len(r['gen']),text=T.decode(r['gen'],skip_special_tokens=False)) for k,r in sorted(G.items()) if r['meta']['task']==t]
            fn=f'{od}/rows_{n}_{t}.jsonl';open(fn,'w').writelines(json.dumps(x)+'\n' for x in w);subprocess.run([sys.executable,A+'E-0169/p3/score169.py',fn,'--task',t,'--out',f'{od}/pu_{n}_{t}.jsonl'],check=True,stdout=subprocess.DEVNULL)
        print(n,'natural graded, end rule',e)
    sys.exit()
if sys.argv[1]=='grade':
    from score194h import box,Tk,IM
    n_=lambda s:re.sub(r'[^a-z0-9]','',str(s).lower());W={};info={}
    for f in sorted(sum((glob.glob(A+f'E-0191/specs/n97_{a}_d*.json') for a in sys.argv[2:]),[])):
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
            W.setdefault((a,t),[]).append(dict(model='hybrid',bench=t,task=t,arm='d97'+a,seed=x['seed'],id=x['group'],idx=m['idx'],gold=m['gold'],gen_ids=z,hit_cap=False,prompt_len=0,n_tokens=len(z),n_gen=len(z),text=Tk.decode(z,skip_special_tokens=False)))
    out={}
    for (a,t),w in W.items():
        fn=f'{od}/rows_d97{a}_{t}.jsonl';open(fn,'w').writelines(json.dumps(x)+'\n' for x in w);subprocess.run([sys.executable,A+'E-0169/p3/score169.py',fn,'--task',t,'--out',f'{od}/pu_d97{a}_{t}.jsonl'],check=True,stdout=subprocess.DEVNULL)
        v={u['id']:100.*(u['value']>0) for u in map(json.loads,open(f'{od}/pu_d97{a}_{t}.jsonl'))};assert len(v)==len(w);out.setdefault(a,{}).update({t+'|'+k:x for k,x in v.items()})
    json.dump(dict(forced=out,info={'|'.join(k):v for k,v in info.items()}),open(od+'/d97_forced.json','w'));print('graded',{a:len(v) for a,v in out.items()});sys.exit()

AR=dict(EX='n93ZERO',H0r='n93H0r',D0r='n93D0r',**{a:'n97'+a for a in('Ra','K56','F16')});rg=np.random.default_rng(0);TE=248069
R={a:{r['id']:r for r in map(json.loads,open(f'{od}/rows_{n}_zebra.jsonl'))} for a,n in AR.items()};P={a:{u['id']:(u['value']>0,u['n_gen'],bool(u['hit_cap'])) for u in map(json.loads,open(f'{od}/pu_{n}_zebra.jsonl'))} for a,n in AR.items()};I=sorted(P['EX']);assert len(I)==546 and all(set(p)==set(I) for p in P.values())
fin={a:np.array([P[a][k][1]<=8192 and not P[a][k][2] and TE in R[a][k]['gen_ids'] for k in I]) for a in AR};v={a:np.array([100.*P[a][k][0] for k in I])*fin[a] for a in AR};j=rg.integers(0,546,(10000,546));ci=lambda d:'%+.2f [%.2f, %.2f]'%(d.mean(),*np.percentile(d[j].mean(1),(2.5,97.5)))
for a in AR: print(a,'right %.1f finished %.1f wrong of finished %.1f %%, ended inside the thinking %d'%(v[a].mean(),100*fin[a].mean(),100-v[a][fin[a]].mean(),sum((not P[a][k][2]) and TE not in R[a][k]['gen_ids'] for k in I)))
g=v['H0r']-v['D0r'];gf=100.*(fin['H0r']*1-fin['D0r']);br={a:np.array([100.*(f and not x>0) for f,x in zip(fin[a],v[a])]) for a in AR}
for a in('Ra','K56','F16'):
    d=v[a]-v['D0r'];s=d[j].mean(1)/g[j].mean(1);df=100.*(fin[a]*1-fin['D0r']);print(a,'- D0r',ci(d),'share %.2f [%.2f, %.2f]'%(d.mean()/g.mean(),*np.percentile(s,(2.5,97.5))),'| finished',ci(df),'share %.2f'%(df.mean()/gf.mean()),'| wrong finished among all',ci(br[a]-br['D0r']))
