"""score98.py (= score91d.py for arm HK, own output): step 98 under the deadline.  grade (container, all d91_* in) | read (host): step 91 under the deadline (= score87.py; p40). Texts of the arms still thinking at 7,392 = the forced answer, others = natural by 8,192. EE read by the exact state"""
import sys,os,json,re,glob,subprocess,numpy as np
A=next(p for p in('/data-store1/leesangjun/SSD/SJ/actquant_rloop/','/SSD/actquant_rloop/') if os.path.exists(p+'E-0194/b/results'));od=A+'E-0194/b/results';AR={}
if sys.argv[1]=='grade':
    from score194h import box,Tk,IM
    n_=lambda s:re.sub(r'[^a-z0-9]','',str(s).lower());W={};info={}
    for f in sorted(glob.glob(A+'E-0191/specs/d91_HK_*.json')):
        j=os.path.basename(f)[:-5];g_=A+(f'E-0191/out/f/{j}.jsonl' if j.startswith('d91_E') else f'E-0194/b/{j}.jsonl')
        if not all(os.path.exists((A+(f'E-0191/out/f/{os.path.basename(q)[:-5]}.jsonl' if '/d91_E' in q else f'E-0194/b/{os.path.basename(q)[:-5]}.jsonl'))+'.info.json') for q in glob.glob(f.rsplit('_',1)[0]+'_*.json')): print('ARM NOT COMPLETE:',j);continue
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
            W.setdefault((a,t),[]).append(dict(model='hybrid',bench=t,task=t,arm='d91'+a,seed=x['seed'],id=x['group'],idx=m['idx'],gold=m['gold'],gen_ids=z,hit_cap=False,prompt_len=0,n_tokens=len(z),n_gen=len(z),text=Tk.decode(z,skip_special_tokens=False)))
    out={}
    for (a,t),w in W.items():
        fn=f'{od}/rows_d91{a}_{t}.jsonl';open(fn,'w').writelines(json.dumps(x)+'\n' for x in w);subprocess.run([sys.executable,A+'E-0169/p3/score169.py',fn,'--task',t,'--out',f'{od}/pu_d91{a}_{t}.jsonl'],check=True,stdout=subprocess.DEVNULL)
        v={u['id']:100.*(u['value']>0) for u in map(json.loads,open(f'{od}/pu_d91{a}_{t}.jsonl'))};assert len(v)==len(w);out.setdefault(a,{}).update({t+'|'+k:x for k,x in v.items()})
    json.dump(dict(forced=out,info={'|'.join(k):v for k,v in info.items()}),open(od+'/d91HK_forced.json','w'));print('graded',{a:len(v) for a,v in out.items()});sys.exit()

h=os.path.dirname(os.path.abspath(__file__));import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): sys.argv=['x'];exec(open(h+'/len91.py').read())
G_=json.load(open(od+'/d91HK_forced.json'));P['HK']=nat('HK');print('forced, answers not closed',G_['info']);F['HK']=G_['forced']['HK'];rg=np.random.default_rng(0)
def dl(n,k): j=k[0]+'|'+k[1];return F[n][j] if j in F[n] else one(n,k,8192,False)
def cc(d): j=rg.integers(0,len(d),(10000,len(d)));return '%+.1f [%.1f, %.1f]'%(d.mean(),*np.percentile(d[j].mean(1),(2.5,97.5)))
for nm,I in(('all',I0),('maths',[k for k in I0 if k[0]=='math']),('puzzles',[k for k in I0 if k[0]=='zebra']),('forced in both',[k for k in I0 if all(k[0]+'|'+k[1] in F[n] for n in('HK','RSR'))])):
    v={n:np.array([dl(n,k) for k in I]) for n in('HK','RSR','DBR')};print(nm,len(I),{n:round(float(x.mean()),1) for n,x in v.items()},'HK - RSR',cc(v['HK']-v['RSR']),'| RSR - DBR',cc(v['RSR']-v['DBR']))
