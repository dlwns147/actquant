"""score93.py natural ARM... | grade ARM... (container) | read (host): step 93, frozen reading of plan.md: mean laws alone (D0r, H0r) and the exact state (ZERO) on the 746 never-used items, one seed (= score88.py)"""
import sys,os,json,re,glob,subprocess,numpy as np
A=next(p for p in('/data-store1/leesangjun/SSD/SJ/actquant_rloop/','/SSD/actquant_rloop/') if os.path.exists(p+'E-0194/b/results'));od=A+'E-0194/b/results'
if sys.argv[1]=='natural':
    from transformers import AutoTokenizer
    T=AutoTokenizer.from_pretrained(A+'models/q35_4b_w4awqclipstd_bf16')
    def slim(f):
        assert os.path.exists(f+'.info.json'),f
        for l in open(f): i,e=l.index('"st": ['),l.rindex('"stopped"');yield json.loads(l[:i]+l[e:])
    for q,n in((a,'n93'+a) for a in sys.argv[2:]):
        G={r['group']:r for k in [f'0{i}' for i in range(7)]+['m0','m1','m2','m3'] for r in slim(A+f'E-0194/b/n93_{q}_{k}.jsonl')};e=0
        if os.path.exists(A+f'E-0191/specs/n93_{q}_e.json'):
            for r in slim(A+f'E-0194/b/n93_{q}_e.jsonl'): G[r['group']]=r;e+=1
        assert len(G)==746
        for t in('math','zebra'):
            w=[dict(model='hybrid',bench=t,task=t,arm=n,seed=r['seed'],id=k,idx=r['meta']['idx'],gold=r['meta']['gold'],gen_ids=r['gen'],hit_cap=not r['stopped'],prompt_len=0,n_tokens=len(r['gen']),n_gen=len(r['gen']),text=T.decode(r['gen'],skip_special_tokens=False)) for k,r in sorted(G.items()) if r['meta']['task']==t]
            fn=f'{od}/rows_{n}_{t}.jsonl';open(fn,'w').writelines(json.dumps(x)+'\n' for x in w);subprocess.run([sys.executable,A+'E-0169/p3/score169.py',fn,'--task',t,'--out',f'{od}/pu_{n}_{t}.jsonl'],check=True,stdout=subprocess.DEVNULL)
        print(n,'natural graded, end rule',e)
    sys.exit()
if sys.argv[1]=='grade':
    from score194h import box,Tk,IM
    n_=lambda s:re.sub(r'[^a-z0-9]','',str(s).lower());W={};info={}
    for f in sorted(sum((glob.glob(A+f'E-0191/specs/n93_{a}_d*.json') for a in sys.argv[2:]),[])):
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
            W.setdefault((a,t),[]).append(dict(model='hybrid',bench=t,task=t,arm='d93'+a,seed=x['seed'],id=x['group'],idx=m['idx'],gold=m['gold'],gen_ids=z,hit_cap=False,prompt_len=0,n_tokens=len(z),n_gen=len(z),text=Tk.decode(z,skip_special_tokens=False)))
    out={}
    for (a,t),w in W.items():
        fn=f'{od}/rows_d93{a}_{t}.jsonl';open(fn,'w').writelines(json.dumps(x)+'\n' for x in w);subprocess.run([sys.executable,A+'E-0169/p3/score169.py',fn,'--task',t,'--out',f'{od}/pu_d93{a}_{t}.jsonl'],check=True,stdout=subprocess.DEVNULL)
        v={u['id']:100.*(u['value']>0) for u in map(json.loads,open(f'{od}/pu_d93{a}_{t}.jsonl'))};assert len(v)==len(w);out.setdefault(a,{}).update({t+'|'+k:x for k,x in v.items()})
    json.dump(dict(forced=out,info={'|'.join(k):v for k,v in info.items()}),open(od+'/d93_forced.json','w'));print('graded',{a:len(v) for a,v in out.items()});sys.exit()
AR=dict(EX='n93ZERO',H0r='n93H0r',D0r='n93D0r',HX='fzHX',DB7='fzDB7',HC='fzHC');J=json.load(open(od+'/d93_forced.json'));print('forced: number, answers not closed',J['info']);F={'n93'+k:v for k,v in J['forced'].items()};F.update(json.load(open(od+'/d88_forced.json'))['forced']);rg=np.random.default_rng(0)
P={a:{(t,u['id']):(u['value']>0,u['n_gen'],bool(u['hit_cap'])) for t in('math','zebra') for u in map(json.loads,open(f'{od}/pu_{n}_{t}.jsonl'))} for a,n in AR.items()};I0=sorted(P['HX']);assert all(set(p)==set(I0) and len(p)==746 for p in P.values()) and all(n in F for n in AR.values())
def one(a,k,force): j=k[0]+'|'+k[1];g=P[a][k];return F[AR[a]][j] if force and j in F[AR[a]] else 100.*(g[0] and g[1]<=8192 and not g[2])
V=lambda a,I,f:np.array([one(a,k,f) for k in I]);K={}
def c(d): j=rg.integers(0,len(d),(10000,len(d)));return d.mean(),*np.percentile(d[j].mean(1),(2.5,97.5))
q=lambda t:'%+.2f [%.2f, %.2f]'%t;fo=lambda a,k:k[0]+'|'+k[1] in F[AR[a]]
for n,I in(('all',I0),('maths',[k for k in I0 if k[0]=='math']),('puzzles',[k for k in I0 if k[0]=='zebra'])):
    print('##',n,len(I),' | '.join('%s natural %.1f deadline %.1f'%(a,V(a,I,0).mean(),V(a,I,1).mean()) for a in AR))
    for a,b in(('H0r','D0r'),('HX','DB7'),('EX','H0r'),('EX','D0r'),('H0r','HX'),('D0r','DB7'),('EX','HC')):
        K[n,a,b]=[c(V(a,I,f)-V(b,I,f)) for f in(0,1)];print('    %s - %s natural %s | deadline %s'%(a,b,*map(q,K[n,a,b])),'| deadline gap in items by who was forced:',' '.join('%s %+d of %d'%(m,sum((one(a,k,1)>0)*1-(one(b,k,1)>0) for k in Z),len(Z)) for m,Z in ((m,[k for k in I if (fo(a,k),fo(b,k))==w]) for m,w in(('neither',(False,False)),('both',(True,True)),('only '+b,(False,True)),('only '+a,(True,False))))))
for f,m in((0,'natural'),(1,'deadline')):
    x,y=K['all','H0r','D0r'][f],K['all','HX','DB7'][f];z=K['all','EX','H0r'][f];print('FROZEN',m,'ratio %.2f'%(x[0]/y[0]),'THE LAW CONFIRMED' if x[0]/y[0]>=2/3 and x[1]>0 else 'NOT CONFIRMED','|','H0r HARMLESS' if z[2]<3 else 'H0r not shown harmless')
