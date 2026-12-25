"""score85.py grade (container, all d85_* in) | read (host): step 85, frozen reading of plan.md. D85 = right within 8,192 generated tokens under one deadline: texts still thinking at 7,392 = the forced answer (puzzles: score65.one's table reading; maths: score65.forced's box), others = natural result if complete by 8,192, else wrong. grade writes E-0194/b/results/d85_forced.json {arm: {task|id: 0/100}}"""
import sys,os,json,re,glob,subprocess,numpy as np
A=next(p for p in('/data-store1/leesangjun/SSD/SJ/actquant_rloop/','/SSD/actquant_rloop/') if os.path.exists(p+'E-0194/b/results'));od=A+'E-0194/b/results';AR=('HC','HCF','A2F','A2u','A2P')
if sys.argv[1]=='grade':
    from score194h import box,Tk,IM
    n_=lambda s:re.sub(r'[^a-z0-9]','',str(s).lower());W={};info={}
    for f in sorted(glob.glob(A+'E-0191/specs/d85_[HA]_*.json')):
        j=os.path.basename(f)[:-5];g_=A+f'E-0194/b/{j}.jsonl';assert os.path.exists(g_+'.info.json'),j;S={x['rid']:x for x in json.load(open(f))['rows']};n=0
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
            W.setdefault((a,t),[]).append(dict(model='hybrid',bench=t,task=t,arm='d85'+a,seed=x['seed'],id=x['group'],idx=m['idx'],gold=m['gold'],gen_ids=z,hit_cap=False,prompt_len=0,n_tokens=len(z),n_gen=len(z),text=Tk.decode(z,skip_special_tokens=False)))
    out={}
    for (a,t),w in W.items():
        fn=f'{od}/rows_d85{a}_{t}.jsonl';open(fn,'w').writelines(json.dumps(x)+'\n' for x in w);subprocess.run([sys.executable,A+'E-0169/p3/score169.py',fn,'--task',t,'--out',f'{od}/pu_d85{a}_{t}.jsonl'],check=True,stdout=subprocess.DEVNULL)
        v={u['id']:100.*(u['value']>0) for u in map(json.loads,open(f'{od}/pu_d85{a}_{t}.jsonl'))};assert len(v)==len(w);out.setdefault(a,{}).update({t+'|'+k:x for k,x in v.items()})
    json.dump(dict(forced=out,info={'|'.join(k):v for k,v in info.items()}),open(od+'/d85_forced.json','w'));print('graded',{a:len(v) for a,v in out.items()});sys.exit()
f=os.path.dirname(os.path.abspath(__file__))+'/score80.py';s=S0=open(f).read();sys.argv=['x','read'];exec(s[s.index('import sys'):s.index("G={a:arm(")].replace('__file__',repr(f)));exec(S0[S0.index('def c(d)'):S0.index('for n,I in(')])
F=json.load(open(od+'/d85_forced.json'));print('forced: number, answers not closed',F['info']);F=F['forced'];P={a:arm((a,a+'2')) for a in AR};I0=sorted(P['HC'][0])
def d(a,k,force=True): return np.mean([F[a+z][k[0]+'|'+k[1]] if force and k[0]+'|'+k[1] in F[a+z] else 100.*(g[k][0] and g[k][1]<=8192 and not g[k][2]) for z,g in zip(('','2'),P[a])])
D={a:{k:d(a,k) for k in I0} for a in AR};N={a:{k:d(a,k,False) for k in I0} for a in AR};K={}
# class: the original closes within 16K in both runs
cl={}
for n in('REF','REF2'):
    for t in('math','zebra'):
        for r in map(json.loads,open(f'{od}/rows_{n}_{t}.jsonl')): cl[t,r['id']]=cl.get((t,r['id']),0)+(248069 in r['gen_ids'])
Z=[('all',I0),('maths',[k for k in I0 if k[0]=='math']),('ZebraLogic',[k for k in I0 if k[0]=='zebra']),('5-6 houses',[k for k in I0 if k[0]=='zebra' and H[k[1]]>=5]),('original fits 16K',[k for k in I0 if cl[k]==2])]
for n,I in Z:
    v=lambda X,a:np.array([X[a][k] for k in I]);print('##',n,len(I),'| natural by 8,192:',' '.join('%s %.1f'%(a,v(N,a).mean()) for a in AR),'| one deadline:',' '.join('%s %.1f'%(a,v(D,a).mean()) for a in AR))
    for a,b in(('A2F','A2u'),('A2u','HC'),('A2F','HC'),('HCF','HC'),('A2P','A2F')): x=K[n,a,b]=c(v(D,a)-v(D,b));print('    %-4s - %-4s'%(a,b),'deadline',q(x),'| natural',q(c(v(N,a)-v(N,b))),'| change',q(c(v(D,a)-v(D,b)-v(N,a)+v(N,b))))
for a in AR: b=[F[a+z] for z in('','2')];print(a,'forced right %.1f %% (maths %.1f, puzzles %.1f)'%tuple(np.mean([x for z in b for k,x in z.items() if k.startswith(t)]) for t in('','math','zebra')))
fu,uh,fh=K['all','A2F','A2u'],K['all','A2u','HC'],K['all','A2F','HC'];L=[]
if -fu[2]>-2 and uh[1]>-2: L.append('SIMPLE DEADLINE')
if fu[0]>=3 and fu[1]>0 and fh[1]>-2: L.append('FORGETTING CONTRIBUTES')
if fh[2]<0 and uh[2]<0: L.append('HC KEEPS A LEAD')
print('FROZEN',L or 'OPEN')
