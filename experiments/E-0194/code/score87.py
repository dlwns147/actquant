"""score87.py grade (container, all d87_* in) | read (host): step 87, frozen reading of plan.md; = score85.py for HX (RSR, RSR2), DB7 (DBR, one seed), DB7v (one seed), REF (two), HC (two, d85_forced.json). D85 = right within 8,192 generated tokens under one deadline: texts still thinking at 7,392 = the forced answer (puzzles: score65.one's table reading; maths: score65.forced's box), others = natural result if complete by 8,192, else wrong. grade writes E-0194/b/results/d85_forced.json {arm: {task|id: 0/100}}"""
import sys,os,json,re,glob,subprocess,numpy as np
A=next(p for p in('/data-store1/leesangjun/SSD/SJ/actquant_rloop/','/SSD/actquant_rloop/') if os.path.exists(p+'E-0194/b/results'));od=A+'E-0194/b/results';AR=dict(HX=('RSR','RSR2'),DB7=('DBR',),DB7v=('DB7v',),REF=('REF','REF2'),HC=('HC','HC2'))
if sys.argv[1]=='grade':
    from score194h import box,Tk,IM
    n_=lambda s:re.sub(r'[^a-z0-9]','',str(s).lower());W={};info={}
    for f in sorted(glob.glob(A+'E-0191/specs/d87_*.json')):
        j=os.path.basename(f)[:-5];g_=A+f'E-0194/b/{j}.jsonl'
        if not os.path.exists(g_+'.info.json'): print('NOT IN:',j);continue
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
            W.setdefault((a,t),[]).append(dict(model='hybrid',bench=t,task=t,arm='d87'+a,seed=x['seed'],id=x['group'],idx=m['idx'],gold=m['gold'],gen_ids=z,hit_cap=False,prompt_len=0,n_tokens=len(z),n_gen=len(z),text=Tk.decode(z,skip_special_tokens=False)))
    out={}
    for (a,t),w in W.items():
        fn=f'{od}/rows_d87{a}_{t}.jsonl';open(fn,'w').writelines(json.dumps(x)+'\n' for x in w);subprocess.run([sys.executable,A+'E-0169/p3/score169.py',fn,'--task',t,'--out',f'{od}/pu_d87{a}_{t}.jsonl'],check=True,stdout=subprocess.DEVNULL)
        v={u['id']:100.*(u['value']>0) for u in map(json.loads,open(f'{od}/pu_d87{a}_{t}.jsonl'))};assert len(v)==len(w);out.setdefault(a,{}).update({t+'|'+k:x for k,x in v.items()})
    json.dump(dict(forced=out,info={'|'.join(k):v for k,v in info.items()}),open(od+'/d87_forced.json','w'));print('graded',{a:len(v) for a,v in out.items()});sys.exit()
f=os.path.dirname(os.path.abspath(__file__))+'/score80.py';s=S0=open(f).read();sys.argv=['x','read'];exec(s[s.index('import sys'):s.index("G={a:arm(")].replace('__file__',repr(f)));exec(S0[S0.index('def c(d)'):S0.index('for n,I in(')])
F=json.load(open(od+'/d87_forced.json'));print('forced: number, answers not closed',F['info']);F=F['forced'];F.update({k:v for k,v in json.load(open(od+'/d85_forced.json'))['forced'].items() if k in('HC','HC2')});AR={a:z for a,z in AR.items() if all(n in F for n in z) and (a!='DB7v' or len(F['DB7v'])==224)};[F.pop(n) for n in ('DB7v',) if n in F and len(F[n])<224]
def nat(n):
    o={};dd=dict(RSR=A+'E-0190/results/s2',DBR=A+'E-0190/results/s3').get(n,od)
    for z in('','_e35'):
        for t in('math','zebra'):
            p=f'{od if z else dd}/pu_{n}_{t}{z}.jsonl'
            if os.path.exists(p): o.update({(t,u['id']):(u['value']>0,u['n_gen'],bool(u['hit_cap'])) for u in map(json.loads,open(p))})
    assert len(o)==634,(n,len(o));return o
P={n:nat(n) for z in AR.values() for n in z};I0=sorted(P['HC'])
def one(n,k,T,force):
    j=k[0]+'|'+k[1];g=P[n][k];return F[n][j] if force and j in F[n] else 100.*(g[0] and g[1]<=T and not g[2])
V=lambda ns,I,T=8192,force=False:np.mean([[one(n,k,T,force) for k in I] for n in ns],0)
Z=[('all',I0),('maths',[k for k in I0 if k[0]=='math']),('ZebraLogic',[k for k in I0 if k[0]=='zebra']),('5-6 houses',[k for k in I0 if k[0]=='zebra' and H[k[1]]>=5])];K={}
for n,I in Z:
    print('##',n,len(I),' | '.join('%s nat8K %.1f nat16K %.1f deadline %.1f'%(a,V(z,I).mean(),V(z,I,16384).mean(),V(z,I,force=True).mean()) for a,z in AR.items()))
    for nm,a,b in [w for w in(('HX - DB7 (same seeds)',('RSR',),('DBR',)),('DB7v - HC seed 1',('DB7v',),('HC',)),('HC - HX',AR['HC'],AR['HX']),('HC - REF',AR['HC'],AR.get('REF',())),('HX - REF',AR['HX'],AR.get('REF',()))) if w[1] and w[2] and all(n in F for n in w[1]+w[2])]:
        d1=V(a,I,force=True)-V(b,I,force=True);d0=V(a,I)-V(b,I);K[n,nm]=(c(d1),c(d0),c(d1-d0));print('    %-22s deadline %s | natural 8K %s | change %s | natural 16K %s'%(nm,*map(q,K[n,nm]),q(c(V(a,I,16384)-V(b,I,16384)))))
a,b='RSR','DBR'
for t in('math','zebra','2-4 houses','5-6 houses'):
    I=[k for k in I0 if (k[0]==t if t in('math','zebra') else k[0]=='zebra' and (H[k[1]]>=5)==(t[0]=='5'))];f=lambda n,k:k[0]+'|'+k[1] in F[n]
    for nm,p,r in(('DB7 forced only',0,1),('both forced',1,1),('HX forced only',1,0),('neither',0,0)):
        B=[k for k in I if f(a,k)==p and f(b,k)==r];print('   split',t,nm,len(B),'| right HX / DB7: natural 8K %d / %d, natural 16K %d / %d, deadline %d / %d'%tuple(sum(one(n,k,T,z)>0 for k in B) for T,z in((8192,False),(16384,False),(8192,True)) for n in(a,b)))
for n in F: print(n,'forced',len(F[n]),'right %.1f %%'%np.mean(list(F[n].values())))
x,_,h=K['all','HX - DB7 (same seeds)'];print('FROZEN','STOPPING IS THE LEAD' if x[2]<3 and h[2]<0 else 'MORE THAN STOPPING' if x[0]>=3 and x[1]>0 else 'OPEN')
