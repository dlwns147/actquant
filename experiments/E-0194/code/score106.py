"""score106.py grade ARM... (container) | check (container) | read (host): step 106, frozen reading. ARM = ST KO JS JP PO JA KF.
grade: natural texts with the end rule by final194.grade (step 80's) -> b/results/pu_d6ARM_*; forced answers of d106_ARM_* by score98.py's block -> d106_forced.json. An arm is graded only when all its parts are in
check: the natural grader on step 80's own arm HC must give its recorded grades again (written under the name d6chk)
read: right by 8,192 generated tokens, answer included, natural and with the enforced end at 7,392 (forced answer for texts still thinking there); paired by item, 10,000 bootstrap draws; by task and puzzle size. HC (HX1017 + compensation, KV 3 bit) and EE (exact state, KV 3 bit) = references on record, over the cap"""
import sys,os,json,re,glob,subprocess,numpy as np
A=next(p for p in('/data-store1/leesangjun/SSD/SJ/actquant_rloop/','/SSD/actquant_rloop/') if os.path.exists(p+'E-0194/b/results'));od=A+'E-0194/b/results/';TK=('math','zebra');ORD=('ST','SP','KO','JS','JP','PO','JA','KF');cmd=sys.argv[1]
if cmd=='check':
    from final194 import grade
    grade('d6chk',[f'HC_{k:02d}' for k in range(8)],['e35_HC'],True,634);o=[{},{}]
    for z,n in enumerate(('d6chk','HC')):
        for s in('','_e35'):
            for t in TK:
                f=od+f'pu_{n}_{t}{s}.jsonl'
                if os.path.exists(f): o[z].update({(t,u['id']):(u['value']>0,u['n_gen'],bool(u['hit_cap'])) for u in map(json.loads,open(f))})
    d=sum(o[0][k]!=o[1][k] for k in o[1]);print('HC graded again: items',len(o[0]),len(o[1]),'different',d,'PASS' if d==0 and len(o[0])==634 else 'FAIL');sys.exit(d>0)
if cmd=='grade':
    from final194 import grade
    from score194h import box,Tk,IM
    fn=od+'d106_forced.json';out=json.load(open(fn)) if os.path.exists(fn) else dict(forced={},info={})
    for a in sys.argv[2:]:
        assert a in ORD;sp=sorted(glob.glob(A+f'E-0191/specs/d106_{a}_*.json'));need=[f'd6{a}_{k:02d}' for k in range(8)]+[os.path.basename(f)[:-5] for f in sp]+([f'e35_d6{a}'] if os.path.exists(A+f'E-0191/specs/e35_d6{a}.json') else []);miss=[n for n in need if not os.path.exists(A+f'E-0194/b/{n}.jsonl.info.json')]
        if miss or not sp: print('ARM NOT COMPLETE:',a,miss,'' if sp else 'no forced specs');continue
        grade('d6'+a,[f'd6{a}_{k:02d}' for k in range(8)],[f'e35_d6{a}'] if f'e35_d6{a}' in need else [],True,634);W={};I={t:[0,0] for t in TK};F={}
        for f in sp:
            j=os.path.basename(f)[:-5];S={x['rid']:x for x in json.load(open(f))['rows']};G={}
            for l in open(A+f'E-0194/b/{j}.jsonl'): i,e=l.index('"st": ['),l.rindex('"stopped"');r=json.loads(l[:i]+l[e:]);G[r['rid']]=r
            assert set(G)==set(S),(j,len(G),len(S))
            for k,x in S.items():
                m=x['meta'];t=m['task'];g=G[k]['gen'];assert g[:x['t_b']]==x['hist'],k;I[t][0]+=1
                if t=='zebra':
                    s=Tk.decode(g[m['t0']:],skip_special_tokens=True);s=s[s.index('{'):] if '{' in s else ''
                    try: o,_=json.JSONDecoder().raw_decode(s)
                    except Exception: o=None
                    I[t][1]+=o is None;z=Tk.encode('</think>\n\n'+(json.dumps(o) if o else s),add_special_tokens=False)
                else: b,ok=box(Tk.decode(g[x['t_b']:],skip_special_tokens=True));I[t][1]+=not ok;z=Tk.encode('</think>\n\n$$\n\\boxed{'+b+'}\n$$',add_special_tokens=False)+[IM]
                W.setdefault(t,[]).append(dict(model='hybrid',bench=t,task=t,arm='d106'+a,seed=x['seed'],id=x['group'],idx=m['idx'],gold=m['gold'],gen_ids=z,hit_cap=False,prompt_len=0,n_tokens=len(z),n_gen=len(z),text=Tk.decode(z,skip_special_tokens=False)))
        for t,w in W.items():
            f=od+f'rows_d106{a}_{t}.jsonl';open(f,'w').writelines(json.dumps(x)+'\n' for x in w);subprocess.run([sys.executable,A+'E-0169/p3/score169.py',f,'--task',t,'--out',od+f'pu_d106{a}_{t}.jsonl'],check=True,stdout=subprocess.DEVNULL);v={u['id']:100.*(u['value']>0) for u in map(json.loads,open(od+f'pu_d106{a}_{t}.jsonl'))};assert len(v)==len(w);F.update({t+'|'+k:x for k,x in v.items()})
        out['forced'][a]=F;out['info'][a]=I;print(a,'forced',len(F),'right %.1f %%'%np.mean(list(F.values())),'number, answers not closed',I)
    json.dump(out,open(fn,'w'));sys.exit()
assert cmd=='read',__doc__
def nat(n,d=od):
    o={}
    for s in('','_e35'):
        for t in TK:
            f=(od if s else d)+f'pu_{n}_{t}{s}.jsonl'
            if os.path.exists(f): o.update({(t,u['id']):(u['value']>0,u['n_gen'],bool(u['hit_cap'])) for u in map(json.loads,open(f))})
    assert len(o)==634,(n,len(o));return o
D=json.load(open(od+'d106_forced.json')) if os.path.exists(od+'d106_forced.json') else dict(forced={},info={});F=D['forced'];N=[a for a in ORD if a in F];P={a:nat('d6'+a) for a in N};P['HC']=nat('HC');P['EE']=nat('EE',A+'E-0187/results/');F['HC']=json.load(open(od+'d85_forced.json'))['forced']['HC'];F['EE']=json.load(open(od+'d91_forced.json'))['forced']['E'];N+=['HC','EE'];I0=sorted(P['HC']);assert all(set(P[a])==set(I0) for a in N);H={r['id']:len(r['gold']['rows']) for r in map(json.loads,open(A+'E-0187/results/rows_EE_zebra.jsonl'))}
one=lambda n,k,f:F[n][k[0]+'|'+k[1]] if f and k[0]+'|'+k[1] in F[n] else 100.*(P[n][k][0] and P[n][k][1]<=8192 and not P[n][k][2]);rg=np.random.default_rng(0);R={}
def c(d): j=rg.integers(0,len(d),(10000,len(d)));return d.mean(),*np.percentile(d[j].mean(1),(2.5,97.5))
q=lambda t:'%+.1f [%.1f, %.1f]'%t
for a in N[:-2]:
    z=[np.load(f) for f in sorted(glob.glob(A+f'E-0194/b/d6{a}_0?.jsonl.d106.npz'))];cat=lambda k:np.concatenate([x[k] for x in z]);la,st=cat('last'),cat('state');print(a,f'rows {len(la)}, largest ledger {cat("maxb").max()} of M {cat("M").min()}; texts whose state was converted {(st>0).sum()}, with KV layers narrowed {sum(len(set(x["lay"][:,0])) for x in z)}; forced',D['info'][a])
PR=[('KO','SP'),('JS','SP'),('SP','ST'),('KO','ST'),('JS','ST'),('JS','KO'),('PO','ST'),('JP','PO'),('JS','JP'),('JA','KO'),('JA','JS'),('JS','KF'),('HC','KO'),('EE','JS')]
for nm,I in(('all',I0),('maths',[k for k in I0 if k[0]=='math']),('puzzles',[k for k in I0 if k[0]=='zebra']),('2-4 houses',[k for k in I0 if k[0]=='zebra' and H[k[1]]<5]),('5-6 houses',[k for k in I0 if k[0]=='zebra' and H[k[1]]>=5])):
    v={(n,f):np.array([one(n,k,f) for k in I]) for n in N for f in(0,1)};print('##',nm,len(I),'right by 8,192, natural / enforced end:',' | '.join('%s %.1f / %.1f'%(n,v[n,0].mean(),v[n,1].mean()) for n in N),'| complete by 8,192',{n:round(100*float(np.mean([P[n][k][1]<=8192 and not P[n][k][2] for k in I])),1) for n in N})
    for a,b in PR:
        if a in N and b in N: R[nm,a,b]=[c(v[a,f]-v[b,f]) for f in(0,1)];print('   %s - %s natural %s | enforced %s'%(a,b,*map(q,R[nm,a,b])))
g=lambda a,b:R.get(('all',a,b));w=[a for a in('KO','JS') if g(a,'ST') and all(x[1]>0 for x in g(a,'ST'))]
if g('KO','ST') and g('JS','ST'): print('FROZEN: DYNAMIC BEATS STATIC:',', '.join(w) if w else 'not shown on both endings')
if g('JS','KO'): x=g('JS','KO')[1];print('FROZEN, enforced end:','JOINT BEATS KV ONLY' if x[1]>0 else 'NO GAIN FROM THE STATE' if x[2]<1.5 else 'OPEN')
