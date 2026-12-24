"""score29.py: steps 28 to 30. Grades every complete arm (D22: all 634 items; PA PG PP EA EG: 288 items, exact state) with score169.py as scoreb194.py does, sorts puzzle failures with the lenient reader of read26b.py, pairs by item with EE (FP16 state), RSR (HX1017 7 MB), DBR (DB7 7 MB), HF; item bootstrap 10,000"""
import sys,os,json,subprocess,re,numpy as np
B='/SSD/actquant_rloop';od=f'{B}/E-0194/b/results';TK=('math','zebra');S169=f'{B}/E-0169/p3/score169.py';n_=lambda s:re.sub(r'[^a-z0-9]','',str(s).lower());T=None;PR=[]
AR={'D22':[(f'bD22_{k:02d}',f'D22_{k:02d}') for k in range(8)],**{a:[(f'p29_{a}_{x}',)*2 for x in(('z0','z1') if a=='PP' else('m','z0','z1'))] for a in('PA','PG','PP','EA','EG')},**{a:[(f'p32_{a}_{x}',)*2 for x in(('z0','z1') if a=='EB' else('m','z0','z1'))] for a in('ET','PT','EB')},'K2':[(f'p37_K2_{x}',)*2 for x in('m','z0','z1')],**{a:[(f'p45_{a}_{x}',)*2 for x in('m','z0','z1')] for a in('LMa0','KZ','KX')},**{a:[(f'b{a}_{k:02d}',f'{a}_{k:02d}') for k in range(8)] for a in('C9u','HC','D9u','HPT','HET','DB7u','DB7v','F0','F1','F1u','DBX','HC2','RSR2','DBX2','F3','F3m','F3p','F3u','A2u')}};done=[]
for a,F in AR.items():
    if not all(os.path.exists(f'{B}/E-0194/b/{o}.jsonl.info.json') for _,o in F): continue
    done.append(a);tk=('zebra',) if a in('PP','EB') else TK
    if all(os.path.exists(f'{od}/pu_{a}_{t}.jsonl') for t in tk): continue
    if T is None: from transformers import AutoTokenizer;T=AutoTokenizer.from_pretrained(f'{B}/models/q35_4b_w4awqclipstd_bf16')
    R={}
    for s,o in F:
        PL={x['rid']:len(x['prompt_ids']) for x in json.load(open(f'{B}/E-0191/specs/{s}.json'))['rows']};c=0
        for l in open(f'{B}/E-0194/b/{o}.jsonl'): i,e=l.index('"st": ['),l.rindex('"stopped"');r=json.loads(l[:i]+l[e:]);r['n_prompt']=PL[r['rid']];assert r['group'] not in R;R[r['group']]=r;c+=1
        assert c==len(PL),(o,c,len(PL))
    for t in tk:
        fn=f'{od}/rows_{a}_{t}.jsonl'
        with open(fn,'w') as h:
            for k,r in sorted(R.items()):
                if r['meta']['task']==t: h.write(json.dumps(dict(model='hybrid',bench=t,task=t,arm=a,seed=r.get('seed',0),id=k,idx=r['meta']['idx'],gold=r['meta']['gold'],gen_ids=r['gen'],hit_cap=not r['stopped'],prompt_len=r['n_prompt'],n_tokens=len(r['gen']),n_gen=len(r['gen']),text=T.decode(r['gen'],skip_special_tokens=False)))+'\n')
        PR.append(subprocess.Popen([sys.executable,S169,fn,'--task',t,'--out',f'{od}/pu_{a}_{t}.jsonl']))
assert all(p.wait()==0 for p in PR)
def lenient(t,g):
    a=t.split('</think>')[-1] if '</think>' in t else ''
    for m in reversed(list(re.finditer(r'"solution"\s*:\s*',a))):
        try: o,_=json.JSONDecoder().raw_decode(a[m.end():])
        except Exception: continue
        try: return all(n_({n_(k):v for k,v in o[f'House {r[0]}'].items()}.get(n_(c),''))==n_(v) for r in g['rows'] for c,v in zip(g['header'][1:],r[1:]))
        except Exception: return False
    return None
SRC={**{a:od for a in done+['HF']},'EE':f'{B}/E-0187/results','RSR':f'{B}/E-0190/results/s2','DBR':None};ls=[x for x in open(f'{B}/work/rloop/experiments/E-0194/code/scoreb194.py') if x.startswith('import sys')][0]+'';m=re.search(r"'DBR':f'\{B\}/([^']+)'",open(f'{B}/work/rloop/experiments/E-0194/code/scoreb194.py').read());SRC['DBR']=f'{B}/{m[1]}'
sc={};M=('right','right lenient','cut','no answer, in thinking','format broken','other wrong','tokens')
for a,d in SRC.items():
    for t in TK:
        if not os.path.exists(f'{d}/pu_{a}_{t}.jsonl'): continue
        U={u['id']:u for u in map(json.loads,open(f'{d}/pu_{a}_{t}.jsonl'))};W={}
        if os.path.exists(f'{d}/rows_{a}_{t}.jsonl'): W={w['id']:w for w in map(json.loads,open(f'{d}/rows_{a}_{t}.jsonl'))}
        for k,u in U.items():
            s,c=u['value']>0,bool(u['hit_cap']);w=W.get(k);x=lenient(w['text'],w['gold']) if w and t=='zebra' and not s and not c else None;nt=bool(w) and not s and not c and '</think>' not in w['text'];fb=bool(x)
            sc[a,k]=(100*s,100*(s or fb),100*(c and not s),100*nt,100*fb,100*(not(s or c or nt or fb)),min(u['n_gen'],16384),t)
rg=np.random.default_rng(0)
for t in TK:
    for grp in([a for a in('D22','C9u','HC','D9u','HPT','HET','DB7u','DB7v','F0','F1','F1u','DBX','HC2','RSR2','DBX2','F3','F3m','F3p','F3u') if a in done],[a for a in('PA','PG','PP','EA','EG') if a in done],[a for a in('ET','PT','EB','K2','LMa0','KZ','KX') if a in done]):
        grp=[a for a in grp if a in done and any(x==a and v[7]==t for (x,_),v in sc.items())]
        if not grp: continue
        I=sorted(set.intersection(*[{k for (x,k),v in sc.items() if x==a and v[7]==t} for a in grp]));z={a:np.array([sc[a,k][:7] for k in I],float) for a in grp+['EE','RSR','DBR','HF']};J=rg.integers(0,len(I),(10000,len(I)));print('##',t,len(I))
        for a in z: print(f'  {a:4}',dict(zip(M,z[a].mean(0).round(1).tolist())))
        ps=[('DB7u','HC'),('DB7v','HC'),('DBX','HC'),('DBX','DB7v'),('DBX','D22'),('DBX','RSR'),('HC2','RSR2'),('HC2','HC'),('RSR2','RSR'),('DBX2','HC2'),('DBX2','DBX'),('DB7v','DB7u'),('DB7u','DBR'),('F0','RSR'),('F0','DBR'),('F3','RSR'),('F3','F1'),('F3','F3p'),('F3m','F1'),('F3p','F1'),('F1','RSR'),('F1','DBR'),('F1u','HC'),('F1u','DB7u'),('D22','DBR'),('D22','RSR'),('D22','EE'),('C9u','RSR'),('HC','RSR'),('C9u','HC'),('C9u','D9u'),('D9u','RSR'),('C9u','EE'),('HC','EE'),('HPT','HC'),('HET','HC'),('HET','HPT'),('KZ','LMa0'),('KX','LMa0'),('KX','KZ'),('KZ','EE'),('LMa0','EE'),('KX','EE'),('K2','EE'),('K2','PT'),('ET','EE'),('PT','EE'),('EB','EE'),('ET','EB'),('PT','ET'),('PA','EE'),('PG','EE'),('PP','EE'),('EA','EE'),('EG','EE'),('PG','PA'),('PP','PA'),('EG','EA'),('EA','PA'),('EG','PG')]
        for a,b in ps:
            if a in z and b in z: d=z[a]-z[b];print(f'   {a} - {b}',{n:'%+.1f [%.1f, %.1f]'%(d[:,i].mean(),*np.percentile(d[J][:,:,i].mean(1),[2.5,97.5])) for i,n in enumerate(M)})
