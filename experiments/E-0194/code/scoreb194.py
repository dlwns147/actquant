"""scoreb194.py ARM: step 26. E-0194/b/ARM_*.jsonl (634 benchmark items) graded by score169.py, paired by item with the records RSR (HX1017 7 MB, KV3), EE (FP16 state), DBR; item bootstrap 10,000. Same grading as score190r2.py. Run in the container"""
import sys,os,json,subprocess,numpy as np
B='/SSD/actquant_rloop';a=sys.argv[1];od=f'{B}/E-0194/b/results';os.makedirs(od,exist_ok=True);TK=('math','zebra');CAP=16384;S169=f'{B}/E-0169/p3/score169.py';SRC={a:od,'RSR':f'{B}/E-0190/results/s2','EE':f'{B}/E-0187/results','DBR':f'{B}/E-0190/results/s3'}
if not all(os.path.exists(f'{od}/pu_{a}_{t}.jsonl') for t in TK):
    from transformers import AutoTokenizer
    T=AutoTokenizer.from_pretrained(f'{B}/models/q35_4b_w4awqclipstd_bf16');R={}
    for b in range(8):
        PL={x['rid']:len(x['prompt_ids']) for x in json.load(open(f'{B}/E-0191/specs/b{a}_{b:02d}.json'))['rows']};assert os.path.exists(f'{B}/E-0194/b/{a}_{b:02d}.jsonl.info.json')
        for l in open(f'{B}/E-0194/b/{a}_{b:02d}.jsonl'):
            i,e=l.index('"st": ['),l.rindex('"stopped"');r=json.loads(l[:i]+l[e:]);r['n_prompt']=PL[r['rid']];assert r['group'] not in R;R[r['group']]=r
    assert len(R)==634;P=[]
    for t in TK:
        fn=f'{od}/rows_{a}_{t}.jsonl'
        with open(fn,'w') as h:
            for k,r in sorted(R.items()):
                if r['meta']['task']==t: h.write(json.dumps(dict(model='hybrid',bench=t,task=t,arm=a,seed=r['seed'] if 'seed' in r else 0,id=k,idx=r['meta']['idx'],gold=r['meta']['gold'],gen_ids=r['gen'],hit_cap=not r['stopped'],prompt_len=r['n_prompt'],n_tokens=len(r['gen']),n_gen=len(r['gen']),text=T.decode(r['gen'],skip_special_tokens=False)))+'\n')
        P.append(subprocess.Popen([sys.executable,S169,fn,'--task',t,'--out',f'{od}/pu_{a}_{t}.jsonl']))
    assert all(p.wait()==0 for p in P)
sc={}
for x,d in SRC.items():
    for t in TK:
        for u in map(json.loads,open(f'{d}/pu_{x}_{t}.jsonl')): v,c=float(u['value']),float(u['hit_cap']);bad=float(not c and not v and u.get('parsed') is False);sc[x,u['id']]=(100*v,100*c,100*bad,100*max(0.,1-v-c-bad),min(u['n_gen'],CAP),t)
I0=sorted(k for x,k in sc if x==a);assert len(I0)==634;M=('right','cut at cap','unparsed','wrong finished','tokens');rg=np.random.default_rng(0)
for n in('pooled',)+TK:
    I=[k for k in I0 if n in('pooled',sc[a,k][5])];z={x:np.array([sc[x,k][:5] for k in I],float) for x in SRC};J=rg.integers(0,len(I),(10000,len(I)));print('##',n,len(I))
    for x in SRC: print(' ',x,dict(zip(M,z[x].mean(0).round(1).tolist())))
    for x,y in((a,'RSR'),(a,'EE'),('RSR','EE')): d=z[x]-z[y];print('  ',x,'-',y,{m:'%+.1f [%.1f, %.1f]'%(d[:,i].mean(),*np.percentile(d[J][:,:,i].mean(1),[2.5,97.5])) for i,m in enumerate(M)})
    if n!='pooled': lost=[k for k in I if sc['RSR',k][0]>sc[a,k][0]];won=[k for k in I if sc['RSR',k][0]<sc[a,k][0]];print('   lost',len(lost),'of which cut',sum(sc[a,k][1]>0 for k in lost),'wrong finished',sum(sc[a,k][3]>0 for k in lost),'| won',len(won))
