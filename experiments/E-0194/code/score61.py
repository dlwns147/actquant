"""score61.py ARM THINK x [EXTRA...] (= score59b.py, rows of the real switch ansW_0..7): step 61. THINK's benchmark rows whose text closes are replaced by ansK_{SPEC_ARM}b_{0..3}.jsonl (same thinking, answered by another codec); cut ones keep their row; graded by score169.py; paired by item with the arms of score35.py (end rule), item bootstrap; whole 634 and without the 112 puzzles of step 43"""
import json,os,subprocess,sys,numpy as np
from transformers import AutoTokenizer
A,TH,SA=sys.argv[1:4];B='/SSD/actquant_rloop';od=f'{B}/E-0194/b/results';J=lambda f:map(json.loads,open(f));T=AutoTokenizer.from_pretrained(f'{B}/models/q35_4b_w4awqclipstd_bf16');R={}
for i in range(8):
    f=f'{B}/E-0194/b/ansW_{i}.jsonl';assert os.path.exists(f+'.info.json'),f;R.update({r['group']:r for r in J(f)})
n=0
for t in('math','zebra'):
    with open(f'{od}/rows_{A}_{t}.jsonl','w') as h:
        for w in J(f'{od}/rows_{TH}_{t}.jsonl'):
            if w['id'] in R: r=R[w['id']];g=r['gen'];n+=1;w=dict(w,gen_ids=g,hit_cap=not r['stopped'],n_tokens=len(g),n_gen=len(g),text=T.decode(g,skip_special_tokens=False))
            else: assert w['hit_cap'],w['id']
            h.write(json.dumps(w)+'\n')
    subprocess.run([sys.executable,f'{B}/E-0169/p3/score169.py',f'{od}/rows_{A}_{t}.jsonl','--task',t,'--out',f'{od}/pu_{A}_{t}.jsonl'],check=True,stdout=subprocess.DEVNULL)
assert n==len(R)==590;print('replaced',n)
def get(a):
    d={'RSR':f'{B}/E-0190/results/s2'}.get(a,od);U={}
    for s in('','_e35'):
        for t in('math','zebra'):
            f=f'{od if s else d}/pu_{a}_{t}{s}.jsonl'
            if a==A and s: continue
            if os.path.exists(f): U.update({u['id']:(100.*(u['value']>0),100.*bool(u['hit_cap']),100.*(u['value']<=0 and not u['hit_cap']),t) for u in J(f)})
    return U
V={a:get(a) for a in(A,TH,'RSR','RSR2','HC','HC2','DB7v',*sys.argv[4:])};ex={r['group'] for i in(0,1) for r in json.load(open(f'{B}/E-0191/specs/ansF1_{i}.json'))['rows']};rg=np.random.default_rng(0);assert all(len(v)==634 for v in V.values()),{a:len(v) for a,v in V.items()}
for nm,c in(('all 634',lambda k:1),('math',lambda k:V[A][k][3]=='math'),('zebra',lambda k:V[A][k][3]=='zebra'),('without the 112',lambda k:k not in ex),('the 112',lambda k:k in ex)):
    K=[k for k in sorted(V[A]) if c(k)];M={a:np.array([V[a][k][:3] for k in K]) for a in V};M['HX two seeds']=(M['RSR']+M['RSR2'])/2;M['HC two seeds']=(M['HC']+M['HC2'])/2;j=rg.integers(0,len(K),(10000,len(K)));print('##',nm,len(K),{a:dict(zip(('right','cut','finished wrong'),x.mean(0).round(1).tolist())) for a,x in M.items()})
    for b in(TH,'RSR','HX two seeds','HC','HC two seeds','DB7v',*sys.argv[4:]): d=(M[A]-M[b])[:,0];print('   ',A,'-',b,'%+.1f [%.1f, %.1f]'%(d.mean(),*np.percentile(d[j].mean(1),(2.5,97.5))))
