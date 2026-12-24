"""score64m.py: step 64m, 200 never-used maths under one stop at 14,336 cached tokens. natural = final194 'fzHX','fzHC','fzSW' (graded by score62.py, run first); forced = b/hm_{HX,HC,F1u}.jsonl, first balanced box, score169.py; item bootstrap"""
import json,os,subprocess,sys,numpy as np
from score194h import box,Tk,IM
from final194 import B,od,get,J
def forced(a):
    f=f'{B}/E-0194/b/hm_{a}.jsonl';assert os.path.exists(f+'.info.json'),f
    S={x['group']:x for x in json.load(open(f'{B}/E-0191/specs/hm_{a}.json'))['rows']};w=[];nb=0
    for r in J(f):
        x=S[r['group']];t=x['t_b'];assert r['gen'][:t]==x['hist'];b,ok=box(Tk.decode(r['gen'][t:],skip_special_tokens=True));nb+=not ok;m=x['meta'];g=Tk.encode('</think>\n\n$$\n\\boxed{'+b+'}\n$$',add_special_tokens=False)+[IM]
        w.append(dict(model='hybrid',bench='math',task='math',arm='hm'+a,seed=x['seed'],id=r['group'],idx=m['idx'],gold=m['gold'],gen_ids=g,hit_cap=False,prompt_len=0,n_tokens=len(g),n_gen=len(g),text=''))
    assert len(w)==len(S);fn=f'{od}/rows_hm{a}_math.jsonl';open(fn,'w').writelines(json.dumps(x)+'\n' for x in w);subprocess.run([sys.executable,f'{B}/E-0169/p3/score169.py',fn,'--task','math','--out',f'{od}/pu_hm{a}_math.jsonl'],check=True,stdout=subprocess.DEVNULL)
    v={u['id']:100.*(u['value']>0) for u in J(f'{od}/pu_hm{a}_math.jsonl')};assert len(v)==len(S);print(a,'forced',len(v),'right',int(sum(v.values())/100),'boxes not closed',nb);return v
N={};H={}
for n,a in(('fzSW','F1u'),('fzHX','HX'),('fzHC','HC')):
    v=forced(a);U={k:u[0] for k,u in get(n).items() if u[3]=='math'};assert len(U)==200 and set(v)<=set(U),(n,len(U),len(set(v)-set(U)))
    N[n]=U;H[n]={k:v.get(k,U[k]) for k in U};print(n,'natural %.1f forced %.1f; forced texts right naturally %d of %d'%(np.mean(list(U.values())),np.mean(list(H[n].values())),sum(U[k]>0 for k in v),len(v)))
I=sorted(N['fzSW']);assert all(sorted(N[a])==I for a in N);j=np.random.default_rng(0).integers(0,200,(10000,200));ci=lambda d:'%+.1f [%.1f, %.1f]'%(d.mean(),*np.percentile(d[j].mean(1),(2.5,97.5)));m=lambda T,a:np.array([T[a][k] for k in I])
for a,b in(('fzSW','fzHX'),('fzSW','fzHC'),('fzHC','fzHX')):
    x=m(N,a)-m(N,b);y=m(H,a)-m(H,b);l,h=np.percentile(y[j].mean(1),(2.5,97.5));print(a,'-',b,'natural',ci(x),'| forced',ci(y),'| change',ci(y-x),'|','THE STATE PLAN STILL MATTERS WITH A STOP' if l>0 or h<0 else 'NO DIFFERENCE SHOWN')
