"""score64.py: step 64, 88 maths items. natural = graded as before (end rule, switch); forced = the opened box at 14,336 cached tokens for texts still thinking there. First balanced box (score194h.box), score169.py; item bootstrap"""
import json,os,subprocess,sys,numpy as np
from score194h import box,Tk,IM
from final194 import B,od,get,J
def forced(a):
    f=f'{B}/E-0194/b/hz_{a}.jsonl'
    if not os.path.exists(f+'.info.json'): return None
    S={x['group']:x for x in json.load(open(f'{B}/E-0191/specs/hz_{a}.json'))['rows']};w=[];nb=0
    for r in J(f):
        x=S[r['group']];t=x['t_b'];assert r['gen'][:t]==x['hist'];b,ok=box(Tk.decode(r['gen'][t:],skip_special_tokens=True));nb+=not ok;m=x['meta'];g=Tk.encode('</think>\n\n$$\n\\boxed{'+b+'}\n$$',add_special_tokens=False)+[IM]
        w.append(dict(model='hybrid',bench='math',task='math',arm='hz'+a,seed=x['seed'],id=r['group'],idx=m['idx'],gold=m['gold'],gen_ids=g,hit_cap=False,prompt_len=0,n_tokens=len(g),n_gen=len(g),text=''))
    assert len(w)==len(S);fn=f'{od}/rows_hz{a}_math.jsonl';open(fn,'w').writelines(json.dumps(x)+'\n' for x in w);subprocess.run([sys.executable,f'{B}/E-0169/p3/score169.py',fn,'--task','math','--out',f'{od}/pu_hz{a}_math.jsonl'],check=True,stdout=subprocess.DEVNULL)
    v={u['id']:100.*(u['value']>0) for u in J(f'{od}/pu_hz{a}_math.jsonl')};print(a,'forced',len(v),'right',int(sum(v.values())/100),'boxes not closed',nb);return v
N={};H={}
for n,a in(('A2u','A2u'),('A2u2','A2u2'),('SW','F1u'),('SW2','F1u2'),('HC','HC'),('HC2','HC2')):
    v=forced(a)
    if v is None: print(n,'not there');continue
    U={k:u[0] for k,u in get(n).items() if u[3]=='math'}
    if len(U)!=88: print(n,'natural not graded');U={}
    if U: N[n]=U;H[n]={k:v.get(k,U[k]) for k in U};print(n,'natural %.1f forced %.1f; forced texts: right naturally %d of %d'%(np.mean(list(U.values())),np.mean(list(H[n].values())),sum(U[k]>0 for k in v),len(v)))
I=sorted(N['A2u']);j=np.random.default_rng(0).integers(0,88,(10000,88));ci=lambda d:'%+.1f [%.1f, %.1f]'%(d.mean(),*np.percentile(d[j].mean(1),(2.5,97.5)));m=lambda T,A:np.mean([[T[a][k] for k in I] for a in A],0)
for A,Bb in((('A2u',),('SW',)),(('A2u',),('HC',)),(('SW',),('HC',)),(('SW','SW2'),('HC','HC2')),(('A2u','A2u2'),('SW','SW2')),(('A2u','A2u2'),('HC','HC2'))):
    if all(a in N for a in A+Bb): x=m(N,A)-m(N,Bb);y=m(H,A)-m(H,Bb);print('+'.join(A),'-','+'.join(Bb),'natural',ci(x),'| forced at 14,336',ci(y),'| change',ci(y-x))
