"""score64y.py: step 64y. Table opened at 14,336 cached tokens (or at the text's own </think>: control HCc). A table is closed if its JSON object parses; graded by score169.py on </think> + the object; cells right counted. Per arm; 546 natural against forced; contrasts on two seeds"""
import json,re,os,subprocess,sys,numpy as np
from transformers import AutoTokenizer
from final194 import B,od,get,J
T=AutoTokenizer.from_pretrained(f'{B}/models/q35_4b_w4awqclipstd_bf16');n_=lambda s:re.sub(r'[^a-z0-9]','',str(s).lower());N={};H={}
def one(a):
    f=f'{B}/E-0194/b/hw_{a}.jsonl';assert os.path.exists(f+'.info.json'),a
    S={x['group']:x for x in json.load(open(f'{B}/E-0191/specs/hw_{a}.json'))['rows']};w=[];op=0;ce=[]
    for r in J(f):
        x=S[r['group']];m=x['meta'];g=r['gen'];assert g[:x['t_b']]==x['hist'];s=T.decode(g[m['t0']:],skip_special_tokens=True);s=s[s.index('{'):] if '{' in s else ''
        try: o,_=json.JSONDecoder().raw_decode(s)
        except Exception: o=None
        op+=o is None;G=m['gold']
        if o:
            try: q=o['solution'];ce.append(np.mean([n_({n_(k):v for k,v in q.get('House '+R[0],{}).items()}.get(n_(c),''))==n_(v) for R in G['rows'] for c,v in zip(G['header'][1:],R[1:])]))
            except Exception: ce.append(0.)
        t='</think>\n\n'+(json.dumps(o) if o else s);z=T.encode(t,add_special_tokens=False);w.append(dict(model='hybrid',bench='zebra',task='zebra',arm='hw'+a,seed=x['seed'],id=r['group'],idx=m['idx'],gold=G,gen_ids=z,hit_cap=False,prompt_len=0,n_tokens=len(z),n_gen=len(z),text=t))
    assert len(w)==len(S);fn=f'{od}/rows_hw{a}_zebra.jsonl';open(fn,'w').writelines(json.dumps(x)+'\n' for x in w);subprocess.run([sys.executable,f'{B}/E-0169/p3/score169.py',fn,'--task','zebra','--out',f'{od}/pu_hw{a}_zebra.jsonl'],check=True,stdout=subprocess.DEVNULL)
    return {u['id']:100.*(u['value']>0) for u in J(f'{od}/pu_hw{a}_zebra.jsonl')},op,100*np.mean(ce) if ce else 0
v,op,ce=one('HCc');print('CONTROL 1',len(v),'right %.0f %%, tables open %d, cells right %.0f %%'%(np.mean(list(v.values())),op,ce))
for n,a in(('A2u','A2u'),('A2u2','A2u2'),('SW','F1u'),('SW2','F1u2'),('HC','HC'),('HC2','HC2')):
    v,op,ce=one(a);U={k:u[0] for k,u in get(n).items() if u[3]=='zebra'};assert len(U)==546;c=[k for k in v if U[k]>0];N[n]=U;H[n]={k:v.get(k,U[k]) for k in U}
    print('%-4s eligible %d right %.0f %% (alone %.0f %%), tables open %d, cells right %.0f %%; CONTROL 2: of %d right alone %d right here | all 546 natural %.1f forced %.1f'%(n,len(v),np.mean(list(v.values())),np.mean([U[k] for k in v]),op,ce,len(c),sum(v[k]>0 for k in c),np.mean(list(U.values())),np.mean(list(H[n].values()))))
I=sorted(N['SW']);j=np.random.default_rng(0).integers(0,546,(10000,546));m=lambda Q,A:np.mean([[Q[a][k] for k in I] for a in A],0);ci=lambda d:'%+.2f [%.2f, %.2f]'%(d.mean(),*np.percentile(d[j].mean(1),(2.5,97.5)))
for a,b in(('A2u','SW'),('SW','HC'),('A2u','HC')): A=(a,a+'2');Z=(b,b+'2');x=m(N,A)-m(N,Z);y=m(H,A)-m(H,Z);print(a,'-',b,'two seeds natural',ci(x),'forced table',ci(y),'change',ci(y-x))
