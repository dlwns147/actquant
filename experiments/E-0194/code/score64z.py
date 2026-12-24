"""score64z.py: step 64z, ZebraLogic texts still thinking at 14,336 cached tokens: right when left alone / forced to close there and answer up to the cap / answer itself cut. score169.py; per arm and seed, then the three arms on both seeds"""
import json,os,subprocess,sys,numpy as np
from transformers import AutoTokenizer
from final194 import B,od,get,J
T=AutoTokenizer.from_pretrained(f'{B}/models/q35_4b_w4awqclipstd_bf16');N={};H={}
for n,a in(('A2u','A2u'),('A2u2','A2u2'),('SW','F1u'),('SW2','F1u2'),('HC','HC'),('HC2','HC2')):
    f=f'{B}/E-0194/b/hy_{a}.jsonl'
    if not os.path.exists(f+'.info.json'): print(n,'not there');continue
    S={x['group']:x for x in json.load(open(f'{B}/E-0191/specs/hy_{a}.json'))['rows']};w=[];L=[]
    for r in J(f):
        x=S[r['group']];t=x['t_b'];g=r['gen'];assert g[:t]==x['hist'];m=x['meta'];L.append(len(g)-t)
        w.append(dict(model='hybrid',bench='zebra',task='zebra',arm='hy'+a,seed=x['seed'],id=r['group'],idx=m['idx'],gold=m['gold'],gen_ids=g,hit_cap=not r['stopped'],prompt_len=0,n_tokens=len(g),n_gen=len(g),text=T.decode(g,skip_special_tokens=False)))
    assert len(w)==len(S);fn=f'{od}/rows_hy{a}_zebra.jsonl';open(fn,'w').writelines(json.dumps(x)+'\n' for x in w);subprocess.run([sys.executable,f'{B}/E-0169/p3/score169.py',fn,'--task','zebra','--out',f'{od}/pu_hy{a}_zebra.jsonl'],check=True,stdout=subprocess.DEVNULL)
    v={u['id']:(100.*(u['value']>0),100.*bool(u['hit_cap'])) for u in J(f'{od}/pu_hy{a}_zebra.jsonl')};U={k:u[0] for k,u in get(n).items() if u[3]=='zebra'};s=np.mean([x[0] for x in v.values()])
    print(n,'forced',len(v),'right %.0f %% (left alone %s), answer cut %.0f %%, answer length median %d'%(s,'%.0f %%'%np.mean([U[k] for k in v]) if len(U)==546 else 'not graded',np.mean([x[1] for x in v.values()]),np.median(L)),'SOLVED, NOT ENDED' if s>=50 else 'STILL SOLVING' if s<=25 else 'between')
    if len(U)==546: N[n]=U;H[n]={k:v[k][0] if k in v else U[k] for k in U};print('   all 546: natural %.1f forced %.1f'%(np.mean(list(U.values())),np.mean(list(H[n].values()))))
