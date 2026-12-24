"""score65.py: step 65. IN HAND at N generated tokens = forced answer right, or natural answer right for texts closed before N (final194 fzHC / fzSW). one() = score64y.py's, forced() = score64m.py's, unchanged"""
import json,re,os,subprocess,sys,numpy as np
from transformers import AutoTokenizer
from score194h import box,Tk,IM
from final194 import B,od,get,J
T=AutoTokenizer.from_pretrained(f'{B}/models/q35_4b_w4awqclipstd_bf16');n_=lambda s:re.sub(r'[^a-z0-9]','',str(s).lower())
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
def forced(a):
    f=f'{B}/E-0194/b/hm_{a}.jsonl';assert os.path.exists(f+'.info.json'),f
    S={x['group']:x for x in json.load(open(f'{B}/E-0191/specs/hm_{a}.json'))['rows']};w=[];nb=0
    for r in J(f):
        x=S[r['group']];t=x['t_b'];assert r['gen'][:t]==x['hist'];b,ok=box(Tk.decode(r['gen'][t:],skip_special_tokens=True));nb+=not ok;m=x['meta'];g=Tk.encode('</think>\n\n$$\n\\boxed{'+b+'}\n$$',add_special_tokens=False)+[IM]
        w.append(dict(model='hybrid',bench='math',task='math',arm='hm'+a,seed=x['seed'],id=r['group'],idx=m['idx'],gold=m['gold'],gen_ids=g,hit_cap=False,prompt_len=0,n_tokens=len(g),n_gen=len(g),text=''))
    assert len(w)==len(S);fn=f'{od}/rows_hm{a}_math.jsonl';open(fn,'w').writelines(json.dumps(x)+'\n' for x in w);subprocess.run([sys.executable,f'{B}/E-0169/p3/score169.py',fn,'--task','math','--out',f'{od}/pu_hm{a}_math.jsonl'],check=True,stdout=subprocess.DEVNULL)
    v={u['id']:100.*(u['value']>0) for u in J(f'{od}/pu_hm{a}_math.jsonl')};assert len(v)==len(S);print(a,'forced',len(v),'right',int(sum(v.values())/100),'boxes not closed',nb);return v

rg=np.random.default_rng(0)
for t,parts,hi,lo in(('zebra',{'HC':('HCq0','HCq1'),'SW':('F1uq0','F1uq1')},8,3),('math',{'HC':('HCe',),'SW':('F1ue',)},5,2)):
    H={};F={};U={}
    for n in('HC','SW'):
        v={}
        for a in parts[n]:
            if t=='zebra': w,op,ce=one(a);print(a,'tables open',op,'of',len(w),'cells right %.0f %%'%ce)
            else: w=forced(a)
            assert not set(w)&set(v);v.update(w)
        U[n]={k:u[0] for k,u in get('fz'+n).items() if u[3]==t};assert set(v)<=set(U[n]);F[n]=v;H[n]={k:v.get(k,U[n][k]) for k in U[n]}
        c=[k for k in U[n] if k not in v];print(t,n,'closed before %d (natural right %.0f %%), forced %d right %.1f %%, IN HAND %.1f, natural at the end %.1f'%(len(c),np.mean([U[n][k] for k in c]),len(v),np.mean(list(v.values())),np.mean(list(H[n].values())),np.mean(list(U[n].values()))))
    I=sorted(H['HC']);assert I==sorted(H['SW']) and len(I)==(546 if t=='zebra' else 200);j=rg.integers(0,len(I),(10000,len(I)))
    f=lambda d:(d.mean(),*np.percentile(d[j].mean(1),(2.5,97.5)));q=lambda x:'%+.1f [%.1f, %.1f]'%x;g=lambda D,n:np.array([D[n][k] for k in I])
    x=f(g(H,'HC')-g(H,'SW'));cl=lambda n:np.array([100.*(k not in F[n]) for k in I]);print('##',t,'HC - SW in hand',q(x),'| closed before',q(f(cl('HC')-cl('SW'))),'| right and closed before',q(f(cl('HC')*g(U,'HC')/100-cl('SW')*g(U,'SW')/100)))
    b=[k for k in I if k in F['HC'] and k in F['SW']];print('   both still thinking',len(b),'forced right HC %.1f SW %.1f'%tuple(np.mean([F[n][k] for k in b]) for n in('HC','SW')))
    for nm,(p,r) in dict(HC_only=(0,1),SW_only=(1,0),neither=(1,1),both=(0,0)).items():
        b=[k for k in I if (k in F['HC'])==p and (k in F['SW'])==r]
        if b: print('   closed before by %-7s n %d | in hand HC %d SW %d | natural at the end HC %d SW %d'%(nm,len(b),*[sum(Z[a][k]>0 for k in b) for Z in(H,U) for a in('HC','SW')]))
    print('   FROZEN:','PROGRESS' if x[0]>=hi and x[1]>0 else 'STOPPING' if x[0]<=lo and x[2]<hi else 'BOTH / OPEN')
