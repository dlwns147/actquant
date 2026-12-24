"""score72.py [check]: step 72. Large puzzles, one exact reader writes the opened table from each arm's text at 4,096; right = every cell equals gold (normalised as score65.py). check: the same rule on step 65's tables against its stored grades. Host or container"""
import json,re,sys,os,glob,numpy as np
from tokenizers import Tokenizer
A='/SSD/actquant_rloop/' if os.path.exists('/SSD/actquant_rloop/E-0191/specs/bfz_HC_00.json') else '/data-store1/leesangjun/SSD/SJ/actquant_rloop/';T=Tokenizer.from_file(A+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');n_=lambda s:re.sub(r'[^a-z0-9]','',str(s).lower());jl=lambda f:map(json.loads,open(f));rg=np.random.default_rng(0)
def cells(r,t0):
    s=T.decode(r['gen'][t0:],skip_special_tokens=True);s=s[s.index('{'):] if '{' in s else ''
    try: q=json.JSONDecoder().raw_decode(s)[0]['solution'];G=r['meta']['gold'];return [n_({n_(k):v for k,v in q.get('House '+str(R[0]),{}).items()}.get(n_(c),''))==n_(v) for R in G['rows'] for c,v in zip(G['header'][1:],R[1:])]
    except Exception: return None
if sys.argv[1:]==['check']:
    for a in('HCq0','HCq1','F1uq0','F1uq1'):
        R=[(r,cells(r,r['meta']['t0'])) for r in jl(A+f'E-0194/b/hw_{a}.jsonl')];f=glob.glob(A+f'**/pu_hw{a}_zebra.jsonl',recursive=False) or glob.glob(A+f'E-*/**/pu_hw{a}_zebra.jsonl',recursive=True);m={r['group']:bool(c) and all(c) for r,c in R}
        g={u['id']:u['value']>0 for u in jl(f[0])} if f else {};print(a,len(m),'right by cells',sum(m.values()),'stored',sum(g.values()) if g else 'no file','disagree',sum(m[k]!=g[k] for k in g))
    sys.exit()
N=['F1u','HC','C1','C2','G1'];V={};O={n:0 for n in N};S={};C={}
for w in('dev','fresh'):
    F=sorted(glob.glob(A+f'E-0191/out/f/t72r_{w}?.jsonl'))
    if len(F)<5: print(w,'not complete',len(F)); continue
    for f in F:
        for r in jl(f): m=r['meta'];c=cells(r,m['t0']);O[m['arm']]+=c is None;V.setdefault(r['group'],{})[m['arm']]=100.*(bool(c) and all(c));C.setdefault(r['group'],{})[m['arm']]=100.*np.mean(c) if c else 0.;S[r['group']]=m['set']
assert all(set(v)==set(N) for v in V.values());I=sorted(V);X={n:np.array([V[k][n] for k in I]) for n in N};s=np.array([S[k] for k in I]);print('tables not readable',O)
def c(d): j=rg.integers(0,len(d),(10000,len(d)));return d.mean(),*np.percentile(d[j].mean(1),(2.5,97.5))
q=lambda t:'%+.1f [%.1f, %.1f]'%t
for n,m in(('pooled',s!=''),('dev',s=='dev'),('fresh',s=='fresh')):
    if not m.any(): continue
    d=lambda a,b:(X[a]-X[b])[m];R=dict(gap=c(d('HC','F1u')),C1=c(d('C1','F1u')),C2=c(d('C2','F1u')),G1=c(d('G1','HC')),dif=c(d('C1','F1u')-d('G1','HC')));print(n,int(m.sum()),'in hand',' '.join('%s %.1f'%(a,X[a][m].mean()) for a in N),'| cells right',' '.join('%s %.1f'%(a,np.mean([C[k][a] for k,u in zip(I,m) if u])) for a in N),'|',' '.join(f'{a} {q(t)}' for a,t in R.items()))
    if n=='pooled' and len(I)==264:
        g=R['gap'][0];print('FROZEN:','GATE NOT MET: nothing read about a repair' if g<4 or R['gap'][1]<=0 else 'REPAIR' if R['C1'][0]>=g/2 and R['C1'][1]>0 and R['dif'][0]>=g/2 else 'OTHER HEADS' if R['C2'][0]>=g/2 and R['C2'][0]>R['C1'][0] else 'NEITHER')
