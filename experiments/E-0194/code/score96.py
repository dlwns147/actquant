"""score96.py (host): step 96, frozen reading: rise of the loss on 128 fixed right texts of the exact state under each arm's mean law, three sums (THINKING, STRUCTURE, VALUES; nat per text), against what the arms do in free generation. st row i = [log p(gen[i+1]), log p(</think>), ., entropy]"""
import json,os,sys,numpy as np
from tokenizers import Tokenizer
A='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';T=Tokenizer.from_file(A+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');L=('D0r','D0c','H0r','H0c','Ra','Rb','K56','F16','Rac','Rbc');TE=248069;SP={x['rid']:x for i in(0,1) for x in json.load(open(A+f'E-0191/specs/t96_{i}.json'))['rows']};Z={};M={}
for a in ('ZERO',)+L:
    for i in(0,1):
        f=A+f'E-0191/out/f/t96_{i}_{a}.jsonl'
        if not os.path.exists(f+'.info.json'): print('not in',a,i);continue
        for r in map(json.loads,open(f)):
            x=SP[r['rid']];g=x['hist'];assert r['gen'][:len(g)]==g;Z.setdefault(a,{})[r['rid']]=np.array(r['st'],float)[:len(g)-1]
L=[a for a in L if len(Z.get(a,{}))==128];I=sorted(SP);assert len(Z['ZERO'])==128
for k in I:
    g=SP[k]['hist'];n=g.index(TE);t=[T.decode([x]) for x in g[1:]];c=np.zeros(len(g)-1,int);z=SP[k]['meta']['task']=='zebra';full='';on=False
    for i in range(n,len(g)-1):
        full+=t[i];on=on or ('"solution"' in full if z else 'boxed' in full);s=any(q in t[i] for q in '"{}:,\n');c[i]=1 if s else 2 if on else 3
    M[k]=c   # 0 thinking (its </think> included), 1 structure, 2 values, 3 other answer prose
own=np.mean([-Z['ZERO'][k][:,0].mean() for k in I]);print('exact state: loss per token of its own texts %.3f nat'%own);rg=np.random.default_rng(0)
def c(d): j=rg.integers(0,len(d),(5000,len(d)));return '%+.2f [%.2f, %.2f]'%(d.mean(),*np.percentile(d[j].mean(1),(2.5,97.5)))
D={a:np.array([[(Z['ZERO'][k][:,0]-Z[a][k][:,0])[M[k]==q].sum() for q in range(4)] for k in I]) for a in L};zb=np.array([SP[k]['meta']['task']=='zebra' for k in I])
for a in L: print('%-4s'%a,'thinking',c(D[a][:,0]),'| structure, puzzles',c(D[a][zb,1]),'| values, puzzles',c(D[a][zb,2]),'| prose',c(D[a][:,3]),'| closing log-odds at the own </think>','%+.2f'%np.mean([Z[a][k][SP[k]['hist'].index(TE)-1,1]-Z['ZERO'][k][SP[k]['hist'].index(TE)-1,1] for k in I]))
json.dump({a:D[a].tolist() for a in L},open(A+'E-0194/s96.json','w'))
# targets: O = broken share of finished puzzle answers by 8,192 (natural); B = right among the texts forced both in the arm and in the exact state
h=os.path.dirname(os.path.abspath(__file__));s_=open(h+'/score91d.py').read().replace("'K56','F16']","'K56','F16','Rac','Rbc']").replace("'K56','F16') if","'K56','F16','Rac','Rbc') if");sys.argv=['x','read'];K96_=(L,D,zb,Z,M);exec(s_[:s_.index("for nm,I in(('all'")].replace('__file__',repr(h+'/score91d.py')));LL,DD_,zb,Z,M=K96_
O={};B={};zI=[k for k in I0 if k[0]=='zebra']
for a in LL:
    if a in P: J=[k for k in zI if P[a][k][1]<=8192 and not P[a][k][2]];O[a]=100*np.mean([one(a,k,8192,False)<=0 for k in J])
    if a in F: J=[k for k in I0 if k[0]+'|'+k[1] in F[a] and k[0]+'|'+k[1] in F['EE']];B[a]=(100*np.mean([F[a][k[0]+'|'+k[1]]-F['EE'][k[0]+'|'+k[1]] for k in J])/100,len(J))
_c=[a for a in LL if a in F]+['EE'];JC=[k for k in I0 if all(k[0]+'|'+k[1] in F[a] for a in _c)];print('B on the items forced in every arm (n %d), right:'%len(JC),{a:round(float(np.mean([F[a][k[0]+'|'+k[1]] for k in JC])),1) for a in _c})
rk=lambda v:np.argsort(np.argsort(v)).astype(float);sp=lambda x,y:np.corrcoef(rk(x),rk(y))[0,1]
print('O, wrong among finished puzzle answers',{a:round(v,1) for a,v in O.items()});print('B, forced in both: arm - exact, points (n)',{a:(round(v,1),n) for a,(v,n) in B.items()})
s={a:DD_[a][zb,1].mean() for a in LL};t={a:DD_[a][:,0].mean() for a in LL};o=[a for a in LL if a in O];b=[a for a in LL if a in B]
if len(o)>3: r1=sp([s[a] for a in o],[O[a] for a in o]);w=lambda a:(s['D0r']-s[a])/(s['D0r']-s['Ra']);print('STRUCTURE Spearman %.2f over %d; repair share K56 %.2f F16 %.2f'%(r1,len(o),w('K56'),w('F16')),'->','STRUCTURE SEEN' if r1>=.8 and w('K56')>=2/3 and w('F16')<1/3 else 'NOT SEEN','' if len(o)==10 else '(arms missing: not final)')
if len(b)>3: r2=sp([-t[a] for a in b],[B[a][0] for a in b]);print('THINKING Spearman %.2f over %d'%(r2,len(b)),'->','SOLVING SEEN' if r2>=.7 else 'NOT SEEN','' if len(b)==10 else '(arms missing: not final)')
