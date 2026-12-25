"""len91.py [NAME...] (host): step 91 with a second, independent reading of the puzzle answers (partner p41): the last "solution" object after </think>, every cell against gold, whatever the rest of the JSON. Natural, by 8,192. Official accuracy stays the verdict"""
import os,sys,json,io,re,contextlib,numpy as np
from tokenizers import Tokenizer
h=os.path.dirname(os.path.abspath(__file__));ex=sys.argv[1:]
with contextlib.redirect_stdout(io.StringIO()): exec(open(h+'/len90.py').read().replace('__file__',repr(h+'/len90.py')))
N=['EE','DBR','DB7v','D0r','D0c','RSR','HC','H0r','H0c'];T=Tokenizer.from_file(A+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');nz=lambda s:re.sub(r'[^a-z0-9]','',str(s).lower());TAB={}
DD=dict(RSR=A+'E-0190/results/s2/',DBR=A+'E-0190/results/s3/',EE=A+'E-0187/results/')
def tab(g,gold):
    if TE not in g: return None
    s=T.decode(g[g.index(TE)+1:]);i=s.rfind('"solution"')
    if i<0: return False
    j=s.find('{',i)
    if j<0: return False
    try: o,_=json.JSONDecoder().raw_decode(s[j:])
    except Exception: return False
    H=gold['header']
    try: return all(nz(o[f'House {r[0]}' if str(r[0]).isdigit() else r[0]].get(c,''))==nz(v) for r in gold['rows'] for c,v in zip(H[1:],r[1:]))
    except Exception: return False
S=[]
for n in N:
    try:
        if n not in P: P[n]=nat(n)
    except Exception as e: print(n,'not in');continue
    S.append(n)
    for z in('','_e35'):
        f=(od+'/' if z else DD.get(n,od+'/'))+f'rows_{n}_zebra{z}.jsonl'
        if os.path.exists(f):
            for r in map(json.loads,open(f)): TAB[n,('zebra',r['id'])]=(tab(r['gen_ids'],r['gold']),len(r['gen_ids']))
of=lambda n,k:one(n,k,8192,False)
def ln(n,k):
    if k[0]=='math': return of(n,k)
    t,l=TAB[n,k];return 100.*(of(n,k)>0 or (bool(t) and l<=8192 and not P[n][k][2]))
for nm,I in(('all',I0),('puzzles',[k for k in I0 if k[0]=='zebra']),('maths',[k for k in I0 if k[0]=='math'])):
    print('##',nm,len(I),'official / with the table read alone / complete by 8,192:',' | '.join('%s %.1f / %.1f / %.1f'%(n,np.mean([of(n,k) for k in I]),np.mean([ln(n,k) for k in I]),100*np.mean([P[n][k][1]<=8192 and not P[n][k][2] for k in I])) for n in S))
    for x,y in(('D0r','DBR'),('H0r','RSR'),('RSR','DBR'),('H0r','D0r'),('D0r','EE'),('H0r','EE'),('D0c','DB7v'),('D0c','D0r'),('D0c','EE'),('H0c','HC'),('H0c','EE'),('H0c','H0r')):
        if x in S and y in S: print('   %-4s - %-4s official %s | table %s'%(x,y,q(c(np.array([of(x,k)-of(y,k) for k in I]))),q(c(np.array([ln(x,k)-ln(y,k) for k in I])))))
