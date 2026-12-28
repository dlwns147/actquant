"""fmt228.py (host): main-table puzzles of X and XW: right | not ended | ended wrong, of it: grid right but keys / spelling broken, grid wrong, no answer. Row 'as X' = what XW's lost texts (right in X, same item and seed) turned into"""
import json,re,os,collections
A='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';B=A+'E-0194/b/'
from tokenizers import Tokenizer
T=Tokenizer.from_file(A+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json')
def kind(g,gd):
    q=T.decode(g[g.index(248069):]) if 248069 in g else '';i=q.lower().rfind('solution"');b=q[i:].lower() if i>=0 else '';gd=eval(gd) if isinstance(gd,str) else gd;h={}
    if not b: return 'no answer'
    for k,z in re.findall(r'"\s*house\s*(\d)\s*"\s*:\s*\{([^}]*)\}',b): h[int(k)]=sorted(v.strip() for v in re.findall(r':\s*"([^"]*)"',z))
    ok=sum(len(set(h.get(int(r[0]),[]))&{v.lower() for v in r[1:]}) for r in gd['rows']);n=sum(len(r)-1 for r in gd['rows'])
    return 'grid right, keys broken' if all(h.get(int(r[0]))==sorted(v.lower() for v in r[1:]) for r in gd['rows']) else 'grid wrong, >= half the cells right' if ok*2>=n else 'grid wrong, < half'
def cell(c,r,a):
    S=json.load(open(B+f'results/side_q179{c}{r}{a}.json'))['rows'];K={}
    for p in(f'q179{c}{r}{a}0',f'q179{c}{r}{a}1',f'e179{c}{r}{a}'):
        if not os.path.exists(B+p+'.jsonl'): continue
        E={x['rid']:x for x in json.load(open(A+'E-0191/specs/'+p+'.json'))['rows']}
        for l in open(B+p+'.jsonl'):
            x=json.loads(l);e=p[0]=='e';m=E[x['rid']]['meta'];i=E[x['rid']]['group']+'#'+(x['rid'][-2] if e else x['rid'][-1])
            if S[i]['task']=='math': continue
            K[i]='right' if S[i]['right'] else 'not ended' if not S[i]['stopped'] else kind(x['gen'],m['gold'])
    return K
for c,r in(('b','50'),('b','60'),('c','50'),('a','50'),('a','60')):
    X,W=cell(c,r,'X'),cell(c,r,'XW');n=len(X);assert set(X)==set(W)
    print(c,r,n);print('   X ',dict(collections.Counter(X.values())));print('   XW',dict(collections.Counter(W.values())));print('   right in X, not in XW:',dict(collections.Counter(W[i] for i in X if X[i]=='right'!=W[i])),'| right in XW, not in X (X was):',dict(collections.Counter(X[i] for i in X if W[i]=='right'!=X[i])),flush=True)
