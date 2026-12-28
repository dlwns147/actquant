"""read245.py (host): step 245 by the rule in mk245.py. right = strict: ended by itself, JSON of the answer parses, grid = gold (keys lower case); beside it the kinds of loss, X's and XW's own result on the same items, bytes over the .60 cap"""
import json,re,collections,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';B=D+'E-0194/b/';SP=D+'E-0191/specs/';TE=248069
from tokenizers import Tokenizer
from verify245 import walk
T=Tokenizer.from_file(D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json')
def kind(x,gd):
    if not x['stopped']: return 'notended'
    s=T.decode(x['gen'][x['gen'].index(TE)+1:]);a,b=s.find('{'),s.rfind('}')
    try: j=json.loads(s[a:b+1])['solution']
    except Exception: return 'noparse'
    w={f'house {r[0]}':{k.lower():v.lower() for k,v in zip(gd['header'][1:],r[1:])} for r in gd['rows']}
    try: return 'right' if {k.lower():{a.lower():str(b).lower() for a,b in v.items()} for k,v in j.items()}==w else 'wrong'
    except Exception: return 'wrong'
K={};G={};O={};CAP={e['group']+'#'+str(int(z)+1):e['meta']['M'] for z in '01' for e in json.load(open(SP+f'q179b60XW{z}.json'))['rows']}
for a in 'SUA':
    d=json.load(open(SP+f'q179c50V_x{a}1.json'));E={x['rid']:x for x in d['rows']};over=0
    for l in open(B+f'q179c50V_x{a}1.jsonl'):
        x=json.loads(l);e=E[x['rid']];i=e['group']+'#'+x['rid'][-1];gd=e['meta']['gold'];gd=eval(gd) if isinstance(gd,str) else gd;K[a,i]=kind(x,gd);G[i]=e['group'];p=len(e['prompt_ids']);w=walk(e['meta']['tab'],d['k0'],p,p+len(x['gen'])-1,1<<40,False)
        O[a,i]=max(v[0] for v in w.values())>CAP[i];over+=O[a,i]
    I=sorted(i for b,i in K if b==a);print(a,len(I),'right %.1f'%(100*np.mean([K[a,i]=='right' for i in I])),dict(collections.Counter(K[a,i] for i in I)),'| over the .60 cap at some token:',over)
U=sorted(set(G.values()));rg=np.random.default_rng(245).integers(0,len(U),(10000,len(U)))
def cmp(a,b):
    d={u:[] for u in U}
    for i in G: d[G[i]].append((K[a,i]=='right')-(K[b,i]=='right'))
    s=np.array([sum(d[u]) for u in U],float);n=np.array([len(d[u]) for u in U],float);q=100*s[rg].sum(1)/n[rg].sum(1);print(f'x{a} - x{b}: %+.1f [%.1f, %.1f]'%(100*s.sum()/n.sum(),*np.quantile(q,[.025,.975])),'| right only in',a,sum(K[a,i]=='right'!=K[b,i] for i in G),'only in',b,sum(K[b,i]=='right'!=K[a,i] for i in G))
cmp('U','S');cmp('A','S');cmp('A','U')
for i in G:
    for a in 'UA': K[a+'c',i]=K['S',i] if O[a,i] and not O['S',i] else K[a,i]      # p119: a rise that does not fit the .60 cap is not made
print('raised only where it fits the .60 cap (p119):');cmp('Uc','S');cmp('Ac','S');print('right in U, not in S:',sum(K['U',i]=='right'!=K['S',i] for i in G),', of these over the cap',sum(K['U',i]=='right'!=K['S',i] and O['U',i] for i in G))
for a in('X','XW'):
    R=json.load(open(B+f'results/side_q179b60{a}.json'))['rows'];k=[i for i in G if i in R];assert len(k)==len(G);print(a,'main run on the same items: right %.1f'%(100*np.mean([R[i]['right'] for i in k])),len(k))
print('XW again + raised answer, by kind of loss of the first run -> now (U):')
R=json.load(open(B+'results/side_q179b60XW.json'))['rows'];print(collections.Counter((bool(R[i]['right']),K['S',i],K['U',i]) for i in G))
