"""why112.py (post hoc, container): why does plan I7 (KL .40 of HX1017's) lose answers? Failure types of KI, KB, EE on the 634 development items (natural texts), broken puzzle answers read token by token, and the widths of the heads known to hold the answer's structure"""
import sys,os,json,re,collections,numpy as np,torch
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import mk112b as Q,mk103 as M
od=Q.A+'E-0194/b/results/';al=lambda n,d=od:{(t,u['id']):u for s in('','_e35') for t in('math','zebra') for f in[d+f'pu_{n}_{t}{s}.jsonl'] if os.path.exists(f) for u in map(json.loads,open(f))}
rows=lambda n,d=od:{(t,u['id']):u for s in('','_e35') for t in('math','zebra') for f in[d+f'rows_{n}_{t}{s}.jsonl'] if os.path.exists(f) for u in map(json.loads,open(f))}
U={'KI':al('d13KC'),'KB':al('d7KB')};T={'KI':rows('d13KC'),'KB':rows('d7KB')}
def body(x): s=x['text'];s=s.split('</think>')[-1];return s.replace('<|im_end|>','').strip()
def kind(a,k):
    u,x=U[a][k],T[a][k]
    if u['hit_cap'] or u['n_gen']>8192: return 'cut'
    if u['value']>0: return 'right'
    if k[0]=='math': return 'wrong'
    s=body(x);i=s.find('{')
    try: o=json.JSONDecoder().raw_decode(s[i:])[0]
    except Exception: return 'broken JSON'
    return 'no solution part' if not isinstance(o,dict) or 'solution' not in o else 'wrong cells'
K={a:{k:kind(a,k) for k in U[a]} for a in U}
for t in('math','zebra'):
    for a in K: print(t,a,dict(collections.Counter(v for k,v in K[a].items() if k[0]==t)))
z=[k for k in K['KI'] if k[0]=='zebra'];print('puzzles KI (rows) x KB:',dict(collections.Counter((K['KI'][k],K['KB'][k]) for k in z)))
b=[k for k in z if K['KI'][k] in('broken JSON','no solution part')]
for k in b[:4]:
    s=body(T['KI'][k]);i=s.find('{')
    try: json.JSONDecoder().raw_decode(s[i:]);e='parsed'
    except json.JSONDecodeError as x: e=f'{x.msg} at {x.pos}: ...'+repr(s[i:][max(0,x.pos-120):x.pos+60])
    print('--',k,K['KI'][k],e,'| end',repr(s[-160:]))
er=collections.Counter()
for k in b:
    s=body(T['KI'][k]);s=s[s.find('{'):]
    try: json.JSONDecoder().raw_decode(s);er['no solution part']+=1
    except json.JSONDecodeError as x: er[x.msg]+=1
print('kinds of break',dict(er))
b_=lambda f:np.stack([np.asarray(q[j][0]) for q in[torch.load(f,map_location='cpu',weights_only=False)['plan']] for j in sorted(q)]).astype(int);A=M.A;P={p:b_(A+f) for p,f in(('HX1017',M.PL['HX1017']),('DB7',M.PL['DB7']),('A2',M.PL['A2']),('I7','E-0194/I7.pt'),('G7','E-0194/G7.pt'),('G8','E-0194/G8.pt'))}
H=(P['HX1017']==3)&(P['DB7']==2);H[:16]=False;print('heads of layers 16-23 that HX1017 keeps at 3 bits and DB7 gives 2 (step 59):',int(H.sum()),{p:np.bincount(b[H],minlength=9)[2:].tolist() for p,b in P.items()},'(2,3,..,8 bit)')
print('(22,13), (18,8):',{p:(int(b[22,13]),int(b[18,8])) for p,b in P.items()},'| bits by layer band 0-7, 8-15, 16-23',{p:[int(b[i:i+8].sum()) for i in(0,8,16)] for p,b in P.items()})
