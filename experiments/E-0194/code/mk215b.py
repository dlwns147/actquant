"""mk215.py (container, gs14): step 215, FORK: is lowering the STATE late in a long text signed (maths end sooner, puzzles later)? Same given first 6,144 new tokens (arm X's own texts at .60, N8 and N16, still thinking there, nothing lowered yet: state 8 bit, KV 4 bit), then the text goes on FREELY for up to 8,192 tokens, cap off
ARMS (driver joint207, queue 8 everywhere)   fR nothing lowered   fS every state head to the width it ends at in arm X, .50 N16, at the fork; KV stays 4 bit   fK all KV units to 2 bit at the fork; state stays 8 bit
One text an item, two continuations (own seeds, the same two in every arm). Smoke q179c50V_ft: 6 rows, 256 more tokens. Rule: read215.py"""
import json,sys
SP='/SSD/actquant_rloop/E-0191/specs/';B='/SSD/actquant_rloop/E-0194/b/';L0=6144;MORE=8192;ARMS=('fR','fS','fK');TE=248069
rd=lambda n:json.load(open(SP+n+'.json'))
x5=min(rd('q179c50X0')['rows'],key=lambda x:len(x['prompt_ids']));w=[8]*768
for _,e in x5['meta']['tab']:
    for b,g in e.get('m',[]):
        for h in g: w[h]=b
grp=[[b,8,[h for h in range(768) if w[h]==b]] for b in(6,4,3,2) if b in w];print('state widths after the cut',{b:w.count(b) for b in(8,6,4,3,2)})
V=rd('q179c50V0');head={k:v for k,v in V.items() if k!='rows'};head['k0']=[8]*768
import mk107;assert mk107.TE==TE or True;TE=mk107.TE
by={};why={}
for c in 'bc':
    for i in(0,1):
        X={x['rid']:x for x in rd(f'q179{c}60X{i}')['rows']}
        for l in open(B+f'q179{c}60X{i}.jsonl'):
            g=json.loads(l);x=X[g['rid']];p=len(x['prompt_ids']);t=x['meta']['tab'];cut=t[0][0]-p if t else 1<<30;h=g['gen'][:L0];k=x['meta']['task']
            ok='short' if len(g['gen'])<=L0 else 'cut before' if cut<L0 else 'closed' if TE in h else 'ok';why[c,k,ok]=why.get((c,k,ok),0)+1
            if ok=='ok': by.setdefault(k,{}).setdefault(x['group'],(x,h))
print('texts',why);print('items that qualify',{t:len(v) for t,v in by.items()})
import random
S=[]
for t in sorted(by): v=[by[t][g] for g in sorted(by[t])];random.Random(215).shuffle(v);S+=v[:100];print(t,len(v[:100]))
def row(x,h,a,s,more):
    p=len(x['prompt_ids']);n=L0+more;b0=-(-(p+L0)//128)*128;last=(p+n-1)//128*128;m={k:v for k,v in x['meta'].items() if k not in('tab','by','price')};E={}
    if a=='fS': E[b0]={'v':grp}
    if a=='fK': E[b0]={'l':[[r,l,q,2] for r in 'KV' for l in range(8) for q in range(4)]}
    else: E.setdefault(last,{})['l']=[['K',0,0,3]]
    return dict(x,rid=x['rid'].rsplit('_',1)[0]+f'_215{a}#{s}',seed=x['seed']+7919*s,hist=h,t_b=L0,n_end=n,meta=dict(m,arm='s215'+a,M=1<<40,last=p+n,tab=[[k,E[k]] for k in sorted(E)],by='step 215'))
def put(n,R): R.sort(key=lambda r:r['rid']);json.dump(dict(head,mf=min(head['mf'],len(R)),rows=R),open(SP+n+'.json','w'));print(n,len(R),'rows; mf',min(head['mf'],len(R)),'first table',[[k,list(e)] for k,e in R[0]['meta']['tab']],R[0]['rid'],R[0]['seed'])
put('q179c50V_ft',[row(x,h,a,1,256) for a in ARMS for x,h in (S[0],S[-1])])
for a in ARMS:
    for s in(1,2): put(f'q179c50V_{a}{s}',[row(x,h,a,s,MORE) for x,h in S])
