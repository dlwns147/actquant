"""mk213.py (container, gs14): step 213, does damage a token rise with the TIME a width is held? Texts: arm X's own N16 texts at .60 (r3042, r3043) up to its first cut, where state is 8 bit and all KV 4 bit = sampled from the reference R itself, so mean(log p_R - log p_arm) of the given tokens = KL(R || arm)
ARMS (driver joint207, texts given token by token, cap off)   R nothing lowered   W1, W9  every state head to the width it ends at in arm X, .50 N16, queue 8, at 1,024 | 9,216 new tokens   S1, S9  the same with queue 0   K1  all KV units to 2 bit at 1,024
  one KV unit goes down in the last block of every arm (the driver wants a KV entry): after the last window that is read
SPECS q179c50V_<arm> (name = what k207.sh takes); smoke q179c50V_t: 6 rows, one an arm, 2,048 tokens, cuts at 512 | 1,024. Windows, rule: read213.py"""
import json,sys,copy
SP='/SSD/actquant_rloop/E-0191/specs/';B='/SSD/actquant_rloop/E-0194/b/';L=13568;ARMS=('R','W1','W9','S1','S9','K1')
rd=lambda n:json.load(open(SP+n+'.json'))
x5=rd('q179c50X0')['rows'];w=[8]*768;x5=min(x5,key=lambda x:len(x['prompt_ids']))
for _,e in x5['meta']['tab']:
    for b,g in e.get('m',[]):
        for h in g: w[h]=b
print('widths at the end of X .50 N16:',{b:w.count(b) for b in(8,6,4,3,2)})
grp=lambda K:[[b,K,[h for h in range(768) if w[h]==b]] for b in(6,4,3,2) if b in w]
V=rd('q179c50V0');head={k:v for k,v in V.items() if k!='rows'};head['k0']=[8]*768
T=[]
for i in(0,1):
    X={x['rid']:x for x in rd(f'q179c60X{i}')['rows']}
    for l in open(B+f'q179c60X{i}.jsonl'):
        g=json.loads(l);x=X[g['rid']];p=len(x['prompt_ids']);cut=x['meta']['tab'][0][0]-p
        if cut>L and len(g['gen'])>L: T.append((x,g['gen'][:L]))
by={}
for x,g in T: by.setdefault(x['meta']['task'],[]).append((x,g))
print('texts that qualify',{t:len(v) for t,v in by.items()});seen=set();S=[];k=0
for n in range(400):      # at most 64, tasks in turn, one text an item
    for t in sorted(by):
        if n<len(by[t]) and len(S)<64 and by[t][n][0]['group'] not in seen: S.append(by[t][n]);seen.add(by[t][n][0]['group'])
def row(x,g,a,c1,c9):
    p=len(x['prompt_ids']);n=len(g);at=lambda c:-(-(p+c)//128)*128;m={k:v for k,v in x['meta'].items() if k not in('tab','by','price')};E={}
    if a[0] in 'WS': E[at(c1 if a[1]=='1' else c9)]={'v':grp(8 if a[0]=='W' else 0)}
    last=(p+n-1)//128*128;kv=[[r,l,h,b] for b in(3,) for r in 'KV' for l in range(8) for h in range(4)]
    if a[0]=='K': E[at(c1)]={'l':[[r,l,h,2] for r in 'KV' for l in range(8) for h in range(4)]}
    else: E.setdefault(last,{})['l']=[['K',0,0,3]]
    return dict(x,rid=x['rid'].rsplit('_',1)[0]+f'_213{a}'+x['rid'][-1],hist=g,t_b=n,n_end=n,meta=dict(m,arm='s213'+a,M=1<<40,last=p+n,tab=[[k,E[k]] for k in sorted(E)],by='step 213'))
def put(n,R): f=SP+n+'.json';json.dump(dict(head,mf=len(R),rows=R),open(f,'w'));print(n,len(R),'rows of',sorted({x['n_end'] for x in R}),'tokens; first tables',json.dumps([[k,list(e)] for k,e in R[0]['meta']['tab']]))
put('q179c50V_t',[row(x,g[:2048],a,512,1024) for (x,g),a in zip(S,ARMS)])
for a in ARMS: put('q179c50V_'+a,[row(x,g,a,1024,9216) for x,g in S])
print('tasks',{t:sum(x['meta']['task']==t for x,_ in S) for t in by})
