"""post3b.py (host, POST HOC): why the paired seed shows little: where the loss sits. For seed 2 (equal texts up to H's first lowering): share alive at the first lowering, right among them in C and H, tokens to the end, answers wrong though ended; and C - H with the part before the lowering taken out in BOTH seeds"""
import json,random,glob
import mk140h as X
R=X.E+'results/';V={};T={};I=set()
for f in sorted(glob.glob(X.R+'bd40bH_0[0-7].json')):
    for x in json.load(open(f))['rows']:
        p=len(x['prompt_ids']);F=X.simH('H',p,p+x['n_end'],x['meta']['M']);T[x['group']]=[next(n-p for n,v in F.items() if sum(v[0][w:])) for w in(1,2)];I.add(x['group'])
for a in 'CH':
    for s in '12':
        for t in('math','zebra'):
            for y in map(json.loads,open(R+f'pu_d40b{a}{s}_{t}.jsonl')): i,_=y['id'].split('#');V[a,i,s]=(y['value'],not y['hit_cap'],y['n_gen'],t)
I=sorted(I);random.seed(0)
def est(b,s):
    A={a:[V[a,i,s][0] for i in b if V[a,i,s][2]>T[i][0]] for a in 'CH'};return (len(A['C'])+len(A['H']))/2/len(b)*(sum(A['C'])/len(A['C'])-sum(A['H'])/len(A['H']))*100
m=lambda b:(est(b,'1')+est(b,'2'))/2
B=[[random.choice(I) for _ in I] for _ in range(4000)]
for n,f in(('seed 1',lambda b:est(b,'1')),('seed 2',lambda b:est(b,'2')),('two seeds',m)): q=sorted(map(f,B));print('C - H from the first lowering on,',n,'%+.1f [%.1f, %.1f]'%(f(I),q[100],q[3899]))
z=[i for i in I if V['C',i,'2'][2]>T[i][0]];print('seed 2: alive at the first lowering',len(z),'right C',sum(V['C',i,'2'][0] for i in z),'H',sum(V['H',i,'2'][0] for i in z),'; ended',sum(V['C',i,'2'][1] for i in z),sum(V['H',i,'2'][1] for i in z),'; mean tokens (cut at the limit) %.0f %.0f'%tuple(sum(V[a,i,'2'][2] for i in z)/len(z) for a in 'CH'))
for a in 'CH': print(a,'ended but wrong, seeds 1 and 2:',[sum(V[a,i,s][1] and not V[a,i,s][0] for i in I) for s in '12'],'not ended',[sum(not V[a,i,s][1] for i in I) for s in '12'])
print('noise of a draw: the same arm in its two seeds disagrees on',*['%s %d'%(a,sum(V[a,i,'1'][0]!=V[a,i,'2'][0] for i in I)) for a in 'CH'],'of 200 items')
