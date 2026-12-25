"""curve79.py: review 1225-0945 D1, records only: natural delivery by budget T (generated tokens, answer included): right and complete by T; wrong and complete by T. End-rule files (_e35) replace their rows. Host"""
import json,os,numpy as np
A='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';rg=np.random.default_rng(0);TS=(2048,4096,8192,12288,16384)
def get(n,t,d='E-0194/b/results'):
    o={}
    for s in('','_e35'):
        f=A+f'{d}/pu_{n}_{t}{s}.jsonl'
        if os.path.exists(f): o.update({r['id']:(r['value']>0,r['n_gen'],r['hit_cap']) for r in map(json.loads,open(f))})
    return o
H={r['id']:len(r['gold']['rows']) for f in('E-0187/results/rows_EE_zebra','E-0194/b/results/rows_fzHC_zebra') for r in map(json.loads,open(A+f+'.jsonl'))}
S={'development':dict(HC=('HC','HC2'),HX=('RSR','RSR2'),SW=('SW','SW2'),A2u=('A2u','A2u2'),DB7u=('DB7u',),C9u=('C9u',),EE=('EE',)),'never-used':dict(HC=('fzHC',),HX=('fzHX',),SW=('fzSW',))}
SRC={'EE':'E-0187/results','RSR':'E-0190/results/s2'}
for w,P in S.items():
    for t in('zebra','math'):
        G={}
        for a,ns in P.items():
            z=[]
            for n in ns: g=get(n,t,SRC.get(n,'E-0194/b/results'));e=A+f'E-0194/b/results/pu_{n}_{t}_e35.jsonl';g.update({r['id']:(r['value']>0,r['n_gen'],r['hit_cap']) for r in map(json.loads,open(e))} if os.path.exists(e) else {});z.append(g)
            G[a]=[g for g in z if g]
        G={a:g for a,g in G.items() if g};I0=sorted(G['HC'][0]);bad=[a for a in G if any(not set(I0)<=set(g) for g in G[a])];G={a:g for a,g in G.items() if a not in bad}
        for nm,I in ((('2-4 houses',[k for k in I0 if H[k]<=4]),('5-6 houses',[k for k in I0 if H[k]>=5])) if t=='zebra' else (('maths',I0),)):
            j=rg.integers(0,len(I),(5000,len(I)));v=lambda a,T,r:100*np.mean([[g[k][0]==r and g[k][1]<=T and not g[k][2] for k in I] for g in G[a]],0)
            print('##',w,nm,len(I),'seeds',{a:len(g) for a,g in G.items()},'left out',bad)
            for T in TS:
                x={a:v(a,T,True) for a in G};print('  by %5d right'%T,' '.join('%s %.1f'%(a,x[a].mean()) for a in G),'| wrong',' '.join('%s %.1f'%(a,v(a,T,False).mean()) for a in G),'| minus HC:',' '.join('%s %+.1f [%.1f, %.1f]'%(a,(x[a]-x['HC']).mean(),*np.percentile((x[a]-x['HC'])[j].mean(1),(2.5,97.5))) for a in G if a!='HC'))
