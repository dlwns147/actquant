import json,numpy as np,glob
B='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/';d=json.load(open(B+'tok226.json'));A=['hR','hA','hW','hD','hG','hV','hC','hF'];right={}
import os
for f in ['side_219.json']+[os.path.basename(x) for x in glob.glob(B+'side_cal_*.json')]:
    for k,v in json.load(open(B+f)).items(): right[k]=v['right']
print(list(right)[:2]);m=lambda v:np.mean([x for x in v if x is not None]) if any(x is not None for x in v) else np.nan
med=lambda v:np.median(v) if len(v) else np.nan
for t in('zebra','math'):
    print('\n##',t,'\narm  n | same-prefix len, d entropy, d logp | entropy by 1024 | expected closes by 1024 | doubt/1000 | repeated 12-word %')
    for a in A:
        v=[x for x in d if x['arm']==a and x['task']==t];print(a,len(v),'| %4.0f'%med([x['same'] for x in v if 'same' in x]),'%+.4f %+.4f |'%(m([x.get('dent') for x in v]),m([x.get('dlp') for x in v])),' '.join('%.3f'%m([x['ent'][i] for x in v]) for i in(0,1,2,4,6)),'|',' '.join('%.2f'%m([x['hz'][i] for x in v]) for i in(0,1,2,4,6)),'| %.1f | %.1f'%(m([x['doubt'] for x in v]),100*m([x['rep'] for x in v])))
    print('arm | solved(grid) % | median token of grid | of solved: closed %, median grid>close | not solved: closed % ',' | claims: n/1000, right %, right % by 1024 windows, repeats %' if t=='zebra' else '| before fork %')
    for a in A:
        v=[x for x in d if x['arm']==a and x['task']==t];g=[x for x in v if x['grid'] is not None];ng=[x for x in v if x['grid'] is None];c=[x for x in g if x['close'] is not None]
        l=f"{a} {100*len(g)/len(v):.1f} | {med([x['grid'] for x in g]):.0f} | {100*len(c)/max(1,len(g)):.0f} {med([x['close']-x['grid'] for x in c]):.0f} | {100*np.mean([x['close'] is not None for x in ng]) if ng else 0:.0f}"
        if t=='zebra':
            C=[q for x in v for q in x['claims']];W=[np.mean([q[1] for q in C if i<=q[0]<i+1024]) for i in(0,1024,2048,4096,6144)];l+=f" | {1000*len(C)/sum(x['close'] or x['n'] for x in v):.1f} {100*np.mean([q[1] for q in C]):.1f}  {' '.join('%.0f'%(100*w) for w in W)}  {100*np.mean([q[2] for q in C]):.0f}"
        else: l+=f" | {100*np.mean([x['before'] for x in v]):.0f}"
        print(l)
