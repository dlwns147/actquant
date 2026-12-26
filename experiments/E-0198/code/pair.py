"""pair.py KK..: step 3b check before any grade: the two texts of an item (bd40bH_KK, bd40bC_KK) are equal up to H's first lowering, or to the end"""
import sys,mk140h as X
bad=0
cl='b'
if sys.argv[1] in('a','b','c'): cl=sys.argv.pop(1)
for k in sys.argv[1:]:
    G={a:{r['group']:list(r['gen']) for r in X.K.K7.slim(X.E+f'd40{cl}{a}_{k}.jsonl')} for a in 'HC'};n=0;f=[]
    for x in X.rd(f'bd40{cl}H_{k}')['rows']:
        p=len(x['prompt_ids']);F=X.simH('H',p,p+x['n_end'],x['meta']['M']);t=next(n_-p for n_,v in F.items() if v[0][1]+v[0][2]);h,c=G['H'][x['group']],G['C'][x['group']];i=next((i for i,(u,v) in enumerate(zip(h,c)) if u!=v),min(len(h),len(c)));z=min(t,max(len(h),len(c)));n+=1
        if i<z: f.append((x['group'],i,z))
    print(k,n,'items; differ before the first lowering:',len(f),f[:4],'PASS' if not f else 'FAIL');bad|=bool(f)
sys.exit(bad)
