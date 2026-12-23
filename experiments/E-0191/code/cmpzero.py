"""cmpzero.py NAME: is the zero-law run bit-identical to the exact state's text (EE_0), same 200 rows?"""
import json,sys
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/'; r=lambda f:[json.loads(l) for l in open(D+f)]
A=r('E-0190/out/d/EE_0.jsonl'); B=r(f'E-0191/out/f/{sys.argv[1]}.jsonl'); k=lambda x:x['group']; A={k(x):x for x in A}; same=0; sp=[]
for x in B:
    g,h=x['gen'],A[k(x)]['gen'][:len(x['gen'])]; n=next((i for i in range(min(len(g),len(h))) if g[i]!=h[i]),None)
    if n is None and len(h)==len(g): same+=1
    else: sp.append(n)
print(f"{sys.argv[1]}: identical {same} of {len(B)}; tokens per row {min(len(x['gen']) for x in B)}-{max(len(x['gen']) for x in B)}; splits {sorted(s for s in sp if s is not None)[:10]}")
