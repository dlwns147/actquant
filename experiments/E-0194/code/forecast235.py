"""forecast235.py (host): step 235 (b): sums of the candidate prices over R's fresh whole texts, seventeen cuts -> forecast235.txt / .json, before any grading. Same candidates and code as read234.py"""
import json,os,numpy as np
H=os.path.dirname(os.path.abspath(__file__));s=open(H+'/read234.py').read();exec(s[s.index('def cand'):s.index('X={};G={}')]);D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/q179c50V_k';A='NAWGQPVDFCJKLSTUYZ';M={};B={}
assert not os.path.exists(H+'/../truth235.json')
for k in range(1,9):
    z=np.load(D+f'{k}.jsonl.sx.npz');cut={};F={}
    for l in open(D+f'{k}.jsonl'):
        x=json.loads(l)
        if x['rid'].endswith('_234A#1'): cut[x['group']]=x['meta']['tab'][0][0]-len(x['prompt_ids'])
    for q in cut:
        for a in A:
            for n,v in cand(z[f'{q}_234{a}#1'][cut[q]:]).items(): M.setdefault((n,a),[]).append(float(v.sum()))
N=[n for n,a in M if a=='N'];o={n:{a:float(np.mean(M[n,a])) for a in A} for n in N};json.dump(o,open(H+'/../forecast235.json','w'))
with open(H+'/../forecast235.txt','w') as f:
    for n in N: r=f"{n:3s} {len(M[n,'A'])} texts | order "+' '.join(f'{a}:{o[n][a]:.4g}' for a in sorted(A,key=lambda a:o[n][a])[0:]);print(r);f.write(r+'\n')
    f.write('EQUAL BYTES (192 heads, 3 bit; unseen): least harmful first\n')      # p114: same head count, width and K, only the identities differ
    for n in N: r=f"{n:3s} "+' < '.join(f'{a}:{o[n][a]:.4g}' for a in sorted('JUY',key=lambda a:o[n][a]));print(r);f.write(r+'\n')
