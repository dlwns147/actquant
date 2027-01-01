"""reach401.py (host; step 401, Claude's reach rule of round i35; written and run BEFORE any output of mk401.py's arms): if the falling state buys REACH only, then for a fixed state width w
   right(Og) - right(w) = ended-right rate x share of the UNCOMPRESSED model's texts of the same items (its two saved lengths, meta len1, len2) that end inside (T_w, T_og], T = last token the byte ledger allows
Ended-right rate .97 (both arms, all earlier tables). Cells u50 (8K), r50 (4K). Interval of the prediction: items resampled. HOLDS for a cell if the measured gap's 95 % interval holds the prediction; holds in all eight = reach explains the falling state; a measured gap above the prediction = the falling state keeps content too. Writes reach401.json"""
import json,numpy as np,mk391c as B
K9,V=B.K9,B.V;g=np.random.default_rng(0);out={}
def T(y): m=y['meta'];p=len(y['prompt_ids']);return max(V.walk(m['tab'],p,p+y['n_end'],m['M'],False,True))-p+1
for c in('u50','r50'):
    L={};og={};memo={}
    def reach(y):
        k=(json.dumps(y['meta']['tab']),len(y['prompt_ids']),y['n_end'],y['meta']['M'])
        if k not in memo: memo[k]=T(y)
        return memo[k]
    for y in json.load(open(f'{K9.SP}/q179{c}Og0.json'))['rows']: i=y['rid'].split('_')[0];L[i]=[y['meta'][k] for k in('len1','len2') if y['meta'].get(k)];og[i]=reach(y)
    n=sorted(L);print(c,'items with a saved uncompressed length',sum(bool(L[i]) for i in n),'of',len(n),'| ended by Og\'s reach %.3f'%np.mean([np.mean([l<=og[i] for l in L[i]]) for i in n if L[i]]),'mean reach Og',int(np.mean(list(og.values()))))
    for a in(['O4','O5','O6','O8'] if c=='r50' else ['O4','Oc','O6','O8']):
        r={y['rid'].split('_')[0]:reach(y) for y in json.load(open(f'{K9.SP}/q179{c}{a}0.json'))['rows']};d=np.array([97*np.mean([r[i]<l<=og[i] for l in L[i]]) for i in n if L[i]]);b=[d[g.integers(len(d),size=len(d))].mean() for _ in range(10000)];out[c+a]=[float(d.mean()),*map(float,np.percentile(b,[2.5,97.5]))];print(c,a,'mean reach',int(np.mean(list(r.values()))),'predicted Og - it %+.1f [%.1f, %.1f]'%tuple(out[c+a]))
json.dump(out,open('reach401.json','x'))
