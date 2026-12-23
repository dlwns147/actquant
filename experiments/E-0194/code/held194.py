"""held194.py: was the right answer already proposed in the thinking before the forced close? E-0193 step 5 texts (FP16 state F3, 7 MB RSR) wrong naturally, right when forced. Proposal = the expression right after 'answer is / answer: / \\boxed{ / answer =' ; compared with the gold as normalised text. Control: gold of another item"""
import json,re,numpy as np
from transformers import AutoTokenizer
B='/SSD/actquant_rloop';E=f'{B}/E-0193';T=AutoTokenizer.from_pretrained(f'{B}/models/q35_4b_w4awqclipstd_bf16');J=lambda f:[json.loads(l) for l in open(f)]
nz=lambda s:re.sub(r'\\(text|mathrm|left|right|displaystyle|dfrac|tfrac|,|;|!| )',lambda m:'\\frac' if 'frac' in m[0] else '',str(s)).replace('$','').replace('*','').replace(' ','').replace('{,}','').strip('.,;:')
P=re.compile(r'(?:answer(?: is| =|:| should be| would be| must be)[:\s$*]*|\\boxed\{)(.{1,80})',re.I|re.S)
def props(t,g): return [(m.start(),nz(m[1][:len(g)*2+40]).startswith(nz(g)) and not re.match(r'[\d./]',nz(m[1])[len(nz(g)):][:1] or ' ')) for m in P.finditer(t)]
for a in('F3','RSR'):
    n={u['id']:float(u['value'])>0 for u in J(f'{E}/res/pu_dn{a}_math.jsonl')};c={u['id']:float(u['value'])>0 for u in J(f'{E}/res/pu_dc{a}_math.jsonl')};X=[r for r in J(f'{E}/res/rows_dc{a}_math.jsonl') if c[r['id']] and not n[r['id']]];GO=[r['gold'] for r in X];o=[]
    for i,r in enumerate(X):
        k=r['gen_ids'].index(248069);t=T.decode(r['gen_ids'][:k]);q=props(t,r['gold']);w=props(t,next(g for g in GO[i+1:]+GO if nz(g)!=nz(r['gold'])));L=len(t);f=[p for p,z in q if z]
        o.append((len(q),len(f),bool(q) and q[-1][1],f[0]/L if f else np.nan,sum(z for _,z in w)>0,len(r['gen_ids'])-k,np.mean([z for _,z in q]) if q else np.nan))
    o=np.array(o,float);h=o[:,1]>0;print(a,'rescued',len(o),'| any answer proposed',int((o[:,0]>0).sum()),'| right answer proposed before the close',int(h.sum()),'(another item\'s gold:',int(o[:,4].sum()),') | last proposal is the right one',int(o[:,2].sum()),'| first right proposal at share of the thinking, quartiles',np.nanpercentile(o[:,3],[25,50,75]).round(2),'| right proposals per text',np.median(o[h,1]),'| tokens after close median: held',np.median(o[h,5]),'not held',np.median(o[~h,5]) if (~h).any() else None)
    m=[i for i in range(len(X)) if not h[i]][:3]
    for i in m: k=X[i]['gen_ids'].index(248069);print('   not found:',X[i]['gold'],'|',T.decode(X[i]['gen_ids'][k-90:k]).replace('\n',' / ')[-260:])
