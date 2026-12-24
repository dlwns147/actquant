"""score56.py FILE...: steps 56 (and 48, 43 as a check): answers after </think> by kind of break: bare quote inside the explanation, comma before solution missing, no solution part, raw new line in the string, other; right = strict JSON with every cell right. Text = mean of 2 seeds, bootstrap over texts against N"""
import json,re,sys,os,collections,numpy as np
from transformers import AutoTokenizer
B='/SSD/actquant_rloop/E-0194/b/';T=AutoTokenizer.from_pretrained('/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16');n_=lambda s:re.sub(r'[^a-z0-9]','',str(s).lower())
def ok(o,g):
    try: return all(n_({n_(k):v for k,v in o['solution'][f'House {r[0]}'].items()}.get(n_(c),''))==n_(v) for r in g['rows'] for c,v in zip(g['header'][1:],r[1:]))
    except Exception: return False
def kind(r):
    if not r['stopped']: return 'cut'
    s=T.decode(r['gen'][r['t_b']:],skip_special_tokens=False).replace('<|im_end|>','').strip();x=s[s.find('{'):s.rfind('}')+1]
    try: o=json.loads(x);return 'right' if ok(o,r['meta']['gold']) else 'no solution' if 'solution' not in o else 'cells'
    except json.JSONDecodeError as z:
        try: json.loads(re.sub(r'"(\s*\n\s*"solution")',r'",\1',x,1));return 'comma'
        except json.JSONDecodeError: q=x.find('"solution"');return ('quote' if 'delimiter' in z.msg else 'raw line' if 'control' in z.msg else 'other') if q<0 or z.pos<q-3 else 'other'
KD=('right','quote','comma','no solution','raw line','cells','other','cut');V={}
for f in sys.argv[1:]:
    if not os.path.exists(B+f+'.jsonl.info.json'): print('missing',f);continue
    for r in map(json.loads,open(B+f+'.jsonl')): V.setdefault(r['meta']['arm'],{}).setdefault(r['group'],[]).append([100.*(kind(r)==k) for k in KD])
V={a:{k:np.mean(x,0) for k,x in v.items()} for a,v in V.items()};K=sorted(set.intersection(*[set(v) for v in V.values()]));Z={a:np.array([v[k] for k in K]) for a,v in V.items()};j=np.random.default_rng(0).integers(0,len(K),(10000,len(K)));b='N' if 'N' in Z else list(Z)[0];print(len(K),'texts')
Z={a:np.concatenate([z,z[:,[1]]+z[:,[4]]],1) for a,z in Z.items()};KD=(*KD,'string breaks')
for a in Z: print(f'{a:5}',dict(zip(KD,Z[a].mean(0).round(1).tolist())))
for a in Z:
    if a!=b: d=Z[a]-Z[b];print(f'  {a} - {b}',{k:'%+.1f [%.1f, %.1f]'%(d[:,i].mean(),*np.percentile(d[j][:,:,i].mean(1),(2.5,97.5))) for i,k in enumerate(KD) if i in(0,1,3,4,8)})
