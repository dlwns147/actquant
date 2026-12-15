import json,glob,random,hashlib,re,os
S='/SSD/actquant_rloop/'
st=json.load(open(S+'E-0118/items/strata118.json'))['items']
ex={}
def ids_of(o):
    r=set()
    if isinstance(o,dict):
        for k,v in o.items():
            if k=='id' and isinstance(v,str): r.add(v)
            else: r|=ids_of(v)
    elif isinstance(o,list):
        for v in o: r|= ({v} if isinstance(v,str) and '|' in v else ids_of(v))
    return r
files=[]
for g in ['E-0*/items/*.json','E-0*/items_*/*.json','E-0128/p*/items/*.json','E-0132/p5/items.json','E-0122/p1/items_sel.json','E-0105/results/items*.json']: files+=glob.glob(S+g)
files=[f for f in files if 'strata118' not in f and 'screen118' not in f]
allx=set()
for f in files:
    try: i=ids_of(json.load(open(f))); assert len(i)<=300 or 'e137_math240' in f
    except Exception as e: print('skip(pool-sized)',f); continue
    print(f.replace(S,''),len(i)); allx|=i
print('excluded',len(allx))
pool=[x for x in st if x['id'] not in allx]
bins=['2-4K','4-8K','8-12K','12-16K']
out=[]
for b in bins:
    p=sorted([x for x in pool if x['bin']==b],key=lambda x:x['id']); print(b,len(p))
    out+= sorted(random.Random(126).sample(p,60),key=lambda x:x['id'])
assert len({x['id'] for x in out})==240
e137={x['id'] for x in json.load(open(S+'E-0132/items/e137_math240.json'))}
assert not ({x['id'] for x in out}&allx) and not ({x['id'] for x in out}&e137)
json.dump(out,open(S+'E-0132/items/p26_math240.json','w'))
print('overlap with excluded 0; sha256',hashlib.sha256(open(S+'E-0132/items/p26_math240.json','rb').read()).hexdigest())
