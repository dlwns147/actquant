"""freshmath194.py: never-used MATH TRAIN problems for step 62b. Pool = E-0120 pool120 (all levels, boxed gold); minus every mathtrain| id or idx found in ANY json/jsonl of any experiment (repo and data store) except pure listings of the whole pool, minus text duplicates of used items. No model output is used to choose. Levels 4, 5; first 200 in pool120's locked order (sha256 of id)"""
import json,re,os,hashlib,collections
RX='/login2-data/leesangjun/SJ/actquant/rloop/experiments';DS='/data-store1/leesangjun/SSD/SJ/actquant_rloop'
PO=json.load(open(f'{RX}/E-0120/results/gs15/items/pool120.json'));P={x['id']:x for x in PO};BI={str(x['idx']):x['id'] for x in PO}
print(len(P),collections.Counter(x.get('level') for x in PO));print({k:str(v)[:60] for k,v in PO[0].items()})
A=re.compile(rb'mathtrain\|[a-z_&]+\|\d+');B=re.compile(rb'"(?:idx|index)": ?"?(3\d{5})\b|\b(?:s2)?m(3\d{5})\b');used=set();lst=[]
def walk(r):
    o=[]
    for root,ds,fs in os.walk(r): o+=[os.path.join(root,f) for f in fs if f.endswith(('.json','.jsonl')) and not os.path.islink(os.path.join(root,f))]
    return o
def scan(p):
    s=set()
    try:
        with open(p,'rb') as h:
            t=b''
            while 1:
                b=h.read(1<<24)
                if not b: break
                b=t+b;s|={x.decode() for x in A.findall(b)}|{BI[y] for x in B.findall(b) for y in((x[0] or x[1]).decode(),) if y in BI};t=b[-200:]
    except OSError as e: return p,None
    return p,s&set(P)
import multiprocessing as mp
with mp.Pool(32) as q:
    R=[f'{r0}/{e}/{x}' for r0 in(RX,DS) for e in sorted(os.listdir(r0)) if e.startswith('E-') and os.path.isdir(f'{r0}/{e}') for x in os.listdir(f'{r0}/{e}')]
    fs=[r for r in R if os.path.isfile(r) and r.endswith(('.json','.jsonl'))]+[f for l in q.imap_unordered(walk,[r for r in R if os.path.isdir(r)]) for f in l];print(len(fs),'files',flush=True)
    for p,s in q.imap_unordered(scan,fs,chunksize=4):
        if s is None: print('UNREADABLE',p);continue
        if 'pool120' in os.path.basename(p): lst.append((p,len(s)))
        else: used|=s
norm=lambda s:re.sub(r'\s+',' ',s.strip().lower());ut={norm(P[i]['user']) for i in used}
F=[x for x in PO if x['id'] not in used and norm(x['user']) not in ut];print('used',len(used),'fresh',len(F),collections.Counter(x['level'] for x in F));print('listings skipped',lst[:6])
S=sorted((x for x in F if str(x['level'])[-1] in '45'),key=lambda x:int(x['idx']))[:200];print('chosen',len(S),collections.Counter(x['level'] for x in S))
json.dump(S,open(f'{DS}/E-0194/MATH_FRESH194.json','w'));print(hashlib.sha256(json.dumps([x['id'] for x in S]).encode()).hexdigest()[:16])
