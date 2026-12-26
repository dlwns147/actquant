"""scan147.py (host, CPU job; step 147): the use scan of step 140 (panel140/build/scan140c.py: MATH ids and problem texts in every .json / .jsonl of the project) brought up to now: every file it did not read or that changed since, files behind links (it left links out), panel140 itself, the parked records and the KV track's old records (qtopics E-0572, E-0573) -> panel147/build/new.jsonl [path, ids and T<text hash>, bytes]
rest: only the last four folders (the home folder is not mounted on the CPU nodes: run on the login node, one process) -> new_rest.jsonl"""
import os,sys,json,time,re,multiprocessing as mp
P='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/';B0=P+'panel140/build/';O=P+'panel147/build/';sys.dont_write_bytecode=True;sys.path.insert(0,B0)
import scan140 as Z
class Many:
    def __init__(s,*p): s.p=[re.compile(x) for x in p]
    def findall(s,b): return [m for x in s.p for m in x.findall(b)]
Z.S=Many(*[rb'"%s": ?"((?:[^"\\]|\\.){15,8000})"'%k for k in(b'user',b'problem',b'question',b'prompt')])
Z.I3=Many(rb'"idx": ?"?(3\d{5})()\b',rb'"index": ?"?(3\d{5})()\b',rb'm(3\d{5})()\b');Z.T=re.compile(rb'math\|(\d{1,4})\b')
ROOT=[Z.RX,Z.DS,'/login2-home/leesangjun/actquant_rloop_parked','/login2-data/leesangjun/SJ/actquant_rloop_parked']+[f'/login2-data/leesangjun/SJ/qtopics/qtopics/experiments/E-057{k}' for k in(2,3)]
def go(p): return (p,[],'downloaded corpus, not read') if '/helmet_data/' in p or '/livecodebench_data/' in p else Z.scan(p)
if __name__=='__main__':
    rest=sys.argv[1:]==['rest'];RT=ROOT[2:] if rest else ROOT;OUT=O+('new_rest.jsonl' if rest else 'new.jsonl')
    t0=time.time();DN={json.loads(l)[0] for k in range(3) for l in open(B0+f'done_{k}.jsonl')};T1=min(os.path.getmtime(B0+f'list_{k}.json') for k in range(3))-900;fl={};n=0;dead=[]
    for r in RT:
        if not os.path.isdir(r): print('no folder',r);continue
        for d,ds,fs in os.walk(r,followlinks=True):
            ds[:]=[x for x in ds if not(d==r and r in ROOT[:2] and not x.startswith('E-')) and not(os.path.islink(d+'/'+x) and os.path.realpath(d+'/'+x).startswith((Z.RX,Z.DS))) and x!='panel147']
            for f in fs:
                if not f.endswith(('.json','.jsonl')): continue
                p=d+'/'+f;n+=1
                try: s=os.stat(p)
                except OSError: dead.append(p);continue
                if p not in DN or s.st_mtime>T1: fl.setdefault(os.path.realpath(p),(s.st_size,p))
    v=sorted(fl.values());print('files in all',n,'| to read',len(v),round(sum(s for s,_ in v)/1e9,2),'GB | dead links',len(dead),dead[:3],'| listed in',round(time.time()-t0),'s',flush=True);bad=[]
    with mp.Pool(1 if rest else 8) as q,open(OUT+'.part','w') as f:
        for p,s,m in q.imap_unordered(go,[p for _,p in v],chunksize=1):
            if s is None: bad.append((p,m))
            f.write(json.dumps([p,s,m])+'\n')
    os.replace(OUT+'.part',OUT);print('SCAN DONE unreadable',len(bad),bad[:5],round(time.time()-t0),'s')
