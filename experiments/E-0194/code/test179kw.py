"""test179kw.py (container, CPU): joint179w (state path 8 > 6 > 4 > 3 > 2) on the packed KV store = on the BF16 arena, and the light end check of full179k.py held against deepcopy at every call. The harness of test179w.py (part d: every head through random served widths, one row that ends by full memory; part c: straight to the A2 widths), 3 slots, KVSIGN as the environment says; T179KW_ROWS=1,3,7,10: only these rows (7 and 10 are the capped ones)
usage: T179_DIR=.. test179kw.py [d] [c]   |   test179kw.py q ARM..: test179k.py's `run ARM` with refill179kq's end check on in both runs (BF16 and packed), compared with deepcopy
NOT covered: kernels, captured graph, memory: the smoke on a card"""
import os,sys,json,glob,subprocess
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,HERE);A1=sys.argv[1:2];_f0=os.path.abspath(__file__)
def light(): import full179k as F,atexit;os.environ['FULL179_CHECK']='1';F.on();atexit.register(lambda:print(f'[full179k] {F.n[0]} copies, {F.n[1]} compared with deepcopy: same',flush=True))
if os.environ.get('T179KW_Q') or A1==['q']:      # test179k.py whole, its children come back here with T179KW_Q
    if A1==['q']: os.environ['T179KW_Q']='1';sys.argv[1]='run'
    else: light()
    _t=os.path.join(HERE,'test179k.py');exec(compile(open(_t).read(),_t,'exec'),globals());sys.exit()
_t=os.path.join(HERE,'test179w.py');_s=open(_t).read();_c=_s[:_s.rindex("if __name__=='__main__':")];PK=os.environ.get('T179_PK')=='1'
if PK: assert _c.count('import refill179w as M;')==1;os.environ['RF_BASE']='refill179w.py';_c=_c.replace('import refill179w as M;','import refill179k as M;')
if A1==['one']:
    import test179k as T9
    if PK: T9.shim()
    light();exec(compile(_c,_t,'exec'),globals());onew(*sys.argv[2:5]);sys.exit()
P_=sys.argv[1:] or ['d'];exec(compile(_c,_t,'exec'),globals());os.makedirs(W,exist_ok=True);B=build();Q=[];fail=0
for k in P_:
    if os.environ.get('T179KW_ROWS'): B[k]['rows']=[B[k]['rows'][int(i)] for i in os.environ['T179KW_ROWS'].split(',')]      # a call lasts 15 min at most, the packed run makes about one step a second
    json.dump(B[k],open(f'{W}/{k}.json','w'))
    for v in 'bk': o=f'{W}/{k}_{v}.jsonl';[os.remove(z) for z in glob.glob(o+'*')];Q.append((k,v,o,subprocess.Popen([sys.executable,'-u',_f0,'one',k,f'{W}/{k}.json',o],stdout=open(o+'.log','w'),stderr=subprocess.STDOUT,env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',T179_PK=str(int(v=='k'))))))
    for x in Q[-2:]:      # one part after the other: 2 processes x 2 threads
        if x[3].wait(): fail+=1;print('[test179kw] FAIL',*x[:2],'\n'+'\n'.join(l[:900] for l in open(x[2]+'.log').read().splitlines()[-22:]),flush=True)
        else: [print('  ',x[0],'packed' if x[1]=='k' else 'BF16 ',l[:330],flush=True) for l in open(x[2]+'.log').read().splitlines() if l.startswith(('[pkv179k]','[full179k]','[test179w]','[w179] KVSIGN')) or 'CHECKS' in l or 'check pkv179k' in l]
    if fail: break
    o=[f'{W}/{k}_{v}.jsonl' for v in 'bk'];bad,n,nz,le,_=cmp(f'{W}/{k}.json',*o);h=[json.load(open(z+'.hc.json')) for z in o];bad+=[] if h[0]==h[1] else ['head codes'];t=0;q=np.load(o[1]+'.j107.npz')
    for r,x in enumerate(B[k]['rows']):
        w=walkm(x)
        for m in range(len(x['prompt_ids'])+1,int(q['last'][r])+1): t+=1;bad+=[] if q['ledger'][r,m]==w[m][0] and q['pw'][r,m,:3].tolist()==w[m][2] else [('bytes or widths',r,m)]
    fail+=bool(bad);print(f"[test179kw] {k}: joint179w packed = BF16 arena: tokens {le}, {n} states and caches, {nz} record arrays, codes and queue of all heads at {len(h[0])} block ends; bytes and widths = verify179.walk at {t} row-tokens:",'the same PASS' if not bad else f'FAIL {len(bad)} {bad[:6]}',flush=True)
print('test179kw','FAIL' if fail else 'PASS');sys.exit(bool(fail))
