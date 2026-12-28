"""drv207.py [all | dry SPEC..] (container, CPU, about 10 min; step 207): the whole driver of arm V, joint207.py + refill207.py + state207.py, on the harness of test187.py / test179w.py (texts read at run time, not edited): real driver text, refill loop, ledger, all state stores, conversions, checks; stub model, layer steps and attention kernels
  x   arm Y / X's driver and arm V's with the same tables in V's words (K = 8 everywhere), 12 rows, 3 slots: tokens, step records, bytes, KV widths, arrivals, codes, scales and queue of every head at every block end: equal
  v   random paths over (bits, K), 260 heads a step, KV units with them, starts at random K: 3 slots = 12 slots = killed and started again; bytes and widths = verify207.walk at every token; a row that ends by full memory
NOT covered: kernels, captured graph, real prompt pass: test207.py unit and the smokes. The write constants here are arm X's at every K (the stub writes nothing)"""
import os,sys,json,random,subprocess,shutil,time
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,HERE);F7=os.path.join(HERE,'test187.py');_u=open(F7).read();DRV207=os.environ.get('T207_DIR','/tmp/drv207');os.environ['T187_DIR']=DRV207
for _x,_y in((""" "d=S['driver'];M=__import__('refill187' if d=='joint187' else 'refill179w');\"""".strip(),"\"d=S['driver'];M=__import__({'joint187':'refill187','joint207':'refill207'}.get(d,'refill179w'));\""),
    ("\"if d not in('joint179w','joint187'): return M,g\"","\"if d=='joint207': return v207(M,g)\\n    if d not in('joint179w','joint187'): return M,g\"")): assert _u.count(_x)==1,('test187.py has changed',_x);_u=_u.replace(_x,_y)
_q9=open(os.path.join(HERE,'test179.py')).read();_c="_n=__name__;__name__='cpu162c_part'";assert _q9.count(_c)==1
def v207(M,g):
    import state207 as Z,numpy as np;f=Z.constants
    def constants(*a):
        o=f(*a)
        for k in(0,2,4): o[:,:,k]=np.where(np.isfinite(o[:,:,k]),o[:,:,k],o[:,:,8])
        return o
    Z.constants=constants;return M,g
# the stub's prompt pass fills all 8 slots; a head that starts at K keeps the newest K
_p179='''_r("                for n in QN: D[n][r]=torch.randint(0,100,D[n][r].shape,generator=gq).to(D[n].dtype)\\\\n","                for n in QN: D[n][r]=torch.randint(0,100,D[n][r].shape,generator=gq).to(D[n].dtype)\\\\n                if hasattr(S158,'starts'): lo=torch.arange(8)[:,None]<8-torch.tensor(S158.X.k0[32*q:32*q+32])[None];[D[n][r].__setitem__(lo,0) for n in('qps','qvs')]\\\\n")
'''
_nm7,_fl7=__name__,__file__;__name__='test187_part';__file__=F7
_w="_t=open(F3).read()";assert _u.count(_w)==1;_u=_u.replace(_w,_w+";_h='_r(\"+([m_.d[q]';assert _t.count(_h)==1;_t=_t.replace(_h,P179+_h)");P179=_p179
exec(compile(_u,F7,'exec'),globals());__name__,__file__=_nm7,_fl7;W=DRV207      # the harness has a W, W0 of its own
import verify207 as V7,numpy as np
def tov(S,k0,rnd=None):
    """tables with "m" -> "v": K = 8, or random steps down"""
    S=json.loads(json.dumps(S));S.update(driver='joint207',k0=k0,cells='cells_all.npz' if rnd else S['cells']);r=random.Random(7);c=lambda w,k:K.c(w)+264*(k-8)
    for x in S['rows']:
        m=x['meta'];s=[(8,k) for k in k0];p=len(x['prompt_ids'])
        for n,e in m['tab']:
            g=e.pop('m',None)
            if not rnd: g and e.update(v=[[w,8,h] for w,h in g]);continue
            mv={}
            for a in r.sample(range(768),260):
                o=[(w,k) for w in(8,6,4,3,2) for k in(0,2,4,8) if (w<s[a][0] or w==s[a][0] and k<s[a][1]) and c(w,k)<c(*s[a])]
                if o: w,k=r.choice(o[:8]) if r.random()<.8 else r.choice(o);mv.setdefault((w,k),[]).append(a);s[a]=(w,k)
            if mv: e['v']=sorted([[w,k,h] for (w,k),h in mv.items()],reverse=True)
        if rnd and m['M']<1<<40: m['tab']=[t for t in m['tab'] if t[0]<512];w=V7.walk(m['tab'],k0,p,p+x['n_end'],1<<40,False);m['M']=max([w[n][0] for n in w if n<512]+[K.UB+K.WIN+K.kvb(p//128,[4]*64)])+1000
    return S
def all207():
    H=__import__('hashlib').sha256(b''.join(open(HERE+'/'+f,'rb').read() for f in('joint207.py','refill207.py','state207.py','drv207.py'))).hexdigest();fail=0
    if not(os.path.exists(W+'/src') and open(W+'/src').read()==H): assert W==DRV207 and os.path.basename(W).startswith('drv207');shutil.rmtree(W,ignore_errors=True);os.makedirs(W);open(W+'/src','w').write(H)
    B=build();y=spec(B['d']);k0=[random.Random(3+i).choice((0,2,4,8)) for i in range(768)];v=tov(y,k0,True);[json.dump(s,open(f'{W}/{k}.json','w')) for k,s in(('y',y),('x',tov(y,[8]*768)),('v',v),('w',dict(v,mf=12)))];V=dict(os.environ,OMP_NUM_THREADS='4',MKL_NUM_THREADS='4');V.pop('RF_SAVE',None);J=[];R=[]
    def go(k,s,o,d,want=0,**e): os.path.exists(f'{W}/{o}.jsonl.{d}.json') or J.append((k,['one',o,f'{W}/{s}.json',f'{W}/{o}.jsonl'],want,e))
    go('y','y','y','hc');go('x','x','x','hc');go('v','v','v','hc');go('vb','w','vb','hc');go('vc0','v','vc','hc0',9,CPU162_KILL='900',RF_SAVE=W+'/keep');go('vc1','v','vc','hc',RF_SAVE=W+'/keep')
    while J or R:
        for j in list(J):
            if len(R)<5 and not(j[0]=='vc1' and not os.path.exists(f'{W}/vc.jsonl.hc0.json')): J.remove(j);R.append((subprocess.Popen([sys.executable,'-u',os.path.join(HERE,'drv207.py'),*j[1]],stdout=open(f'{W}/{j[0]}.log','w'),stderr=subprocess.STDOUT,env=dict(V,**j[3])),j))
        for q,j in list(R):
            if q.poll() is not None:
                R.remove((q,j))
                if q.returncode!=j[2]: fail+=1;J[:]=[a for a in J if not(j[0]=='vc0' and a[0]=='vc1')];print('[drv207] FAIL',j[0],'\n'+'\n'.join(l[:900] for l in open(f'{W}/{j[0]}.log').read().splitlines()[-14:]),flush=True)
        time.sleep(1)
    if fail: print('[drv207] FAIL');sys.exit(1)
    J_=lambda k:json.load(open(f'{W}/{k}.jsonl.hc.json'));N=lambda k,n:np.load(f'{W}/{k}.jsonl.{n}.npz',allow_pickle=True);rd=lambda k:[json.loads(l) for l in open(f'{W}/{k}.jsonl')]
    same=lambda a,b,n:[(n,k) for k in N(a,n).files if N(a,n)[k].dtype.kind not in 'OUS' and not np.array_equal(N(a,n)[k],N(b,n)[k],equal_nan=N(a,n)[k].dtype.kind in 'fc')]
    bad=sum((same('y','x',n) for n in('j107','w179','s159','u164','loss')),[])+['head codes']*(J_('y')!=J_('x'))+[(i,q) for i,(a,b) in enumerate(zip(rd('y'),rd('x'))) for q in('gen','st') if a[q]!=b[q]];fail+=bool(bad);print(f"[drv207] x: K = 8 everywhere against arm X's driver, 12 rows, {len(J_('y'))} block ends, 768 heads each:",'the same PASS' if not bad else f'FAIL {bad[:8]}',flush=True)
    for k in('vb','vc'): bad,n,nz,*_=cmp(f'{W}/v.json',f'{W}/v.jsonl',f'{W}/{k}.jsonl');bad+=[] if J_('v')==J_(k) else ['head codes'];a=[sorted(map(tuple,N(q,'s207')['steps'].tolist())) for q in('v',k)];bad+=['steps']*(a[0]!=a[1]);fail+=bool(bad);print(f"[drv207] v: 3 slots = {dict(vb='12 slots',vc='killed and started again')[k]}, {n} states and caches, {nz} record arrays:",'the same PASS' if not bad else f'FAIL {bad[:8]}',flush=True)
    t=0;q=N('v','j107');z=N('v','w179');sp=json.load(open(W+'/v.json'));st=N('v','s207')
    for i,x in enumerate(sp['rows']):
        p=len(x['prompt_ids']);la=int(q['last'][i]);w=V7.walk(x['meta']['tab'],sp['k0'],p,p+x['n_end'],x['meta']['M'],False)
        for n in range(p+1,la+1): t+=1;assert q['ledger'][i,n]==w[n][0]<=x['meta']['M'] and q['pw'][i,n,:3].tolist()==w[n][2],(i,n,int(q['ledger'][i,n]),w[n])
        assert not z['full'][i] or la==max(w)
    print(f"[drv207] v: bytes and KV widths = verify207.walk at {t} row-tokens; {len(st['steps'])} steps of heads, options reached {len({tuple(a[3:]) for a in st['steps'].tolist()})}, entries written out at steps {int(st['evicted'])}; rows ended by full memory {int((z['full']>0).sum())}: PASS",flush=True)
    for k in('x','v'): [print(l[:500]) for l in open(f'{W}/{k}.log').read().splitlines() if l.startswith('[s207]') or 'CHECKS' in l]
    print('[drv207]','FAIL' if fail else 'ALL PASS');sys.exit(bool(fail))
if __name__=='__main__':
    m=sys.argv[1:] or ['all']
    if m[0]=='one': onew(*m[1:4])
    elif m[0]=='dry1': dry9(m[1])
    elif m[0]=='dry': [subprocess.run([sys.executable,'-u',__file__,'dry1',f],check=True) for f in m[1:]]
    else: all207()
