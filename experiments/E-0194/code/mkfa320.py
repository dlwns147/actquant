"""mkfa320.py check | main [--dry]  (host, numpy + tokenizers): FORCED-ANSWER reading of KOR-Bench logic at cap .50 (owed 3, 6; review 1230-2145 D3). Reader: readfa320.py
 check  -> specs/chkfa320.json (vLLM, vfa320.py): UNCOMPRESSED model, its own saved thinking cut at its own close, forced close (two strings) + answer, 2 new seeds, up to 2,048 answer tokens
 main   -> needs b/freeze_fa320.json (readfa320.py check). Writes, for each item of the 208 and 2 answer seeds:
             ufa320 (vLLM) the uncompressed model on ITS OWN text up to L;  q179f{a}{b}{X,G}fa320 (our engine, hist / t_b as step 246): X and G with their own saved state / KV schedule (meta.tab, M, menu, codec, window: copied, unchanged),
             a = on each arm's OWN saved text, b = on the UNCOMPRESSED text (main reading)
 L (new tokens of thinking kept, one a item, same for U, X, G and for a and b) = min(own close of thinking of U, X, G (a text that never closed: its length), reach of X under its cap - reserve - close, the same of G)
 G = arm G of step 306 (fill write rule + prices under fill, cap - 3,840 B), NOT the GGA+PW arm of settings.json
 Every answer seed = item seed + 7919 k (k = 1, 2); sampler T 1, top-k 20, top-p .95 (vLLM) = engine 'prod' sampler, as the saved runs
 setcheck.py takes only names q179[abc]NN?N of the main comparison (it refuses the step 306 specs too): here instead the head and every row's tab / M / prompt / cap are asserted equal to the saved 306 specs. Never replaces a file"""
import json,sys,os,numpy as np,mk179 as K9
from verify179 import walk as walk_m
from verify207 import walk as walk_v
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';B=D+'E-0194/b/';SP=D+'E-0191/specs/';TE=248069
CLOSE=dict(plain='</think>\n\n',said='\nTime is up. I will now give my final answer.\n</think>\n\n')
def lines(f):
    """rows of a saved output, one line parsed at a time. st (5 numbers a token) as a float32 array: as Python lists a token took 282 B, a 16K arm .8 GB, and a reader that holds replay + original of two arms 3 GB: on 01-02 it filled this login node's share for two hours and cut the user's connection. The process may not take more than 2 GB (MemoryError instead of a stalled node): more goes to scripts/cpu_job.sh"""
    import resource
    if resource.getrlimit(resource.RLIMIT_DATA)[0] in(-1,resource.RLIM_INFINITY) and 'SLURM_JOB_ID' not in os.environ and not os.path.exists('/dev/nvidia0'): resource.setrlimit(resource.RLIMIT_DATA,(2<<30,resource.getrlimit(resource.RLIMIT_DATA)[1]))
    o=[]
    for l in open(f):
        q=json.loads(l)
        if q.get('st'):
            try: q['st']=np.asarray(q['st'],np.float32)
            except ValueError: pass
        o.append(q)
    return o
def tok():
    import tokenizers;return tokenizers.Tokenizer.from_file(D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json')
def arm(a):
    """-> head of the arm, {item: (spec row, saved gen)}"""
    H=None;o={}
    for c in '486':
        n=f'q179kl{c}{a}';d=json.load(open(SP+n+'.json'));h={k:v for k,v in d.items() if k not in('rows','mf')};assert H in(None,h),('heads differ',n);H=h
        G={q['rid']:q for q in lines(B+n+'.jsonl')};assert len(G)==len(d['rows'])
        for r in d['rows']:
            q=G[r['rid']];assert q['prompt_ids']==r['prompt_ids'] and q['seed']==r['seed'] and r['meta']['res']=='NONE' and not r['hist'] and r['meta']['item'] not in o;o[r['meta']['item']]=(r,q['gen'])
    assert H['cells']=='cells_all.npz' and H['kv2']=='signed' and H['kvsign']==1 and H['driver']==dict(X='joint187',G='joint300')[a] and len(o)==208
    return H,o
def uncompressed(I):
    U={q['id']:q for q in lines(B+'ref306b_T1.jsonl') if q['level']=='logic'};assert all(U[i]['stopped'] and TE in U[i]['gen'] for i in I);return {i:U[i] for i in I}
def walk(H,m,a,p,T):
    """-> last cached position that fits the cap, at most p + T (the table's entries stand at multiples of 128, so the bytes are constant in between)"""
    assert all(n==p or n%128==0 for n,_ in m['tab']);W=walk_m(m['tab'],p,p+T,m['M'],False,every=False) if a=='X' else walk_v(m['tab'],H['k0'],p,p+T,m['M'],False,every=False);return min((max(W)//128+1)*128-1,p+T)
def close_ids(T,prefix,kind):
    nl=not T.decode(prefix[-4:]).endswith('\n');o=T.encode(('\n' if nl and kind=='plain' else '')+CLOSE[kind],add_special_tokens=False).ids;assert o.count(TE)==1;return o
def put(name,d,dry):
    f=SP+name+'.json';assert not os.path.exists(f),f+' is on file'
    if not dry:
        with open(f,'x') as h: json.dump(d,h)
    print(f,len(d['rows']),'rows','(dry: not written)' if dry else 'written')
def check(dry):
    T=tok();_,X=arm('X');I=sorted(X);U=uncompressed(I);R=[]
    for i in I:
        u=U[i];assert u['prompt_ids']==X[i][0]['prompt_ids'];pre=u['gen'][:u['gen'].index(TE)]
        for s in CLOSE:
            h=pre+close_ids(T,pre,s)
            for k in(1,2): R.append(dict(rid=f'{i}|{s}|{k}',prompt_ids=u['prompt_ids']+h,seed=u['seed']+7919*k,max=2048))
    n=sum(len(r['prompt_ids']) for r in R);print(f'check: {len(R)} requests, prompt + forced tokens {n/1e6:.2f} M ({n/2e6:.2f} M distinct with the prefix cache), longest with answer {max(len(r["prompt_ids"])+r["max"] for r in R)}')
    put('chkfa320',dict(rows=R),dry)
def main(dry,plain_only_for_dry=None):
    T=tok()
    if os.path.exists(B+'freeze_fa320.json'): F=json.load(open(B+'freeze_fa320.json'));assert F['valid'] or dry,('the check failed: no main reading',F);kind,res=F['close'],F['reserve']
    else: assert dry,'no freeze_fa320.json: run the check stage and readfa320.py check first';kind,res='plain',1024;print('NOT FROZEN: dry run with the plain close and reserve 1024, for the distribution of L only')
    A={a:arm(a) for a in 'XG'};I=sorted(A['X'][1]);assert I==sorted(A['G'][1]);U=uncompressed(I);S=max(len(T.encode(n+CLOSE[kind],add_special_tokens=False).ids) for n in('','\n'))
    L={};why={};close={}
    for i in I:
        c=dict(U=U[i]['gen'].index(TE));lim={}
        for a in 'XG':
            r,g=A[a][1][i];p=len(r['prompt_ids']);assert r['prompt_ids']==U[i]['prompt_ids'];c[a]=g.index(TE) if TE in g else len(g)
            lim[a]=walk(A[a][0],r['meta'],a,p,r['n_end'])-p
        assert A['G'][1][i][0]['meta']['M']==A['X'][1][i][0]['meta']['M']-3840 and A['G'][1][i][0]['seed']==A['X'][1][i][0]['seed']==U[i]['seed']
        cand=dict({'close '+a:v for a,v in c.items()},**{'reach '+a:lim[a]-res-S for a in 'XG'});why[i]=min(cand,key=cand.get);L[i]=cand[why[i]];close[i]=c;assert L[i]>=1,(i,cand)
    cls={i:'4K' if len(U[i]['gen'])<=4096 else '8K' if len(U[i]['gen'])<=10240 else '16K' for i in I}
    def dist(J,v): return 'none' if not J else f'n {len(J)}, min {min(v[i] for i in J)}, 10/25/50/75/90 % {np.percentile([v[i] for i in J],[10,25,50,75,90]).round().astype(int).tolist()}, max {max(v[i] for i in J)}, mean {np.mean([v[i] for i in J]):.0f}'
    print(f'\nreserve {res}, close "{kind}" ({S} tokens at most)\nL      all: {dist(I,L)}')
    for c in('4K','8K','16K'): print(f'L      {c:3}: {dist([i for i in I if cls[i]==c],L)}')
    cu={i:close[i]['U'] for i in I};fr={i:L[i]/max(cu[i],1) for i in I};print(f"U's close  : {dist(I,cu)}")
    print('L is set by:',{k:sum(v==k for v in why.values()) for k in sorted(set(why.values()))})
    print(f"L = U's close in {sum(L[i]==cu[i] for i in I)} items; L / U's close: under .5 in {sum(v<.5 for v in fr.values())}, .5 to .9 in {sum(.5<=v<.9 for v in fr.values())}, .9 to 1 in {sum(.9<=v<1 for v in fr.values())}; median {np.median(list(fr.values())):.3f}")
    rows=[];files={}
    for v in 'ab':
        for a in 'XG':
            R=[]
            for i in I:
                r,g=A[a][1][i];p=len(r['prompt_ids']);pre=(g if v=='a' else U[i]['gen'])[:L[i]];assert len(pre)==L[i] and TE not in pre;h=pre+close_ids(T,pre,kind);n=len(h)+res
                z=walk(A[a][0],r['meta'],a,p,n);assert z==p+n,('the row would end by full memory',i,a,v,z-p,n)
                for k in(1,2):
                    m=dict(r['meta'],len0=n,last=p+n,fa=[v,k,L[i]],label='fa320');R.append(dict(r,rid=f"{r['group']}_fa320{a}{v}{k}",hist=h,t_b=len(h),n_end=n,seed=r['seed']+7919*k,meta=m))
                    assert m['tab']==r['meta']['tab'] and m['M']==r['meta']['M']
            files[f'q179f{v}a{a}fa320']=dict(A[a][0],mf=100,rows=R)
    for i in I:
        pre=U[i]['gen'][:L[i]];h=pre+close_ids(T,pre,kind)
        for k in(1,2): rows.append(dict(rid=f'{i}|b|{k}',prompt_ids=U[i]['prompt_ids']+h,seed=U[i]['seed']+7919*k,max=res))
    print('\nforced + answer tokens (answer taken as 450): '+', '.join(f"{n} {sum(x['t_b']+450 for x in d['rows'])/1e6:.2f} M" for n,d in files.items())+f"; vLLM prompt tokens {sum(len(r['prompt_ids']) for r in rows)/2e6:.2f} M distinct")
    for n,d in files.items(): put(n,d,dry)
    put('ufa320',dict(rows=rows),dry)
if __name__=='__main__':
    assert sys.argv[1] in('check','main') and sys.argv[2:] in([],['--dry']);globals()[sys.argv[1]]('--dry' in sys.argv)
