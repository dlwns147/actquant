"""test179w.py (container, CPU): joint179w.py + state179.py + refill179w.py on test179.py's harness (real driver texts, refill loop, ledgers, all state stores, conversions, checks; stub model and kernels). 12 rows, 3 slots unless said
  1  tables with "s" only: joint179w (six stores) = today's joint179: tokens, step records, bytes, crc of both old stores and of the KV after every block, record files; the four new stores stay empty
  2  the same tables with every head sent to its A2 width through the NEW stores: codes, scales, queue of every head after every block, bytes, tokens, loss writes = 1. The factor a write is scaled by: held by the driver itself against x (last layer)
  3  paths: every head goes through random served widths, one step at a time, many heads and KV units a token. At EVERY step what is stored = a fresh coding by the engine's encoder (statecodecs.fit_codes, a call of its own, A2's row weights) of the matrix the head had, codes and scales bit for bit; bytes and KV widths at every token = verify179.walk; 3 slots = 12 slots = killed and started again
  5  joint179f.py (GGA + PW, plan file G79a60 of mkplan179.py): test179.py's static rows with that plan and its bytes: mk179.py check, 3 slots = 12 slots
  4  refused: a width above the present one, a cell not served, a dropped width, two moves at one token
NOT covered: Triton kernels with six stores, captured graph, memory: needs a GPU smoke (run179w.sh)"""
import os,sys,json,random,subprocess,shutil,glob
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,HERE);F1=os.path.join(HERE,'test179.py');W=os.environ.get('T179_DIR','/tmp/test179w');_q=open(F1).read()
a_="_n=__name__;__name__='cpu162c_part'";assert _q.count(a_)==1      # more changes to the stub: crc of the new stores on demand, a crc a head
_q=_q.replace(a_,"""_r("+([m_.d[q] for m_ in S158.X.M] if MD else []) if V2","+([m_.d[q] for m_ in S158.X.M] if MD and not os.environ.get('T179W_OLD') else []) if V2")
_r('                    DIG[f"{it_name(sl,r)}:{n}"]','                    HEADS(S158,W,lay,st,r,f"{it_name(sl,r)}:{n}",MD)\\n                    DIG[f"{it_name(sl,r)}:{n}"]')
"""+a_)
_me=__name__;__name__='test179_part';_file=__file__;exec(compile(_q,F1,'exec'),globals());__name__=_me;__file__=_file;W=os.environ.get('T179_DIR','/tmp/test179w')
import numpy as np;_load=load
MID=[[f'V178w{w}',f'V178cw{w}'] for w in(6,4,3,2)];HC={};ENC=[0,0,{}]
def HEADS(S,W_,lay,st,r,name,MD):
    if W_ is None: return      # static state: one store, its crc is in DIG
    P=[(lay,st),(W_.L,W_.d)]+([(m.L,m.d) for m in S.X.M] if MD else []);o=[]
    if MD and os.environ.get('T179W_OLD'): assert not any(m.d[q][k].any() for m in S.X.M for q in m.d for k in('codes','aux','qp','qv')),'a new store is not empty'
    for q in range(24):
        at=(S.X.at[q][r] if MD else S.X.hb[q][r].int()).tolist()
        for h,k in enumerate(at):
            L,d=P[k][0][q],P[k][1][q];b,c,a,nb,na=L.heads[h];v=zlib.crc32(d['codes'][r,c:c+nb].numpy().tobytes(),b);v=zlib.crc32(d['aux'][r,a:a+na].contiguous().numpy().tobytes(),v)
            for x in('qp','qps','qv','qvs'): v=zlib.crc32(d[x][r][:,h].contiguous().numpy().tobytes(),v)
            o.append(v)
    HC[name]=o
def load(S):
    if S['driver']=='joint179': return _load(S)
    import refill179w as M;d=S['driver'];M.RF.driver=d;M.plan(S);t,F=M.text(d);g=vars(M);g.update(__name__='refill179_driver',__file__=F);exec(compile(t,d,'exec'),g);M.setup(g)
    if d!='joint179w': return M,g
    import torch,statecodecs as SC,packed98 as P,state179 as S9_;f=S9_.convert;pw=S9_.pplan(PT['A2'])
    def convert(eng,sl,r,gr,n,*a):
        hs,w=gr if isinstance(gr,tuple) else (gr,None);st=sl.state['S'];t=int(S9_.d170.TT[r])-1;Q={}
        for x in hs: q,h=divmod(x,32);Q.setdefault(q,[]).append(h)
        X0={q:S9_.own_mat(S9_.stores(st),r,q,t) for q in Q};o=f(eng,sl,r,gr,n,*a);Z=S9_.stores(st)
        for q,hh in Q.items():
            L=Z[1 if w is None else 2+S9_.X.wid.index(w)];L,d_=L[0][q],L[1][q];wt=torch.as_tensor(np.asarray(pw[q][1])).float();FC={}      # one coding of the layer a width, not one a head
            for h in hh:
                b,c,ao,nb,na=L.heads[h];assert w is None or b==w;keep=dict(S9_.d170.CUR);S9_.d170.CUR.update(layer=q,t=t)
                try:
                    if b not in FC: FC[b]=SC.fit_codes(X0[q][None],torch.full((32,),b),wt,32,None)[1:4]
                    z,rf,cc=FC[b];z,rf,cc=(v[:,h:h+1] for v in(z,rf,cc))      # the layer at this one width, all 32 at once: the 2-bit phases go by the head's place in the layer
                finally: S9_.d170.CUR.clear();S9_.d170.CUR.update(keep)
                u=P.unpack_codes(d_['codes'][r,c:c+nb].reshape(1,128,-1),b).float();u=u*2-3 if b==2 else u-(2**(b-1)-1);s=torch.cat([(rf[0,0][:,::32] if b==2 else rf[0,0][:,:1]).half().reshape(-1),cc[0,0].half().reshape(-1)]);ok=torch.equal(u[0],z[0,0]) and torch.equal(s,d_['aux'][r,ao:ao+na]);ENC[0]+=ok;ENC[1]+=not ok;ENC[2][b]=ENC[2].get(b,0)+1
        return o
    S9_.convert=convert;return M,g
def build():
    A2=K.W2;m=np.load(HERE+'/cells178.npz');ok={w:m[f's{w}'] for w in(6,4,3,2)};S=spec3('j')
    for x in S['rows']:
        for _,e in x['meta']['tab']: e.update(s=[[h for h in g if A2[h]<8] for g in e['s']]) if 's' in e else None
        if x['meta']['M']<1<<40: M=x['meta']['M'];x['meta']['M']=1<<40;x['meta']['M']=K.walk(x,len(x['prompt_ids'])+x['n_end'])[511][0]+1000
    h=dict(driver='joint179w',mid=MID,cells='cells178.npz',drop=[]);old=dict(S,mf=3);C_=json.loads(json.dumps(S))
    for x in C_['rows']:
        for _,e in x['meta']['tab']:
            if 's' in e: g=e.pop('s')[0];e['m']=[[w,q] for w in(6,4,3,2) if (q:=[a for a in g if A2[a]==w])]
    D=json.loads(json.dumps(S));r=random.Random(5);ends=[]
    for i,x in enumerate(D['rows']):
        cur=[8]*768;p=len(x['prompt_ids'])
        for n,e in x['meta']['tab']:
            e.pop('s',None);mv={}
            for a in r.sample(range(768),260):
                c=[w for w in(6,4,3,2) if w<cur[a] and (ok[w][a] or A2[a]==w)]
                if c: w=c[0] if r.random()<.8 else r.choice(c);mv.setdefault(w,[]).append(a);cur[a]=w
            e['m']=sorted([[w,g] for w,g in mv.items()],reverse=True)
        if x['meta']['M']<1<<40:      # a row that must end by full memory: cap over all it held up to 511 and over its prompt before anything goes down (the driver asks for that first); nothing more goes down
            m=x['meta'];m['tab']=[t for t in m['tab'] if t[0]<512];m['M']=1<<40;w=walkm(x);m['M']=max([w[n][0] for n in w if n<512]+[K.UB+K.WIN+K.kvb(p//128,[4]*64)])+1000;ends=ends+[max(walkm(x))<p+x['n_end']]
    assert ends==[False,True],ends      # one capped row reaches its limit (its prompt needs more than its later path), one ends by full memory
    return dict(a=old,b=dict(old,**h),c=dict(C_,mf=3,**h),d=dict(D,mf=3,**h),e=dict(D,mf=12,**h))
def statics():
    S=spec3('s');w=json.load(open(HERE+'/wid179g.json'))['G79a60'];b=96+sum(K.c(v) for v in w)
    for x in S['rows']: x['meta'].update(plan='G79a60',state=b);x['meta']['M']+=(b-K.PB)*(x['meta']['M']<1<<40)
    h=dict(plan='G79a60',pb=b,codec='nearest',driver='joint179f');return dict(g=dict(S,mf=3,**h),h=dict(S,mf=12,**h))
def walkm(x):
    import verify179 as Z;p=len(x['prompt_ids']);return Z.walk(x['meta']['tab'],p,p+x['n_end'],x['meta']['M'],False)
def onew(k,f,o):
    S=json.load(open(f));PT.update(G79a60=A+'/E-0194/G79a60.pt');env(S);S['driver']!='joint179f' or os.environ.update(E191_CMP='ZERO');import torch;sys.argv=['refill179w.py','--spec',f,'--out',o,'--no-graph'];M,g=load(S);G[0]=g;stub(g,S['driver'],S['rows'],int(os.environ['E93_MF']),o);g['W9'].S.hook=hook
    try: g['main']()
    except Kill: json.dump(DIG,open(o+'.dig0.json','w'));json.dump(HC,open(o+'.hc0.json','w'));print('stopped as asked',flush=True);sys.exit(9)
    for D,n in((DIG,'dig'),(HC,'hc')):
        if os.path.exists(f'{o}.{n}0.json'): z=json.load(open(f'{o}.{n}0.json'));assert all(D.get(q,v)==v for q,v in z.items());D.update(z)
        json.dump(D,open(f'{o}.{n}.json','w'))
    assert not ENC[1],('stored is not the fresh coding',ENC);print(f'[test179w] {k}: {ENC[0]} head codings = a fresh coding at that width, by width {dict(sorted(ENC[2].items()))}',flush=True)
def refused():
    import joint179w as J,joint164 as D164,win179 as W9
    class Row:
        def __init__(s,j,nb,M,p,pmk=None): s.j=j;s.x=True;s.h=True;s.b=[4]*nb;s.a=nb;s.M=M;s.first=None;s.log=[];s.slot=list(range(nb))
    wid=[6,4,3,2];CB=[[K.c(8)]*768,[K.c(w) for w in K.W2],*([K.c(w)]*768 for w in wid)];use=[np.ones(768,bool) for _ in wid];use[2][5]=False;U=J.unitrow(D164,W9.WIN,W9.held,Row,CB,wid,use);o=[]
    def go(*T):
        L=U(4,1<<40,512,[[n,dict(m=m,l=[])] for n,m in T])
        for n,_ in T: L.act(n)
        return L
    L=go((512,[[4,[1]]]),(640,[[2,[1]]]));assert L.where()[0][1]==5 and L.now()==K.UB-K.c(8)+K.c(2)+K.WIN+4*sum([17408]*64)
    for nm,T in(('up',((512,[[4,[1]]]),(640,[[6,[1]]]))),('same width',((512,[[4,[1]]]),(640,[[4,[1]]]))),('not served',((512,[[3,[5]]]),)),('twice at a token',((512,[[6,[1]],[4,[1]]]),))):
        try: go(*T);o.append(nm)
        except AssertionError: pass
    assert not o,o;import state179 as Z;Z.W.L={q:type('L',(),dict(bits=K.W2[32*q:32*q+32])) for q in range(24)};Z.menu(dict(cells='cells178.npz',drop=[6],mid=MID));A=np.array(K.W2).reshape(24,32);assert (Z.allowed(6,'')==(A==6)).all() and Z.allowed(4,'').sum()>=(A==4).sum() and not (Z.allowed(4,'')&~(np.load(HERE+'/cells178.npz')['s4'].reshape(24,32)|(A==4))).any()
    print('[test179w] 4: refused up, same width, not served, twice at a token; a dropped width stays at the heads A2 has there: PASS',flush=True)
def allw():
    os.makedirs(W,exist_ok=True);fail=0;th=str(8//max(2,min(4,len(os.environ.get('T179W_PARTS') or 'four'))));V=dict(os.environ,OMP_NUM_THREADS=th,MKL_NUM_THREADS=th);V.pop('RF_SAVE',None);H=lambda *f:__import__('hashlib').sha256(b''.join(open(HERE+'/'+x,'rb').read() for x in f)).hexdigest();src=H('joint179w.py','state179.py','refill179w.py','joint179f.py','verify179.py')      # a part that is whole and of this code is not run again: a call lasts 15 min at most; start again until ALL PASS
    if not(os.path.exists(W+'/src') and open(W+'/src').read()==src): [os.remove(f) for f in glob.glob(W+'/*') if os.path.isfile(f)];shutil.rmtree(W+'/keep',ignore_errors=True);open(W+'/src','w').write(src)
    for k,s in {**build(),**statics()}.items(): json.dump(s,open(f'{W}/{k}.json','w'))
    refused()
    done=lambda k:os.path.exists(f'{W}/{k}.jsonl.hc.json')
    def go(k,sp,want=0,log='',**e):
        if done(k) or want and os.path.exists(f'{W}/{k}.jsonl.hc0.json'): return
        q=subprocess.Popen([sys.executable,'-u',HERE+'/test179w.py','one',k,f'{W}/{sp}.json',f'{W}/{k}.jsonl'],stdout=open(f'{W}/{k}{log}.log','w'),stderr=subprocess.STDOUT,env=dict(V,**e));q.w=(k,log,want);return q
    def end(P):
        nonlocal fail
        for q in filter(None,P):
            k,log,want=q.w
            if q.wait()!=want: fail+=1;print('[test179w] FAIL',k,'\n'+'\n'.join(l[:900] for l in open(f'{W}/{k}{log}.log').read().splitlines()[-22:]),flush=True)
    one=os.environ.get('T179W_PARTS')      # f = the killed half of part f
    if one: end([go('f','d',9,'0',CPU162_KILL='900',RF_SAVE=W+'/keep') if k=='f' else go(k,k) for k in one]);print('[test179w] parts',one,'FAIL' if fail else 'done');sys.exit(fail)
    end([go('a','a'),go('b','b',T179W_OLD='1'),go('c','c'),go('d','d')]);end([go('e','e'),go('f','d',9,'0',CPU162_KILL='900',RF_SAVE=W+'/keep'),go('g','g'),go('h','h')])
    end([go('f','d',RF_SAVE=W+'/keep')])
    if fail: print('[test179w] FAIL');sys.exit(1)
    R={k:[json.loads(l) for l in open(f'{W}/{k}.jsonl')] for k in 'abcdef'};J=lambda k,n:json.load(open(f'{W}/{k}.jsonl.{n}.json'));N=lambda k,n:np.load(f'{W}/{k}.jsonl.{n}.npz')
    for u,v in zip(R['a'],R['c']):      # the output repeats its input table; part 2 says the same moves in the other words: heads of "s" = heads of "m" at their A2 width, all else in meta equal
        t=lambda T:[[n,{q:z for q,z in e.items() if q not in 'sm'},sorted([K.W2[h],h] for g in e.get('s',[]) for h in g) or sorted([w,h] for w,g in e.get('m',[]) for h in g)] for n,e in T];x,y=u['meta'],v['meta'];assert t(x.get('tab',[]))==t(y.get('tab',[])) and {q:z for q,z in x.items() if q!='tab'}=={q:z for q,z in y.items() if q!='tab'},(u['rid'],'meta differs in more than the words of the table');v['meta']=x
    for k in 'bc':
        bad=[(u['rid'] if 'rid' in u else i,q) for i,(u,v) in enumerate(zip(R['a'],R[k])) for q in u if u[q]!=v[q]];p,q=J('a','hc'),J(k,'hc');bad+=[('head codes',n,sum(x!=y for x,y in zip(p[n],q[n]))) for n in set(p)|set(q) if p.get(n)!=q.get(n)];g,h=J('a','dig'),J(k,'dig');bad+=[('crc',n) for n in set(g)|set(h) if (g.get(n)!=h.get(n) if k=='b' else g[n][1:]!=h[n][1:])]
        A,B_=N('a','j107'),N(k,'j107');bad+=[('j107',n) for n in A.files if n!='state' and not (np.array_equal(A[n],B_[n]) if A[n].dtype.kind not in 'fc' else np.array_equal(A[n],B_[n],equal_nan=True))];A,B_=N('a','u164'),N(k,'u164');bad+=[('u164',n) for n in A.files if A[n].dtype.kind!='O' and not (np.array_equal(A[n],B_[n]) if A[n].dtype.kind not in 'fc' else np.array_equal(A[n],B_[n],equal_nan=True))]
        A,B_=N('a','loss'),N(k,'loss');u,v=A['want'],B_['want'];bad+=[] if (u[0]==v[0]).all() and (u[1]==(v[1] if k=='b' else v[2:].sum(0))).all() and (k!='b' or not v[2:].any()) and (k!='c' or not v[1].any()) and v[2 if k=='c' else 1:].sum()>0 else ['loss writes'];bad+=[] if (np.load(f'{W}/{k}.jsonl.loss.npz')['off']==A['off']).all() else ['loss off'];fail+=bool(bad)
        print(f"[test179w] {dict(b='1: tables of today',c='2: straight to A2 widths through the new stores')[k]}: joint179w = joint179 in tokens, records, bytes, KV crc, codes and queue of all 768 heads at {len(p)} block ends, {len(R['a'])} rows, loss writes first / later store {int(u[0].sum())} / {int(u[1].sum())}:",'the same PASS' if not bad else f'FAIL {len(bad)} {bad[:8]}',flush=True)
    t=n=0;X=json.load(open(f'{W}/d.json'))['rows'];q=N('d','j107');z=N('d','w179')
    for r,x in enumerate(X):
        p=len(x['prompt_ids']);w=walkm(x);la=int(q['last'][r])
        for n in range(p+1,la+1): t+=1;assert q['ledger'][r,n]==w[n][0]<=x['meta']['M'] and q['pw'][r,n,:3].tolist()==w[n][2],(r,n,int(q['ledger'][r,n]),w[n])
        assert not int(z['full'][r]) or int(z['full'][r])==la==max(w),(r,la,max(w))
    arr=N('d','s159')['arr'];steps=(arr[2:]>=0).sum(0);print(f"[test179w] 3: bytes and KV widths = verify179.walk at {t} row-tokens, {int((z['full']>0).sum())} rows ended by full memory; heads that made 1, 2, 3, 4 steps {[int((steps==i).sum()) for i in(1,2,3,4)]}: PASS")
    for k in 'ef':
        bad,n,nz,le,_=cmp(f'{W}/d.json',f'{W}/d.jsonl',f'{W}/{k}.jsonl');bad+=[] if J('d','hc')==J(k,'hc') else ['head codes'];fail+=bool(bad);print(f"[test179w] 3: 3 slots = {dict(e='12 slots',f='killed and started again')[k]}, {n} states and caches, {nz} record arrays:",'the same PASS' if not bad else f'FAIL {bad[:8]}')
    K.check(f'{W}/g.json',f'{W}/g.jsonl');bad,n,nz,*_=cmp(f'{W}/g.json',f'{W}/g.jsonl',f'{W}/h.jsonl');fail+=bool(bad);print(f'[test179w] 5: GGA + PW plan of N4 at .60 in joint179f, 3 slots = 12 slots, {n} states and caches, {nz} record arrays:','the same PASS' if not bad else f'FAIL {bad[:8]}')
    [print(l[:400]) for k in 'bcdef' for l in open(f'{W}/{k}.log').read().splitlines() if l.startswith('[test179w]') or (k=='d' and (l.startswith('[s159]') or l.startswith('[j149] writes') or l.startswith('[j149] head-writes') or 'CHECKS' in l))]
    print('[test179w]','FAIL' if fail else 'ALL PASS');sys.exit(bool(fail))
if __name__=='__main__':
    if sys.argv[1:2]==['one']: onew(*sys.argv[2:5])
    elif sys.argv[1:2]==['dry']:
        for f in sys.argv[2:]: dry9(f)
    else: allw()
