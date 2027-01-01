"""test405.py unit [cpu] | tokens (container; k405.sh s405 runs both; step 405): the write rule 'roll' (kern405.py, arm R1)
 unit    no model, test300.py's stores and inputs (text read here, not edited), 3 layers, 4 rows: 0 'each' (Z1), 1 'fill' (Z9), 2 and 3 'roll' (R1), 48 writes, all heads at 8 bit, lam 0
  [z9enc]  codes and scales of R1 after every write BYTE FOR BYTE those of a sequential reference on Z9's own kernels: a fill row whose queue is w_(t-8) and 7 writes of gate 1, beta 0, so that its 9th write folds exactly that one write.
           The reference runs on its own codes from the prompt's on. Its first fold = Z9's encode of the same target after one fold
  [torch]  against plain torch (the recurrence of meas299b.py / price293.adv, fit and rounding written out here), from the engine's matrix before each write as test300.py does: torch sums in another order than the kernel, so a level
           on a rounding edge may turn. Limits of test300.py: reads 99 % < 1e-3 relative; values on another level median <= 2e-3, mean <= 1e-2 and never by more than one. Beside it, told not judged: the same reference on its own codes all the way
  [count]  encodes = writes - 8 at every write, every head; of the 8 slots only the one of this write changes a byte, and it holds fp8(v): a waiting v is coded once
  [beside] rows 0 and 1, outputs, codes, scales, queue / ring: bytes equal to the same rows when rows 2 and 3 are 'fill' and the roll kernel is not launched
  [speed]  test300.py's, with roll
 tokens  s405 against s405o (Z9 in R1's places) and s399z on file: tokens and step records of the Z1 and Z9 rows
 cpu: kernel sources by trishim190.py, 1 layer, 2 heads, 12 writes"""
import os,sys,json,time
HERE=os.path.dirname(os.path.abspath(__file__))
def tokens():
    O='/SSD/actquant_rloop/E-0194/b/';rd=lambda n:{r['rid']:r for r in map(json.loads,open(O+n+'.jsonl'))};A=rd('s405');bad=[];cut=lambda a,b:next((i for i,(u,v) in enumerate(zip(a,b)) if u!=v),min(len(a),len(b)))
    for f in('s405o','s399z'):
        if not os.path.exists(O+f+'.jsonl'): print(f'[tokens] {f} is not on this disk');bad.append(f);continue
        B=rd(f);K=[k for k in A if k in B];assert len(K)==4 and all('kwZ' in k for k in K)
        for k in K: same=A[k]['gen']==B[k]['gen'] and A[k]['st']==B[k]['st'];same or bad.append((f,k));print(f'[tokens] {k}: {len(A[k]["gen"])} tokens beside R1 rows, the same first {cut(A[k]["gen"],B[k]["gen"])} as in {f}, tokens and step records equal: {same}')
    Z={k.split('_')[1]:r for k,r in rd('s405o').items()}
    for k,r in A.items():
        if 'kwR1' in k:
            n=len(r['gen']);print(f'[tokens] {k}: {n} tokens, leaves Z9 of the same text at token {cut(r["gen"],Z[k.split("_")[1]]["gen"])}')
            if not(n==r['n_end'] or r['stopped']) or any(x!=x or abs(x)==float('inf') for y in r['st'] for x in(y if isinstance(y,list) else [y])): bad.append(('R1 row',k))
    print('test405 tokens','PASS' if not bad else f'FAIL {bad}');return not bad
if sys.argv[1]=='tokens': sys.exit(not tokens())
assert sys.argv[1]=='unit'
_x=open(os.path.join(HERE,'test300.py')).read()
for _a,_b in(("_t = _t.replace('fuse207 as Z', 'fuse300 as Z')","_t = _t.replace('fuse207 as Z', 'fuse300 as Z').replace(\"'kern207')\", \"'kern207','kern300','kern405')\")"),("for rule in ('each', 'fill'):","for rule in ('each', 'fill', 'roll'):"),("X.any_fill = rule == 'fill'","X.any_fill = rule != 'each'; X.any_roll = rule == 'roll'"),("flush=True); return True\n\n\nif __name__","flush=True); return ms\n\n\nif __name__")): assert _x.count(_a)==1,('test300.py has changed',_a);_x=_x.replace(_a,_b)
if 'cpu' in sys.argv:      # the stand-in's store takes tiles only; Triton casts a number
    import torch,trishim190 as _T;_T.store=(lambda f:lambda p,v,mask=None:f(p,v if isinstance(v,_T.T) else _T.T(torch.tensor(v,dtype=p.b.dtype)),mask))(_T.store)
NAME405=__name__;__name__='test300_lib';exec(compile(_x[:_x.index("if __name__ == '__main__':")],os.path.join(HERE,'test300.py'),'exec'),globals());__name__=NAME405
import kern405;kern405.patch();BN.LAM=0.
NL,NW,HS=(1,12,[0,1]) if CPU else (3,48,list(range(32)));m=4;ROLL=(2,3);ix=torch.tensor(HS,device=dev);RING=('fk','fv','fvs','fg','fb')
ring=lambda j:{q:(X.F[j][q].view(m,8,Hk,128)[:,:,ix//2] if q=='fk' else X.F[j][q][:,:,ix]).clone() for q in RING}
def start(rules,roll):
    S,_=prepare(m,NL,rules,False);X.any_roll=roll;X.any_each='each' in rules;S.use();low=[h for h in range(H) if h not in HS]
    for j in range(NL):
        X.at[j][:,low]=9      # cpu: these heads live in no store, their programs end at the gate
        for r in range(m): fill300.gates(j,r)
    modes(S,torch.full((m,),2,device=dev));Z.on();return S
def store(S,j):
    """codes [rows, heads, 128, 128] and scales [rows, heads, 256] of the 8-bit store"""
    L,d=S.lay[j][0],S.d[j][0];g=[L.heads[h] for h in HS];assert all(b==8 and nb==16384 and na==256 for b,_,_,nb,na in g)
    return torch.stack([d['codes'][:,c:c+nb] for _,c,_,nb,_ in g],1).view(m,len(HS),128,128).clone(),torch.stack([d['aux'][:,a:a+na] for _,_,a,_,na in g],1).clone()
inp=lambda t:[inputs(m,900+t*NL+j) for j in range(NL)]
def run(rules,roll):
    S=start(rules,roll);R_=[];t0=d170.TT.clone();first=[store(S,j) for j in range(NL)]
    for t in range(NW):
        o=step(S,inp(t));R_.append([dict(o=o[j][:,ix],c=store(S,j),g=ring(j),q=[S.d[j][0][q].view(m,8,H,-1)[0][:,ix].clone() for q in('qp','qps','qv','qvs')],n=[X.F[j][q][:,ix].clone() for q in('fn',*(('fw','rc') if roll else ()))]) for j in range(NL)])
    Z.off();return S,t0,first,R_
eq=lambda a,b:torch.equal(raw(a),raw(b))
def z9enc(A,t0):
    """-> bytes that differ, a write"""
    S=start(['fill']*m,False);D=[]
    for t in range(8,NW):
        for j in range(NL):
            F=X.F[j];F['fg'][:]=0;F['fb'][:]=0;F['fn'][:]=8
            for r in range(m):
                s,a=int(d170.TT[r])%8,int(t0[r]+t)%8;G_=A[t-8][j]['g']      # the slot as it was when this write came in
                for q in RING: (F[q].view(m,8,Hk,128)[r,s].index_copy_(0,ix//2,G_[q][r,a]) if q=='fk' else F[q][r,s].index_copy_(0,ix,G_[q][r,a]))
        step(S,[(q,k,v,torch.zeros_like(g),torch.zeros_like(b)) for q,k,v,g,b in inp(1000+t)])
        D.append(sum(int((raw(x[list(ROLL)])!=raw(y[list(ROLL)])).sum()) for j in range(NL) for x,y in zip(store(S,j),A[t][j]['c'])))
    Z.off();return D
def encode(T,w):
    """T [n, 128, 128], w [n, 128] -> codes, row scales, column scales"""
    h=lambda x:x.clamp(5.960464477539063e-08,65504).half().float();rf=h((T.abs().mean(-1).clamp_min(1e-20)/w).sqrt());y=T/rf[...,None];c0=h(y.abs().amax(1)/127);z=(y/c0[:,None]).round().clamp(-127,127);vq=rf[...,None]*z;ww=(w*w)[...,None]
    den=(ww*vq*vq).sum(1);c=h(torch.where(den>0,(ww*vq*T).sum(1)/den.clamp_min(1e-30),c0));return (y/c[:,None]).round().clamp(-127,127),rf,c
def plain(S,first,A):
    E=dict(read=[],elem=[],scale=[],free=[],ctl=[],v=[]);far=0;adv=lambda M,k,v,a,b:a[:,None,None]*(M-(b[:,None]*k)[:,:,None]*torch.einsum('hk,hkv->hv',k,M)[:,None])+(b[:,None]*k)[:,:,None]*v[:,None]
    rel=lambda a,b:((a-b).flatten(1).norm(dim=1)/b.flatten(1).norm(dim=1).clamp_min(1e-20)).tolist();dec=lambda c,s:(c.float()-127)*s[:,:128,None].float()*s[:,None,128:].float();bf=lambda x:x.bfloat16().float()
    for j in range(NL):
        w=S.lay[j][0].wt.to(dev).float()[ix]
        for r in ROLL:
            B=dec(*(x[r] for x in first[j]));own=B;Q=[]
            for t in range(NW):
                q,k,v,g,b=inputs(m,900+t*NL+j);hk=lambda x:R.RP.l2n(x.float().view(m,Hk,128)[r])[ix//2];q,k=hk(q)*128**-.5,hk(k);v,g,b=v.float().view(m,H,128)[r,ix],g.float().view(m,H)[r,ix],b.float().view(m,H)[r,ix];a=g.exp()
                F,Fo=B,own
                for x in Q: F,Fo=adv(F,*x),adv(Fo,*x)
                y=lambda M:bf(torch.einsum('hk,hkv->hv',q,adv(M,k,v,a,b)));o=A[t][j]['o'][r].float();E['read']+=rel(o,y(F));E['free']+=rel(o,y(Fo));E['ctl']+=rel(o,y(B)) if t>=8 else []
                v8=R.fp8(v,True);c,s=(x[r] for x in A[t][j]['c'])
                if t>=8:
                    z,rf,cs=encode(adv(B,*Q[0]),w);d=(z-(c.float()-127)).abs();far=max(far,int(d.max()));E['elem']+=(d>0).float().mean((1,2)).tolist();E['scale']+=[float((torch.cat([rf,cs],1)!=s.float()).float().mean())]
                    z,rf,cs=encode(adv(own,*Q[0]),w);own=z*rf[...,None]*cs[:,None];Q.pop(0)
                Q.append((k,v8,a,b));B=dec(c,s);G_=A[t][j]['g'];p=int(T0[r]+t)%8;E['v']+=rel(G_['fv'][r,p].contiguous().view(torch.float8_e4m3fn).float()*G_['fvs'][r,p].float()[:,None],v8)
    return E,far
def count(first,A):
    bad=[]
    for j in range(NL):
        for r in ROLL:
            for t in range(NW):
                x=A[t][j];fn,fw,rc=(n[r] for n in x['n']);p=int(T0[r]+t)%8;o=[s for s in range(8) if s!=p]
                if not(bool((fn==min(t+1,8)).all()) and bool((fw==t+1).all()) and bool((rc==max(0,t-7)).all())): bad.append(('count',j,r,t))
                if t and not all(eq(x['g'][q][r][o],A[t-1][j]['g'][q][r][o]) for q in RING): bad.append(('a waiting slot changed',j,r,t))
                was=first[j] if t==0 else A[t-1][j]['c'];same=eq(x['c'][0][r],was[0][r]) and eq(x['c'][1][r],was[1][r])
                if same!=(t<8): bad.append(('codes moved before the 9th write, or not at a write after it',j,r,t))
    return bad
if __name__=='__main__':
    t1=time.time();S,T0,first,A=run(['each','fill','roll','roll'],True);E,far=plain(S,first,A);bad=count(first,A);n=len(ROLL)*NL*len(HS)
    a=not bad;print(f'[count] {n} heads, {NW} writes: encodes a head {int(A[-1][0]["n"][2][2,0])} = writes - 8, waiting slots changed never: {a} {bad[:4]}',flush=True)
    D=z9enc(A,T0);b=not any(D);print(f'[z9enc] first fold: {D[0]} bytes of codes and scales differ from Z9\'s encode; {len(D)} writes one after another: {sum(D)} of {len(D)*n*(16384+512)} bytes differ: {"PASS" if b else "FAIL"}',flush=True)
    Qn=lambda x:'median %.2g, 99 %% %.2g, largest %.2g'%tuple(np.quantile(np.array(x),(.5,.99,1)))
    for k,what in(('read','reads, relative'),('elem','share of values on another level'),('scale','share of scales not the same FP16 number'),('v','slot against fp8(v), relative'),('free','reads, the reference on its own codes (told)'),('ctl','control: reads of a reference that forgets the waiting writes')): print(f'[torch] {what}: {Qn(E[k])}',flush=True)
    c=np.quantile(E['read'],.99)<1e-3 and np.median(E['elem'])<=2e-3 and np.mean(E['elem'])<=1e-2 and far<=1 and max(E['v'])<1e-3 and np.median(E['ctl'])>10*max(np.median(E['read']),1e-6);print(f'[torch] largest distance of a code {far} level: {"PASS" if c else "FAIL"}',flush=True)
    _,_,_,B=run(['each','fill','fill','fill'],False);e={}
    for t in range(NW):
        for j in range(NL):
            x,y=A[t][j],B[t][j];P=[(f'{w} {q}',u[r],v[r]) for r,w in((0,'each'),(1,'fill')) for q,u,v in(('o',x['o'],y['o']),('codes',x['c'][0],y['c'][0]),('scales',x['c'][1],y['c'][1]))]+[('each queue',u,v) for u,v in zip(x['q'],y['q'])]+[('fill ring '+q,x['g'][q][1],y['g'][q][1]) for q in RING]
            for q,u,v in P: eq(u,v) or e.setdefault(q,(t,j))
    moved=not eq(A[-1][0]['c'][0][0],first[0][0][0]) and not eq(A[-1][0]['c'][0][1],first[0][0][1]);d=not e and moved;print(f'[beside] rows each and fill with and without roll rows, {NW} writes: bytes differing first at {e or "none"}: {"PASS" if d else "FAIL"}',flush=True)
    f=X.F[0];print(f'[bytes] more than Z9 holds: {24*sum(f[q].numel()*f[q].element_size() for q in("fd","fw","rc"))/m:,.0f} B a row',flush=True)
    if not CPU:
        try: y=speed(35);print('[speed] state write, ms a step of 24 layers at 35 rows: '+', '.join(f'{k} {24*v:.1f}' for k,v in y.items()),flush=True)
        except Exception: __import__('traceback').print_exc();print('[speed] NOT MEASURED',flush=True)
    ok=a and b and c and d;print(f'test405 unit {"PASS" if ok else "FAIL"} ({time.time()-t1:.0f} s)');sys.exit(not ok)
