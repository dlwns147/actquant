"""joint149.py (step 149, arms JKA and KA) = joint144.py, whose text is read at run time (not edited; its hash is pinned), with the end plan and the law taken from arm A2F of step 80:
  JKA = kind HjK, KA = kind HKs (its state is in the second store = the end plan from the first prompt token), end plan A2 + constants A2, first stage U8 + constants U8a (mk149.py const: A2's own law, WITHOUT the extra loss), ledger as joint144 but with A2's real bytes, 6,998,368 = HX1017's + 512 (spec 'pb'; 'real2' if other bytes are to be charged)
  extra loss (meta.res = array of RES78.npz [24, 32] or NONE = 0; meta.gate = 1) as rcmp78.py: before every write the stored matrix of head (l, h) is scaled by 1 + x (column scales in place; no bytes; the queue of the last 8 writes is not touched), in whichever store the row is in.
    It acts from the first decoded token on, and is off from the write of the row's own first </think> (248069) on. Read: the newest token of it['_gen'] = what the row has emitted, one token a step, replayed tokens too; the prompt is never looked at, and the encodes of the prompt carry no extra loss (as in A2F)
  spec with joint144's own plan and constants (U8h, HX1017, HX1017_u2) and res NONE: the scaling runs with factor 1 and the run has to be joint144.py's bit for bit
OUT.loss.npz: off = tokens emitted when the loss went off (-1 never), want / acc = writes under the loss [first, second store] as decided here / as counted inside the graph; with J115_CHK=1 also smp [row, tokens emitted, store, on, largest |slope - (1 + x)|, smallest slope] = matrix the kernel read against the matrix stored before, last layer
usage: joint149.py --spec S --out O | joint149.py cpu149 (needs specs/s149.json)"""
import os,sys,hashlib
EXTRA='''
CASES=(('U8','U8h','HX1017','HX1017_u2'),('U8','U8a','A2','A2'))
class XL: TE=248069;X=None;F={};m=None;acc=None;on=None;gate=None;want=None;off=None;smp=[];chk=CHK
def xl_f(k,j,L,x):
    """[rows, aux] = x of the head at its column scales, 0 elsewhere (rcmp78.py)"""
    f=torch.zeros(x.shape,device=x.device);assert x.dtype==torch.float16 and x.shape[0]==len(XL.X)
    for h,(b,co,ao,nb,na) in enumerate(L.heads):
        assert b<16;nr=128*128//32 if b==2 else 128;assert na-nr==128;f[:,ao+nr:ao+na]=torch.tensor(XL.X[:,j,h],device=x.device)[:,None]
    XL.F[k,j]=f
def xl_layer(j,L,d):
    """both stores of layer j, before the launches of its write; in the graph: masks are tensors changed in place"""
    for k,(l,s) in enumerate(((L,d),(V2.W.L[j],V2.W.d[j]))):
        x=s['aux']
        if (k,j) not in XL.F: xl_f(k,j,l,x)
        u=XL.m*(s['mode']>=2);XL.acc[k,j].add_(u);x.copy_(x.float().mul_(1+XL.F[k,j]*u[:,None]))
def xl_install(rows):
    P=os.path.join(os.path.dirname(C.coef_path(C.NAME)),'RES78.npz');res=[x['meta'].get('res','NONE') for x in rows];Z=np.load(P) if set(res)!={'NONE'} else {};XL.X=np.stack([np.zeros((24,32)) if a=='NONE' else Z[a] for a in res]).astype(np.float32);assert (XL.X<=0).all() and (XL.X>-.5).all() and all(x['meta'].get('gate')==1 for x,a in zip(rows,res) if a!='NONE')
    assert (SPEC['cmp']=='U8a')==(set(res)=={'A2F'}) and (SPEC['cmp']=='U8h')==(set(res)=={'NONE'}),(SPEC['cmp'],set(res));N=len(rows);XL.on=np.ones(N,bool);XL.want=np.zeros((2,N),int);XL.off=np.full(N,-1);s0,b0=BN.ls126.step_ls,BN.EI.build;assert s0 is V2.SW.step_sw
    def step_l(GS,s,j,qc,kc,vc,gc,bc,o,L,d,*a): xl_layer(j,L,d);return s0(GS,s,j,qc,kc,vc,gc,bc,o,L,d,*a)
    BN.ls126.step_ls=step_l
    def build(*a,**k):
        eng,ctx=b0(*a,**k);st=eng.step;XL.m=torch.ones(N,device=eng.dev);XL.acc=torch.zeros(2,24,N,device=eng.dev);W=V2.W;lay=eng.state_store.lay;z=max(W.L)
        def step(sl,toks,m=None):
            S=sl.state['S'];q=[]
            for r,it in enumerate(sl.items):
                if it is None: continue
                assert it['x']['rid']==rows[r]['rid'],('row moved',r);g=it['_gen']
                if XL.on[r] and g and g[-1]==XL.TE: XL.on[r]=False;XL.m[r]=0.;XL.off[r]=len(g)
                k=int(r in W.sw);XL.want[k,r]+=XL.on[r]
                if XL.chk and (len(g)%4==0 or len(g)<4 or 0<=len(g)-XL.off[r]<4 or r in V2.U.pend): L,d=((lay[z],S[z]),(W.L[z],W.d[z]))[k];q.append((r,len(g),k,V2.SW.mat(L,d,r,z,int(d170.TT[r])-1)))
                if r in V2.U.pend:      # two139u compares the kernel's first decode with the converted codes: here with these codes under the loss of this step
                    b=W.d[z];o=b['aux'][r].clone();b['aux'][r]=(o.float()*(1+XL.F[1,z][r]*XL.m[r])).to(o.dtype);V2.U.pend[r]=V2.SW.mat(W.L[z],b,r,z,int(d170.TT[r])-1);b['aux'][r]=o
            out=st(sl,toks,m)
            for r,n,k,M0 in q:
                y=C.BUF['Y'][r].double();M0=M0.double();e=M0.square().sum((1,2));i=e>0;w=1+torch.tensor(XL.X[r,z],device=y.device).double()*bool(XL.on[r]);c=((y*M0).sum((1,2))/e.clamp_min(1e-300))[i];XL.smp.append((r,n,k,XL.on[r],float((c-w[i]).abs().max()),float(c.min())))
            return out
        eng.step=step;return eng,ctx
    BN.EI.build=build;print(f"[j149] extra loss {sorted(set(res))} from {P}: {int((XL.X!=0).any(0).sum())} heads, sum {XL.X.sum((1,2)).min():.2f} a row; off at a row's own </think>; end plan's real bytes {SPEC.get('real2',PB)}, charged {PB}",flush=True)
def xl_finish(out):
    a=XL.acc.cpu().numpy();s=np.array(XL.smp,float).reshape(-1,6);ok=(a==XL.want[:,None]).all();ok or J.bad.append(('writes under the extra loss, graph against wanted',np.abs(a-XL.want[:,None]).max()));on=s[:,3]==1
    if len(s) and not(s[:,4].max()<2e-3 and (s[~on,5]==1).all()): J.bad.append(('matrix read against 1 + x',s[:,4].max(),s[~on,5].min() if (~on).any() else None))
    np.savez(out+'.loss.npz',rids=[x['rid'] for x in J.rows],off=XL.off,want=XL.want,acc=a[:,0],smp=s,res=[x['meta'].get('res','NONE') for x in J.rows]);print(f'[j149] writes under the extra loss: first store {int(XL.want[0].sum())}, second {int(XL.want[1].sum())}, as counted in the graph in all 24 layers: {bool(ok)}; rows whose thinking ended {int((XL.off>0).sum())} of {len(XL.off)}'+(f'; matrix read by the kernel = stored x (1 + x) in {int(on.sum())} samples with the loss (largest difference of slope {s[on,4].max() if on.any() else 0:.1e}, smallest slope {s[on,5].min() if on.any() else 1:.4f}), = stored in {int((~on).sum())} without' if len(s) else ''),flush=True)
'''
def text():
    F=os.path.join(os.path.dirname(os.path.abspath(__file__)),'joint144.py');s=open(F).read();h=hashlib.md5(s.encode()).hexdigest();assert h=='68202a3a69cc5e0870dada0f435dd0f2',('joint144.py has changed',h)
    for a,b in(("CPUT=sys.argv[1:]==['cpu144'];CPS='s144'","CPUT=sys.argv[1:]==['cpu149'];CPS='s149'"),("V2.nbytes(V2.W.L)==PB,'plan bytes'","V2.nbytes(V2.W.L)==SPEC.get('real2',PB),('plan bytes',V2.nbytes(V2.W.L))"),
        ("(S['plan'],S['cmp'],S['plan2'],S['cmp2'])==('U8','U8h','HX1017','HX1017_u2') and C.NAME=='U8h'","(S['plan'],S['cmp'],S['plan2'],S['cmp2']) in CASES and C.NAME==S['cmp']"),("os.path.basename(os.environ['E194_PLANB'])=='HX1017.pt'","os.path.basename(os.environ['E194_PLANB'])==S['plan2']+'.pt'"),
        ("BN.install=lambda:install(rows)","BN.install=lambda:(install(rows),xl_install(rows))"),("def finish(out):\n","def finish(out):\n    xl_finish(out)\n"),("def main():\n",EXTRA+"def main():\n"),("import cpu144;cpu144.go(","import cpu149;cpu149.go(")): assert s.count(a)==1,(s.count(a),a);s=s.replace(a,b)
    return s,F
if __name__=='__main__': _t,__file__=text();exec(compile(_t,'joint149(joint144.py)','exec'),globals())
