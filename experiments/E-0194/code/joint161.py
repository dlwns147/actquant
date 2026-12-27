"""joint161.py (step 161): joint158.py's driver (heads and KV blocks go down one by one by meta.tab) for OUR OWN last widths: stores U8 + U8a and A2 + A2, with the extra loss A2F of arm JKA (joint149.py). Text = joint158.text() (read at run time, nothing is edited) + EXTRA of joint149.py with the store chosen PER HEAD
  extra loss   as joint149.py: before every write the stored matrix of head (l, h) is scaled by 1 + x, from the first decoded token to the write of the row's own first </think>; here only in the store the head is in (state158.py's X.hb), so that a head carries the loss with it and codes left behind stand still
               called from joint144's own step, after the table entries at the prompt's end and before two139u's comparison of the first decode, which here is of both stores under the loss
OUT.loss.npz: off, want / acc [store, row, layer, head] = writes under the loss as decided / as counted in the graph; smp as joint149.py (store 2 = heads in both)
usage: joint161.py --spec S --out O [--tap] (--tap: given texts, records of tap157.py, for f161_NN; without: answers the model writes itself) | joint161.py cpu161 (needs specs/c161.json)"""
import os,sys
HERE=os.path.dirname(os.path.abspath(__file__))
def extra():
    import joint149;s=joint149.EXTRA
    def rep(a,b,n=1):
        nonlocal s;assert s.count(a)==n,(s.count(a),a);s=s.replace(a,b)
    rep("CASES=(('U8','U8h','HX1017','HX1017_u2'),('U8','U8a','A2','A2'))","CASES=(('U8','U8a','A2','A2'),)");rep("class XL: TE=248069;X=None;F={};","class XL: TE=248069;X=None;F={};ix={};")
    rep("f=torch.zeros(x.shape,device=x.device);assert","f=torch.zeros(x.shape,device=x.device);ix=np.zeros(x.shape[1],int);assert");rep("assert na-nr==128;f[:,","assert na-nr==128;ix[ao:ao+na]=h;f[:,");rep("    XL.F[k,j]=f\n","    XL.F[k,j]=f;XL.ix[k,j]=torch.tensor(ix,device=x.device)\n")
    rep("u=XL.m*(s['mode']>=2);XL.acc[k,j].add_(u);x.copy_(x.float().mul_(1+XL.F[k,j]*u[:,None]))","hb=S158.X.hb[j];u=(XL.m*(s['mode']>=2))[:,None]*(hb if k else ~hb);XL.acc[k,j].add_(u);x.copy_(x.float().mul_(1+XL.F[k,j]*u[:,XL.ix[k,j]]))")
    rep("XL.want=np.zeros((2,N),int)","XL.want=np.zeros((2,N,24,32),np.int32)");rep("s0,b0=BN.ls126.step_ls,BN.EI.build;assert s0 is V2.SW.step_sw","s0=BN.ls126.step_ls;assert s0 is S158.step158")
    # joint149 wraps build and step; here xl_build and xl_step are called from joint144's own build and step
    a,b=s.index("    def build(*a,**k):\n"),s.index("    BN.EI.build=build;print(");s=s[:a]+s[b:];rep("    BN.EI.build=build;print(","    print(")
    rep("def xl_finish(out):","""def xl_build(eng): XL.m=torch.ones(len(XL.on),device=eng.dev);XL.acc=torch.zeros(2,24,len(XL.on),32,device=eng.dev);XL.lay=eng.state_store.lay
def xl_both(S,r,z,on=None):
    \"\"\"last layer, row r: every head from the store it is in, as the next step decodes it; on: under the loss factor of this step\"\"\"
    o=[];t=int(d170.TT[r])-1
    for k,(L,d) in enumerate(((XL.lay[z],S[z]),(V2.W.L[z],V2.W.d[z]))):
        q=d['aux'][r].clone()
        if on is not None:
            if (k,z) not in XL.F: xl_f(k,z,L,d['aux'])
            d['aux'][r]=(q.float()*(1+XL.F[k,z][r]*on)).to(q.dtype)
        o.append(V2.SW.mat(L,d,r,z,t));d['aux'][r]=q
    return torch.where(S158.X.hb[z][r][:,None,None],o[1],o[0])
def xl_step(st,sl,toks,m=None):
    S=sl.state['S'];q=[];z=23
    for r,it in enumerate(sl.items):
        if it is None: continue
        assert it['x']['rid']==J.rows[r]['rid'],('row moved',r);g=it['_gen']
        if XL.on[r] and g and g[-1]==XL.TE: XL.on[r]=False;XL.m[r]=0.;XL.off[r]=len(g)
        low=S158.X.ct[r]>=0
        if XL.on[r]: XL.want[1,r]+=low;XL.want[0,r]+=~low
        if XL.chk and (len(g)%4==0 or len(g)<4 or 0<=len(g)-XL.off[r]<4 or r in V2.U.pend): q.append((r,len(g),1 if low[z].all() else 2 if low[z].any() else 0,xl_both(S,r,z)))
        if r in V2.U.pend: V2.U.pend[r]=xl_both(S,r,z,XL.m[r])      # two139u compares the kernel's first decode with this
    out=st(sl,toks,m)
    for r,n,k,M0 in q:
        y=C.BUF['Y'][r].double();M0=M0.double();e=M0.square().sum((1,2));i=e>0;w=1+torch.tensor(XL.X[r,z],device=y.device).double()*bool(XL.on[r]);c=((y*M0).sum((1,2))/e.clamp_min(1e-300))[i];XL.smp.append((r,n,k,XL.on[r],float((c-w[i]).abs().max()),float(c.min())))
    return out
def xl_finish(out):""")
    rep("(a==XL.want[:,None]).all()","(a==XL.want.transpose(0,2,1,3)).all()");rep("np.abs(a-XL.want[:,None]).max()","np.abs(a-XL.want.transpose(0,2,1,3)).max()");rep("acc=a[:,0],","acc=a.transpose(0,2,1,3).astype(np.int32),");rep("np.savez(out+'.loss.npz'","np.savez_compressed(out+'.loss.npz'")
    rep("in all 24 layers","for every head");rep("writes under the extra loss: first store","head-writes under the extra loss: first store");return s
def text():
    import joint158;s,F=joint158.text()
    for a,b in(("CPUT=sys.argv[1:]==['cpu158'];CPS='c158'","CPUT=sys.argv[1:]==['cpu161'];CPS='c161'"),("os.environ['E93_MF']='8'","os.environ['E93_MF']='8'"),("import cpu158;cpu158.go(","import cpu161;cpu161.go("),
        ("(S['plan'],S['cmp'],S['plan2'],S['cmp2'])==('U8','U8h','HX1017','HX1017_u2') and C.NAME=='U8h'","(S['plan'],S['cmp'],S['plan2'],S['cmp2']) in CASES and C.NAME==S['cmp']"),("os.path.basename(os.environ['E194_PLANB'])=='HX1017.pt'","os.path.basename(os.environ['E194_PLANB'])==S['plan2']+'.pt'"),
        ("BN.install=lambda:install(rows)","BN.install=lambda:(install(rows),xl_install(rows))"),("J.nst+=1;return st(sl,toks,m)","J.nst+=1;return xl_step(st,sl,toks,m)"),("        eng.prefill,eng.step=prefill,step;return eng,ctx\n","        xl_build(eng);eng.prefill,eng.step=prefill,step;return eng,ctx\n"),
        ("def finish(out):\n","def finish(out):\n    xl_finish(out)\n"),("def main():\n",extra()+"def main():\n")): assert s.count(a)==1,(s.count(a),a);s=s.replace(a,b)
    return s,F
if __name__=='__main__':
    TAP='--tap' in sys.argv
    if TAP: sys.argv.remove('--tap')
    _t,__file__=text();__name__='joint161_driver'
    exec(compile(_t,'joint161(joint144.py)','exec'),globals());__name__='__main__'
    if TAP: import joint158;_w=joint158.wrap(globals())
    if CPUT: import cpu161;cpu161.go(sys.modules['__main__'])
    else:
        main()
        if TAP: assert _w.T.done
