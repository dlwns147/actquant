"""joint166.py (step 166, static rivals) = joint138.py, whose text is read at run time (not edited, hash pinned), kinds SPs (all stored KV at signed 2 bit from the start) and PMK (PM-KVQ as arm P), for the smoke LzO; spec 'codec':
  nearest  (arms cSG, cPG) the published state codec of GGA + PW, 2610.39931, as arm n-DB7 of E-0189 ran it (run189.sh n: E170_DM=0, br184q.step_ls_q): nearest rounding, PW queue of 8 writes in FP8 (E4M3 + FP32 scale).
           No quad phase, no read-shaped rounding (RSR), no compensation constants: none of the three kernels is launched. Action 'rsr' of the specs only starts the row's bookkeeping here. spec cmp = 'NONE'
  comp     (arm cSA) cmp191.step_cmp as joint138.py (quad phase + RSR + constants cmp), with the extra loss of old content of joint149.py (meta.res = array of RES78.npz, meta.gate = 1: from the first decoded token to the row's own first </think>)
           and, spec 'cmp2r', other constants while that loss is on (joint153.py): the compensation kernel runs twice a layer, once per constant set, over disjoint rows
OUT.loss.npz (codec comp): off = tokens emitted when the loss went off (-1 never), want / acc [2, rows]: writes under the loss, writes under cmp2r (= the same writes), as decided here / as counted in the graph; smp as joint149.py
env: as joint138.py; E191_CMP must name a file of constants of the plan (read by cmp191.py at import): for codec nearest it is loaded and thrown away
usage: joint166.py --spec S --out O"""
import os,sys,hashlib
DH_=os.path.dirname(os.path.abspath(__file__));H138='5d2a1766d66a0723033051f2f220f150'
EXTRA='''
class XL: TE=248069;act=False;X=None;F={};m=None;acc=None;on=None;want=None;off=None;smp=[];chk=CHK;two=False;mr={};ma={};co={};CO=None;K9=None
def step_near(GS,s,j,qc,kc,vc,gc,bc,o,L,d,SS,l2,m,Hh,Hk,DK,DV,MM,NW,NWC,PER):
    """E-0189 br184q.step_ls_q; mode 2 (rows started by 'rsr') runs as mode 1"""
    mode=d['mode'];assert d170.DM==0 and d170.kw(j,d)=={}
    if j not in C.CS: C.CS[j]=(torch.zeros(L.H,3,device=SS.device),torch.zeros(m,L.H,5,device=SS.device))
    GS.step(qc,kc,vc,gc,bc,o,L,d,SS,L.xcls,l2,m,Hh,Hk,DK,DV,MM,NW=NW,nw=NWC,per=PER,mode=mode.clamp(max=1),msel=1);L32,d32=BN.ls126.lay32(L,d,m)
    GS.step(qc,kc,vc,gc,bc,o,L32,d32,SS,L32.xcls,l2,m,Hh,Hk,DK,DV,MM,NW=NW,nw=NWC,per=None,mode=mode,msel=0,qsh=0);C.CS[j][1][...,0].add_((mode>=2).float()[:,None])
def xl_layer(j,L,d):
    """before the launches of layer j: stored matrix x (1 + x) in the rows under the loss (joint149.py); rows of the two constant sets"""
    x=d['aux'];md=d['mode']
    if j not in XL.F:
        f=torch.zeros(x.shape,device=x.device);assert x.dtype==torch.float16 and x.shape[0]==len(XL.X)
        for h,(b,co,ao,nb,na) in enumerate(L.heads): assert b<16;nr=128*128//32 if b==2 else 128;assert na-nr==128;f[:,ao+nr:ao+na]=torch.tensor(XL.X[:,j,h],device=x.device)[:,None]
        XL.F[j]=f;XL.mr[j]=torch.zeros_like(md);XL.ma[j]=torch.zeros_like(md)
    u=XL.m*(md>=2);XL.acc[0,j].add_(u);x.copy_(x.float().mul_(1+XL.F[j]*u[:,None]));a=XL.mr[j];a.copy_(XL.m);a.mul_(md);XL.ma[j].copy_(md);XL.ma[j].sub_(a);XL.acc[1,j].add_(a>=2)
def step_loss(GS,s,j,qc,kc,vc,gc,bc,o,L,d,*a): xl_layer(j,L,d);return C.step_cmp(GS,s,j,qc,kc,vc,gc,bc,o,L,d,*a)
def comp_two(*a):
    """cmp191k.comp(L,d,X,Y,kc,gc,bc,co,cs,mode,tt,kap,tau,ly,dm,l2,Hk), once per constant set"""
    a=list(a);j=a[13];b=list(a);b[7]=XL.co[j];b[9]=XL.mr[j];a[9]=XL.ma[j];XL.K9.comp(*b);XL.K9.comp(*a)
def xl_install(rows):
    N=len(rows);XL.act=SPEC['codec']=='comp';res=[x['meta'].get('res') for x in rows];XL.on=np.ones(N,bool);XL.want=np.zeros((2,N),int);XL.off=np.full(N,-1);assert SPEC['codec'] in('comp','nearest') and BN.ls126.step_ls is C.step_cmp and all(x['meta'].get('gate')==1 for x in rows) and set(res)==({'A2F'} if XL.act else {'NONE'}),(SPEC['codec'],set(res))
    if XL.act:
        P=os.path.join(os.path.dirname(C.coef_path(C.NAME)),'RES78.npz');Z=np.load(P);XL.X=np.stack([Z[a] for a in res]).astype(np.float32);assert (XL.X<=0).all() and (XL.X>-.5).all();n2=SPEC.get('cmp2r',C.NAME);Z,A=np.load(C.coef_path(n2)),np.load(C.coef_path(C.NAME));assert str(Z['plan'])==str(A['plan'])==SPEC['plan'] and float(Z['kap'])==float(A['kap']) and float(Z['tau'])==float(A['tau'])
        XL.CO=np.stack([Z[x] for x in('ah','bh','ch')],-1).astype(np.float32);assert XL.CO.shape==(24,32,3) and np.isfinite(XL.CO).all();XL.K9=C.K9;C.K9=types.SimpleNamespace(m0=XL.K9.m0,comp=comp_two);BN.ls126.step_ls=step_loss
        print(f"[j166] codec quad + RSR + constants {C.NAME}, {n2} while the extra loss is on (heads that differ {int((XL.CO!=C.CO).any(-1).sum())}); extra loss A2F: {int((XL.X!=0).any(0).sum())} heads, sum {XL.X.sum((1,2)).min():.2f} a row, off at a row's own </think>",flush=True)
    else: d170.DM=0;C.CO[:]=0;BN.ls126.step_ls=step_near;print('[j166] codec nearest rounding + FP8 queue of 8 writes (E-0189 n-*), no quad phase, no RSR, no constants',flush=True)
    b0=BN.EI.build
    def build(*a,**k):
        eng,ctx=b0(*a,**k);st=eng.step;dev=eng.dev;XL.m=torch.ones(N,device=dev);XL.acc=torch.zeros(2,24,N,device=dev);XL.co={j:torch.tensor(XL.CO[j],device=dev).contiguous() for j in range(24)} if XL.act else {};lay=eng.state_store.lay;z=23
        def step(sl,toks,m=None):
            if not XL.act: return st(sl,toks,m)
            q=[]
            for r,it in enumerate(sl.items):
                if it is None: continue
                assert it['x']['rid']==J.rows[r]['rid'],('row moved',r);g=it['_gen']
                if XL.on[r] and g and g[-1]==XL.TE: XL.on[r]=False;XL.m[r]=0.;XL.off[r]=len(g)
                XL.want[:,r]+=XL.on[r]
                if XL.chk and (len(g)%4==0 or len(g)<4 or 0<=len(g)-XL.off[r]<4): q.append((r,len(g),R.SWM.mat(lay[z],sl.state['S'][z],r,z,int(d170.TT[r])-1)))
            out=st(sl,toks,m)
            for r,n,M0 in q: y=C.BUF['Y'][r].double();M0=M0.double();e=M0.square().sum((1,2));i=e>0;w=1+torch.tensor(XL.X[r,z],device=y.device).double()*bool(XL.on[r]);c=((y*M0).sum((1,2))/e.clamp_min(1e-300))[i];XL.smp.append((r,n,1,XL.on[r],float((c-w[i]).abs().max()),float(c.min())))
            return out
        eng.step=step;return eng,ctx
    BN.EI.build=build
def xl_finish(out):
    if not XL.act:
        if d170.DM or any(float(C.CS[j][1][...,1:].abs().sum()) for j in C.CS): J.bad.append('codec nearest: a kernel of ours ran')
        return
    a=XL.acc.cpu().numpy();s=np.array(XL.smp,float).reshape(-1,6);ok=(a==XL.want[:,None]).all();ok or J.bad.append(('writes under the extra loss / cmp2r, graph against wanted',np.abs(a-XL.want[:,None]).max()));on=s[:,3]==1
    if len(s) and not(s[:,4].max()<2e-3 and (s[~on,5]==1).all()): J.bad.append(('matrix read against 1 + x',s[:,4].max(),s[~on,5].min() if (~on).any() else None))
    np.savez(out+'.loss.npz',rids=[x['rid'] for x in J.rows],off=XL.off,want=XL.want,acc=a[:,0],smp=s,res=[x['meta']['res'] for x in J.rows]);print(f"[j166] writes under the extra loss and under {SPEC.get('cmp2r',C.NAME)}: {int(XL.want[0].sum())}, as counted in the graph in all 24 layers: {bool(ok)}; rows whose thinking ended {int((XL.off>0).sum())} of {len(XL.off)}"+(f'; matrix read = stored x (1 + x) in {int(on.sum())} samples (largest difference {s[on,4].max() if on.any() else 0:.1e}, smallest slope {s[on,5].min() if on.any() else 1:.4f}), = stored in {int((~on).sum())} without' if len(s) else ''),flush=True)
'''
def text():
    F=os.path.join(DH_,'joint138.py');s=open(F).read();h=hashlib.md5(s.encode()).hexdigest();assert h==H138,('joint138.py has changed',h)
    a0="(S['plan'],S['cmp']) in(('HX1017','HX1017_u2'),('HX1017','P103_HX1017'),('G8','P110_G8'),('I7','P110_I7'))";a1="S['plan'] in('G8','I7','U4S','U6','HX1017')"
    for a,b in(("assert S['mode']=='gen' and C.NAME==S['cmp'] and "+a0,"assert S['mode']=='gen' and (S['plan'],S['cmp'],S['codec'],S['pb']) in(('DB7','NONE','nearest',6998368),('A2','A2','comp',6998368)) and (S['cmp']=='NONE' or C.NAME==S['cmp']) and all(x['meta']['j'] in('SPs','LzO','PMK') for x in rows)"),(a1,"True"),
        ("BN.install=lambda:install(rows)","BN.install=lambda:(install(rows),xl_install(rows))"),("def finish(out):\n","def finish(out):\n    xl_finish(out)\n"),("def main():\n",EXTRA+"def main():\n")): assert s.count(a)==1,(s.count(a),a);s=s.replace(a,b)
    return s,F
if __name__=='__main__': _t,__file__=text();exec(compile(_t,'joint166(joint138.py)','exec'),globals())
