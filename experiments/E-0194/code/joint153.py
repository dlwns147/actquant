"""joint153.py (step 153 arm KAr, step 150 arm KD) = joint149.py (not edited, hash pinned; its composed text of joint144.py is taken and extended at run time). Two additions, both off unless the spec asks:
  KAr (spec 'cmp2r' = NAME of constants): the second store (the end plan) uses the constants cmp2r in a row while its extra loss is on (until the row's first </think>) and cmp2 after it. The compensation kernel is launched twice a layer,
      once per constant set, with MODE = 0 in the rows of the other set (cmp191k runs rows of MODE >= 2 only). cmp2r = cmp2 must give joint149.py's run bit for bit
  KD (row meta 'dbl' = 1): the log decay of every state head is doubled (gc * 2, step 37 / lin194k.py, 2611.40077) at every DECODED token, before and after </think>: target, queue and compensation of that step all use it.
      The prompt is read with the original decay (as step 37). Rows with dbl = 0 get gc * 1; a spec with no dbl row never touches gc
OUT.xr.npz: acc = writes under cmp2r counted inside the graph [layers, rows] (= the writes under the extra loss); dec = summed (exp(gc) - 1) of the ORIGINAL gc per head over decoded tokens [layers, rows, 32]; n = those tokens [rows]
usage: joint153.py --spec S --out O | joint153.py cpu153 (spec E191 specs/$CPS153.json, default s153; 6 rows)"""
import os,sys,hashlib
DH_=os.path.dirname(os.path.abspath(__file__))
def text():
    F=os.path.join(DH_,'joint149.py');h=hashlib.md5(open(F).read().encode()).hexdigest();assert h==H149,('joint149.py has changed',h)
    sys.path.append(DH_);import joint149
    s,F4=joint149.text()
    for a,b in(("CPUT=sys.argv[1:]==['cpu149'];CPS='s149'","CPUT=sys.argv[1:]==['cpu153'];CPS=os.environ.get('CPS153','s153')"),
        ("('U8','U8a','A2','A2'))","('U8','U8a','A2','A2'),('U8','U8h','DB7','DB7_u2'))"),
        ("x.copy_(x.float().mul_(1+XL.F[k,j]*u[:,None]))\n","x.copy_(x.float().mul_(1+XL.F[k,j]*u[:,None]))\n    xr_layer(j)\n"),
        ("(install(rows),xl_install(rows))","(install(rows),xl_install(rows),xr_install(rows))"),("    xl_finish(out)\n","    xl_finish(out)\n    xr_finish(out)\n"),("def main():\n",EXTRA+"def main():\n"),("import cpu149;cpu149.go(","import cpu153;cpu153.go(")):
        assert s.count(a)==1,(s.count(a),a);s=s.replace(a,b)
    return s,F4
H149='2c741c1ec629f452997933f5293a98ed'
EXTRA='''
class XR: on=False;dbl=False;K9=None;co={};mr={};ma={};gb={};acc=None;dec=None;n=None;fac=None;CO=None
def xr_layer(j):
    """after the extra loss of layer j, before its launches: rows of the two constant sets by XL.m (1 = loss on)"""
    if not XR.on: return
    md=V2.W.d[j]['mode']
    if j not in XR.mr: XR.mr[j]=torch.zeros_like(md);XR.ma[j]=torch.zeros_like(md)
    a=XR.mr[j];a.copy_(XL.m);a.mul_(md);XR.ma[j].copy_(md);XR.ma[j].sub_(a);XR.acc[j].add_(a>=2)
def comp_r(*a):
    """cmp191k.comp(L,d,X,Y,kc,gc,bc,co,cs,mode,tt,kap,tau,ly,dm,l2,Hk), once per constant set"""
    a=list(a);j=a[13];b=list(a);b[7]=XR.co[j];b[9]=XR.mr[j];a[9]=XR.ma[j];XR.K9.comp(*b);XR.K9.comp(*a)
def xr_install(rows):
    XR.on='cmp2r' in SPEC;dbl=[int(x['meta'].get('dbl',0)) for x in rows];XR.dbl=any(dbl);N=len(rows)
    if XR.on:
        Z=np.load(C.coef_path(SPEC['cmp2r']));A=np.load(C.coef_path(SPEC['cmp2']));assert str(Z['plan'])==SPEC['plan2'] and float(Z['kap'])==float(A['kap']) and float(Z['tau'])==float(A['tau'])
        XR.CO=np.stack([Z[x] for x in('ah','bh','ch')],-1).astype(np.float32);assert XR.CO.shape==(24,32,3) and np.isfinite(XR.CO).all()
        XR.K9=V2.SW.K9;V2.SW.K9=types.SimpleNamespace(m0=XR.K9.m0,comp=comp_r);d=XR.CO-np.stack([A[x] for x in('ah','bh','ch')],-1).astype(np.float32)
        print(f"[j153] constants while the extra loss is on: {SPEC['cmp2r']}, after: {SPEC['cmp2']}; heads that differ {int((d!=0).any(-1).sum())} of 768, mean change of bh, ch over them {d[...,1:][(d!=0).any(-1)].mean(0).tolist() if (d!=0).any() else 0}",flush=True)
    b0=BN.EI.build
    def build(*a,**k):
        eng,ctx=b0(*a,**k);dev=eng.dev;XR.acc=torch.zeros(24,N,device=dev);XR.dec=torch.zeros(24,N,32,device=dev);XR.n=torch.zeros(N,device=dev)
        if XR.on: XR.co={j:torch.tensor(XR.CO[j],device=dev).contiguous() for j in range(24)}
        XR.fac=torch.tensor([2. if d else 1. for d in dbl],device=dev).view(N,1);return eng,ctx
    BN.EI.build=build
    if XR.dbl:
        s1=BN.ls126.step_ls
        def step_d(GS,s,j,qc,kc,vc,gc,bc,*a):
            if j not in XR.gb: XR.gb[j]=torch.empty_like(gc)
            g=XR.gb[j];g.copy_(gc);g.view(N,-1).mul_(XR.fac)
            live=(V2.W.d[j]['mode']>=2).float();XR.dec[j].add_((gc.view(N,-1).float().exp()-1)*live[:,None])
            if j==0: XR.n.add_(live)
            return s1(GS,s,j,qc,kc,vc,g,bc,*a)
        BN.ls126.step_ls=step_d
    print(f'[j153] rows with the doubled decay: {sum(dbl)} of {N} (decode only)',flush=True)
def xr_finish(out):
    a=XR.acc.cpu().numpy();d=XR.dec.cpu().numpy();n=XR.n.cpu().numpy();np.savez(out+'.xr.npz',acc=a,dec=d,n=n,rids=[x['rid'] for x in J.rows],cmp2r=SPEC.get('cmp2r',''),dbl=[int(x['meta'].get('dbl',0)) for x in J.rows])
    if XR.on:
        ok=(a==XL.want[1][None]).all();ok or J.bad.append(('writes under cmp2r against writes under the extra loss in the second store',np.abs(a-XL.want[1][None]).max()))
        w=V2.W.cnt.cpu().numpy();print(f"[j153] second-store writes by constants: {SPEC['cmp2r']} {int(a[0].sum())} (= writes under the extra loss in all 24 layers: {bool(ok)}), {SPEC['cmp2']} {int((w-a[0]).sum())}",flush=True)
    if XR.dbl:
        i=n>0;x=(d[:,i].sum(1)/n[i].sum())
        print(f'[j153] doubled decay at {int(n.sum())} decoded tokens; one more application of each head\\'s own decay a write: sum over 768 heads {x.sum():.3f}, mean {x.mean():.5f}, heads below -.01: {int((x<-.01).sum())}',flush=True)
'''
if __name__=='__main__': _t,__file__=text();exec(compile(_t,'joint153(joint149.py)','exec'),globals())
