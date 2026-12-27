"""state179.py (step 179): state159b.py (its text read here, not edited) with middle stores that a state PATH 8 > 6 > 4 > 3 > 2 needs. Imported by joint179w.py only.
  width     one store for each of 6, 4, 3, 2 bit (plans V178w{w}, one width in all heads), so a head may stop at any of them, also at or below its A2 width; state159b allowed only widths above the last store's. Store 1 (A2) stays for tables with "s" (arm R)
  menu      which head may have a width: cells178.npz minus the widths left out ('cells', 'drop' in the head of the spec), or A2 itself has the head there. 'use' in V178cw*.npz means something else (the heads fitted anew)
  loss x    in V178cw*.npz x is the WHOLE loss of a write while the row thinks, A2F's part in it. state159b's x acts always and on top of A2F, so it is off here (zeros, no launch); X.xl hands x to the driver, which uses it in place of A2F's and under the same mask (first decoded token to the row's </think>)
  2 bit     state159b's loss map refused it; with no x of its own there is no map"""
import os
_f=os.path.join(os.path.dirname(os.path.abspath(__file__)),'state159b.py');_q=open(_f).read()
for _a,_b in(("assert not (use&(last>=w.wid)).any(),'a middle width not above the last one';",""),("assert 2<b<16 and na==256;f[ao+128:ao+256]=float(x[h]);i[ao:ao+256]=h","assert not x[h]"),
    ("def lose(w,g,j): f,i=w.F[j];a=w.d[j]['aux'];a.copy_(a.float().mul_(1+f*(g>=2)[:,i]))","def lose(w,g,j): pass"),
    ("Z['use'].astype(bool),Z['x'])","allowed(int(p[5:]),d));m=X.M[-1];assert m.wid==int(p[5:]);x=np.where(X.use[-1],Z['x'],0.);assert (x<=0).all() and (x>-.5).all(),(c,x.min());X.xl.append(x.astype(np.float32))"),
    ("def clear(): X.M,X.wid,X.use,X.names=[],[],[],[]","def clear(): X.M,X.wid,X.use,X.names,X.xl=[],[],[],[],[]"),("use=[];names=[]","use=[];names=[];xl=[];cells=None;drop=()")): assert _q.count(_a)==1,(_q.count(_a),_a);_q=_q.replace(_a,_b)
exec(compile(_q,'state179(state159b.py)','exec'),globals())
def menu(spec):
    c=spec.get('cells');X.cells=c and np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)),os.path.basename(c)));X.drop=tuple(spec.get('drop',()));assert bool(c) or not spec.get('mid'),'middle stores without the list of served heads'
def allowed(w,d):
    last=np.array([W.L[q].bits for q in range(len(W.L))]);u=last==w
    return u if w in X.drop else u|X.cells[f's{w}'].reshape(u.shape)
