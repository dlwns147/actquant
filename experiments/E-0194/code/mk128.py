"""mk128.py (container, CPU): step 128: plan E32 = mk126's W32 with every window divided by its own total benefit (2 bit minus 8 bit, summed over heads)"""
import os
s=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'mk126.py')).read()
def r(a,b):
    global s
    assert s.count(a)==1,a;s=s.replace(a,b)
r("(('W32','w',2),('V32','w',1),('W16b','b',2))","(('E32','w',2),)")
r("c=np.nanmean(np.concatenate([np.load(A+f'E-0191/out/f/{f}.npz')['st_G'][...,:e].sum(-1) for f in F[t]]),(0,1)).reshape(768,5)",
"q=np.nanmean(np.concatenate([np.load(A+f'E-0191/out/f/{f}.npz')['st_G'][...,:e].sum(-1) for f in F[t]]),1).reshape(-1,768,5);assert len(q)==32,q.shape;B=np.nansum(q[:,:,W.index(2) if isinstance(W,(list,tuple)) else list(W).index(2)]-q[:,:,list(W).index(8)],1);assert (B>0).all();print('widths',list(W),'share of benefit by window, sorted',np.sort(B/B.sum())[::-1][:6].round(3));c=np.nanmean(q/B[:,None,None],0)")
exec(compile(s,'mk128','exec'))
