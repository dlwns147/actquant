"""cpu146p.py: CPU test of peak146p.py = cpu146o.py's, with the two holders of r1954 in the stand-in: the engine's row view (aliases of codes, scales, queue; kept by eng._cur_slice and by the running step) and packed98._wrap_gga's record of the last fit. Run with peak146o.py it must FAIL"""
import os
def go(Mo):
    s=open(os.path.join(Mo.CODE,'cpu146.py')).read();a="e.step(sl,None,1);it['_gen'].append(0)\n"
    for a,b in((" and cnt[0] and cnt[1]"," and not cnt[0] and cnt[1]==2*(x['n_end']-1),(done,cnt)"),(a,a+"        sl.items[0]=None;sl.lens[0]=0;sl.done.pop(0,None)      # br185.fin\n"),
        ("k=mk146.check(q","kd and [__import__('shutil').copy(out+e,f'{kd}/{Mo.CPS}.jsonl'+e) for e in('.p146n.npz','.raw146.json') if os.path.exists(out+e)];k=mk146.check(q"),
        ("    U.fits();","    U.fits();box={};fit0=SC.fit_codes\n    def fit_rec(*a,**k): o=fit0(*a,**k);box['v']=o;return o\n    SC.fit_codes=fit_rec\n    "),
        ("C.BUF.setdefault('Y',z(1,32,128,128));S=sl.state['S']","C.BUF.setdefault('Y',z(1,32,128,128));S=sl.state['S'];v=sl.views.get(1)\n            if v is None: v=sl.views[1]=types.SimpleNamespace(state=dict(S={j:{n:(t[:1] if torch.is_tensor(t) and t.dim() else t) for n,t in d.items()} for j,d in S.items()}))\n            s._cur_slice=v"),
        ("{'S':{q:dict(codes=st[q]['codes'],aux=st[q]['aux'],f32=X[q][None])}},[torch.tensor([0])])\n","{'S':{q:dict(codes=st[q]['codes'],aux=st[q]['aux'],f32=X[q][None])}},[torch.tensor([0])])\n        box.clear()      # quantize() empties it in the engine\n")): assert s.count(a)==1,(a,s.count(a));s=s.replace(a,b)
    n=dict(__name__='cpu146');exec(compile(s,'cpu146.py','exec'),n);n['go'](Mo)
