"""peak146p.py = peak146o.py (text read at run time, hash pinned, not edited); only the CONVERSION of the state is repaired after r1954 (JK over its cap in 521 of 1,198 steps, two causes, both found to the byte):
1. 12,976,128 B at the conversion: the old codes and scales of all 24 layers. The loop set them free in the store layer by layer, but the engine's row view (engine98i.RowView, held by eng._cur_slice and by the running step) aliases them until the next step. Now the view's entries of layer i go together with the store's, before layer i's new tensors are made.
2. 6,307,872 B from then on: packed98._wrap_gga records the last return of statecodecs.fit_codes (values, levels, row factors, column factors, mask) in a closure ('box') that only quantize() empties; ls126._write calls fit_codes directly. Now the box is emptied after every layer.
Also released: the coder's index tables of the old layer as soon as its matrix is decoded; base._pd (the old plan's bits and weights on the device, read by the coder only).
Nothing else is changed: same encoder call on the same matrix at the same phase; the reference, the cap and the checks are peak146o's. After each layer, outside the measured window, the layer is encoded once more the former way (all tables kept, fresh tensors) and compared byte by byte.   owner() no longer names its own variables.   peak146p.py cpu146"""
import os,sys,hashlib
C_=os.path.dirname(os.path.abspath(__file__))
def src():
    s=open(os.path.join(C_,'peak146o.py')).read();h=hashlib.md5(s.encode()).hexdigest();assert h=='cbfc0bf2adb0847fb3deff17dae6d4c5',('peak146o.py has changed',h);n=dict(__name__='x',__file__=os.path.join(C_,'peak146o.py'));exec(s[:s.rindex("if __name__!='__main__'")],n);return n
def text_p():
    s=src()['text_o']();i=s.index('def owner(t,depth=5):');j=s.index('def named():');s=s[:i]+OWNER+s[j:]
    for a,b in(("sl.views.clear();keep=dict(d170.CUR);E=[]","vs=[*sl.views.values(),getattr(Z.eng,'_cur_slice',None)];sl.views.clear();keep=dict(d170.CUR);E=[]"),
        ("            XA=SW.mat(ss.lay[j],d,0,j,t)\n            if not Z.both: d['codes']=d['aux']=None;N[j]=mk(j)\n","            XA=SW.mat(ss.lay[j],d,0,j,t);KEEP or PR._PL.clear()\n            if not Z.both: d['codes']=d['aux']=None;unview(vs,S,j);N[j]=mk(j)\n"),
        ("            finally: d170.CUR.update(keep)\n            if not Z.both: d.update(N.pop(j))\n","            finally: d170.CUR.update(keep)\n            unbox()\n            if not Z.both: d.update(N.pop(j))\n"),
        ("        event('state layer to the end plan',g,layer=j)\n","        event('state layer to the end plan',g,layer=j);former(j,XR,d if not Z.both else N[j],stub,mk,ia,t)\n"),
        ("S[j].update(N.pop(j));XB=","S[j].update(N.pop(j));unview(vs,S,j);XB="),
        ("    for j in S: ss.lay[j]=Z.LB[j];C.CS[j]=","    getattr(ss.base,'_pd',{}).clear()\n    for j in S: ss.lay[j]=Z.LB[j];C.CS[j]="),
        ("g=G_.setdefault(k,[0,0,None]);","g=G_.setdefault(k,[0,0,None]);Z.mine|={id(g),id(G_)};"),
        ("def report(out):",FREE+"def report(out):"),
        ("import cpu146o;cpu146o.go(","import cpu146p;cpu146p.go(")): assert s.count(a)==1,(s.count(a),a);s=s.replace(a,b)
    return s
FREE=r'''def unview(vs,S,j):
    """the engine's row views let go of layer j's old codes and scales"""
    for v in vs:
        e=((getattr(v,'state',None) or {}).get('S') or {}).get(j)
        if e is not None and e is not S[j]: e['codes']=e['aux']=None
def boxes():
    """packed98._wrap_gga's record of the last fit, through the wrappers around statecodecs.fit_codes"""
    import statecodecs as SC
    o=[];q=[SC.fit_codes];seen=set()
    while q:
        f=q.pop()
        if id(f) in seen: continue
        seen.add(id(f))
        for n,c in zip(getattr(getattr(f,'__code__',None),'co_freevars',()),getattr(f,'__closure__',None) or ()):
            try: v=c.cell_contents
            except ValueError: continue
            if n=='box' and isinstance(v,dict): o.append(v)
            elif callable(v): q.append(v)
    return o
def unbox():
    b=boxes();b or Z.bad.append('the record of the last fit was not found');[x.pop('v',None) for x in b]
def former(j,XR,d,stub,mk,ia,t):
    """not measured: layer j encoded the way peak146 to peak146o did, from the same matrix; bytes"""
    n=mk(j);k=dict(d170.CUR);d170.CUR.update(layer=j,t=t)
    try: ls126._write(stub,{'S':{j:dict(n,f32=XR.to(ia.device)[None])}},[ia])
    finally: d170.CUR.update(k)
    unbox();KEEP or PR._PL.clear();f=lambda x:x.reshape(-1).view(BR0);ok=all(torch.equal(f(n[q]),f(d[q])) for q in('codes','aux'));tally('converted layer: codes and scales = the former conversion\'s, byte for byte',ok)
'''
OWNER=r'''def _key(r,c):
    for k,v in r.items():
        if v is c: return str(k)[:40]
def owner(t,depth=6):
    """a path of names that holds the tensor; the variables of this search are not told"""
    o=[];c=t;seen=set()
    for _ in range(depth):
        seen.add(id(c));q=gc.get_referrers(c);q=[r for r in q if id(r) not in seen and id(r) not in Z.mine and type(r).__name__ not in('frame','list_iterator','tuple_iterator','cell' if isinstance(c,torch.Tensor) and not o else '')];q.sort(key=lambda r:(not isinstance(r,dict),isinstance(r,(list,tuple))));r=q[0] if q else None;q=None
        if r is None: break
        if isinstance(r,dict): o.append(f'[{_key(r,c)}]')
        elif isinstance(r,(list,tuple)): o.append('[]')
        elif type(r).__name__=='cell': o.append('(closure)')
        elif type(r).__name__=='function': o.append(f'{r.__module__}.{r.__qualname__}');break
        else: o.append(f"{type(r).__name__}.{_key(getattr(r,'__dict__',{}),c)}")
        c=r;r=None
        if isinstance(c,dict) and '__name__' in c: o.append('module '+str(c['__name__']));break
    return ' < '.join(o)
'''
if __name__!='__main__': raise ImportError('a program, not a module')
_t=text_p();exec(compile(_t,'peak146p(peak146o(peak146n(peak146.py)))','exec'),globals())
