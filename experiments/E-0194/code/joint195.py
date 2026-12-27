"""joint195.py (step 195, arm K = arm X + the forgetting that OUR PRICE asks for): joint187.py's text (read, not edited). A head that comes down to 4, 3 or 2 bit writes with a further loss x[head] <= 0 of old content from then on, over the WHOLE rest of the text (no stop at </think>); at 8 and 6 bit none.
  x        k195.npz (price195.py): least closed-loop damage of whole texts of the original at 4 + 3 + 2 bit, one value a head; not chosen by ending or accuracy
  stores   middle stores 4, 3, 2 bit take constants U{w}k = U{w}z + x (mk195.py); 8 and 6 bit as arm Y. The damage left with x is in the order of lowering too (tables of mk195.py)"""
MID=[['V178w6','U6z']]+[[f'V178w{w}',f'U{w}k'] for w in(4,3,2)]
def loss():
    import os,numpy as np;return np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','k195.npz'))['x'].reshape(24,32)      # state179.py puts 0 where a width is not on a head's menu
def files(C,mid):
    import os,numpy as np;assert [list(q) for q in mid]==MID,('other middle stores',mid);t=np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','k195.npz'))['x'].reshape(24,32)
    for p,c in mid:
        z,u=(np.load(C.coef_path(n)) for n in(c,c[:2]+'u'));assert str(z['plan'])==p and all(np.array_equal(z[k],u[k]) for k in('ah','bh','ch','kap','tau')) and not z['ah'].any() and z['use'].all() and np.array_equal(z['x'],t if c[2]=='k' else 0*t),('not the constants of arm K',c)
    return True
def text():
    import joint187;s,F=joint187.text()
    for a,b in(("__import__('joint187').files(C,SPEC['mid'])","__import__('joint195').files(C,SPEC['mid'])"),("print('[j187] arm Y: state constants'","print('[j195] arm K: state constants'"),
        ("not any(x.any() for x in S158.X.xl) and not any(","not S158.X.xl[0].any() and all(np.array_equal(x,np.where(u,__import__('joint195').loss(),0).astype(np.float32)) and x.any() for x,u in zip(S158.X.xl[1:],S158.X.use[1:])) and not any("),
        ("if XL.on[r] and g and g[-1]==XL.TE: ","if 0: ")): assert s.count(a)==1,('joint195: the text has changed',s.count(a),a[:90]);s=s.replace(a,b)
    return s,F
