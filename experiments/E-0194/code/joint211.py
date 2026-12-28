"""joint211.py (step 211, arm B = arm X with ONE change: the 2-bit state codec rounds to the nearest level, without the subtractive quad dither): joint187.py's text (read, not edited); the change itself is in the kernels and in the conversion (go211.py, d211.py), here only its write constants: the 2-bit store takes U2nz (run211l.sh: fitted under nearest rounding) in place of U2z. 8, 6, 4, 3 bit, tables, prices, KV, ledger: X's"""
MID=[[f'V178w{w}',f'U{w}nz' if w==2 else f'U{w}z'] for w in(6,4,3,2)]
def files(C,mid):
    import os,numpy as np;assert [list(q) for q in mid]==MID,('other middle stores',mid);assert os.environ.get('E211_ND')=='1','arm B with the dither: start it through run211w.sh or k211.sh'
    import joint187;joint187.files(C,joint187.MID);d,u,z=(np.load(C.coef_path(n)) for n in('U2nz','U2nu','U2z'));assert str(d['plan'])=='V178w2' and str(u['plan'])=='U2n' and set(d.files)==set(z.files) and all(np.array_equal(d[k],u[k]) for k in('ah','bh','ch','kap','tau')) and all(np.array_equal(d[k],z[k]) for k in z.files if k not in('bh','ch')) and not np.array_equal(d['bh'],z['bh']),'not the 2-bit constants of arm B'
    return True
def text():
    import joint187;s,F=joint187.text()
    for a,b in(("__import__('joint187').files(C,SPEC['mid'])","__import__('joint211').files(C,SPEC['mid'])"),("print('[j187] arm Y: state constants'","print('[j211] arm B, no dither: state constants'")): assert s.count(a)==1,('joint211: the text has changed',s.count(a),a[:90]);s=s.replace(a,b)
    return s,F
