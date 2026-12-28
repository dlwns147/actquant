"""joint210.py (step 210, arm T = arm X with ONE change: the subtractive quad dither of the 2-bit state codec at 3 bit too): joint187.py's text (read, not edited); the change itself is in the kernels and in the conversion (go210.py, kern210.py, d210.py), here only its write constants: the 3-bit store takes U3dz (run210l.sh: fitted under the dither) in place of U3z. 8, 6, 4, 2 bit, tables, prices, KV, ledger: X's"""
MID=[[f'V178w{w}',f'U{w}dz' if w==3 else f'U{w}z'] for w in(6,4,3,2)]
def files(C,mid):
    import os,numpy as np;assert [list(q) for q in mid]==MID,('other middle stores',mid);assert os.environ.get('E210_D3')=='1','arm T without its dither: start it through run210w.sh or k210.sh'
    import joint187;joint187.files(C,joint187.MID);d,u,z=(np.load(C.coef_path(n)) for n in('U3dz','U3du','U3z'));assert str(d['plan'])=='V178w3' and str(u['plan'])=='U3d' and set(d.files)==set(z.files) and all(np.array_equal(d[k],u[k]) for k in('ah','bh','ch','kap','tau')) and all(np.array_equal(d[k],z[k]) for k in z.files if k not in('bh','ch')) and not np.array_equal(d['bh'],z['bh']),'not the 3-bit constants of arm T'
    return True
def text():
    import joint187;s,F=joint187.text()
    for a,b in(("__import__('joint187').files(C,SPEC['mid'])","__import__('joint210').files(C,SPEC['mid'])"),("print('[j187] arm Y: state constants'","print('[j210] arm T, dither at 2 and 3 bit: state constants'")): assert s.count(a)==1,('joint210: the text has changed',s.count(a),a[:90]);s=s.replace(a,b)
    return s,F
