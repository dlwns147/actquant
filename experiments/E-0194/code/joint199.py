"""joint199.py (step 199, arm O = arm X WITHOUT the write correction; user 12-28 09:2x): joint187.py's text (read, not edited), all constants b = c = 0 at 8, 6, 4, 3, 2 bit (U{w}o_cmp.npz by mk199.py; a = 0, prompt scale 1 as in X). Same codec (quad phase, RSR, PW queue), widths, order, token of every lowering, KV, ledger, items, seeds: the correction is the ONLY difference"""
MID=[[f'V178w{w}',f'U{w}o'] for w in(6,4,3,2)]
def files(C,mid):
    import numpy as np;assert [list(q) for q in mid]==MID,('other middle stores',mid)
    for p,c in mid+[['U8','U8o']]:
        z,u=(np.load(C.coef_path(n)) for n in(c,c[:2]+'z'));assert str(z['plan'])==p and all(np.array_equal(z[k],u[k]) for k in u.files if k not in('bh','ch')) and not any(z[k].any() for k in('ah','bh','ch')),('not the constants of arm O',c)
    return True
def text():
    import joint187;s,F=joint187.text()
    for a,b in(("__import__('joint187').files(C,SPEC['mid'])","__import__('joint199').files(C,SPEC['mid']) and not C.CO.any()"),("print('[j187] arm Y: state constants'","print('[j199] arm O: state constants, all zero'"),
        ("CASES=(('U8','U8z','A2','A2'),)","CASES=(('U8','U8o','A2','A2'),)"),("assert SPEC['cmp']==C.NAME=='U8z' and","assert SPEC['cmp']==C.NAME=='U8o' and")): assert s.count(a)==1,('joint199: the text has changed',s.count(a),a[:90]);s=s.replace(a,b)
    assert 'U8z' not in s.replace('U8z\'] >','');return s,F
