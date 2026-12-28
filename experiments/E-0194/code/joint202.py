"""joint202.py (step 202, arm J = arm X whose write correction does NOT follow the width; partner p100): joint187.py's text (read, not edited); 8 bit as X (U8z), at 6, 4, 3, 2 bit every head KEEPS its own 8-bit b, c (U{w}j_cmp.npz by mk202.py). Same codec, widths, order, token of every lowering, KV, ledger, items, seeds: X and J write alike until a head's first cut"""
MID=[[f'V178w{w}',f'U{w}j'] for w in(6,4,3,2)]
def files(C,mid):
    import numpy as np;assert [list(q) for q in mid]==MID,('other middle stores',mid);e=np.load(C.coef_path('U8z'))
    for p,c in mid:
        z,u=(np.load(C.coef_path(n)) for n in(c,c[:2]+'z'));assert str(z['plan'])==p and all(np.array_equal(z[k],u[k]) for k in u.files if k not in('bh','ch')) and np.array_equal(z['bh'],e['bh']) and np.array_equal(z['ch'],e['ch']) and not z['ah'].any() and not np.array_equal(z['bh'],u['bh']),('not the constants of arm J',c)
    return True
def text():
    import joint187;s,F=joint187.text()
    for a,b in(("__import__('joint187').files(C,SPEC['mid'])","__import__('joint202').files(C,SPEC['mid'])"),("print('[j187] arm Y: state constants'","print('[j202] arm J: state constants, 8-bit pair kept'")): assert s.count(a)==1,('joint202: the text has changed',s.count(a),a[:90]);s=s.replace(a,b)
    return s,F
