"""joint187.py (step 187, arm Y = arm Q with nothing added): joint179w.py's text (read at run time, nothing is edited; joint164m.py, state179.py as they are) with the state's write law of the ORIGINAL model at every width in place of A2F's:
  8 bit          constants U8z = U8u (fitted to a = b = c = 0), prompt scale 1, as arm Z (joint185.py)
  6, 4, 3, 2 bit stores and plans as in Q (V178w{w}: widths and row weights = U{w}, on which U{w}u was fitted), constants U6z U4z U3z U2z = U6u U4u U3u U2u with x = 0 (mk187.py const) in place of V178cw{w}, which copy A2F's law, extra loss x included
  loss           none: meta.res = NONE, x = 0 in all 768 heads of every store. Q's loss code still runs, with factor 1, so its counters and its check 'matrix read = matrix stored' stay
Menu (cells178.npz, 'drop'), widths, order and token of every lowering, KV, ledger: Q's code, Q's tables. A head takes the constants of the store it moves to, from its next write on. Runs through refill187.py --driver joint187"""
MID=[[f'V178w{w}',f'U{w}z'] for w in(6,4,3,2)]
def files(C,mid):
    import numpy as np;assert [list(q) for q in mid]==MID,('other middle stores',mid)
    for p,c in mid: z,u=(np.load(C.coef_path(n)) for n in(c,c[:2]+'u'));assert str(z['plan'])==p and str(u['plan'])==c[:2] and all(np.array_equal(z[k],u[k]) for k in('ah','bh','ch','kap','tau')) and not z['ah'].any() and not z['x'].any() and z['use'].all(),('not the original\'s law',c)
    return True
def text():
    import joint179w;s,F=joint179w.text()
    for a,b in(("CASES=(('U8','U8a','A2','A2'),)","CASES=(('U8','U8z','A2','A2'),)"),
        ("assert (SPEC['cmp']=='U8a')==(set(res)=={'A2F'}) and (SPEC['cmp']=='U8h')==(set(res)=={'NONE'}),(SPEC['cmp'],set(res));","assert SPEC['cmp']==C.NAME=='U8z' and set(res)=={'NONE'} and not XL.X.any() and not C.CO[...,0].any() and (np.asarray(C.Z['ph'])==1).all() and not any('s' in e for x in rows for _,e in x['meta']['tab']) and __import__('joint187').files(C,SPEC['mid']),(SPEC['cmp'],set(res));print('[j187] arm Y: state constants',C.NAME,'(kap',C.KAP,') >',[c for _,c in SPEC['mid']],', heads with an added loss',int(XL.X.any(0).sum()),', prompt scale 1',flush=True);"),
        ("def xl_build(eng): ","def xl_build(eng): assert len(S158.X.xl)==len(S158.X.M)==4 and not any(x.any() for x in S158.X.xl) and not any(bool(c[...,0].any()) for m in S158.X.M for c in m.co.values()),'a middle store adds a loss';")):
        assert s.count(a)==1,('joint187: the text has changed',s.count(a),a[:90]);s=s.replace(a,b)
    return s,F
