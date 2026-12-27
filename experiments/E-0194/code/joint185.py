"""joint185.py (step 185, arm Z = arm R with nothing added): joint179.py's text (read at run time, nothing is edited; joint149.py, 161, 164 as they are) with the state's write law of the ORIGINAL model in place of A2F's:
  8 bit     constants U8z = U8u (fitted to a = b = c = 0 at 8 bit; mk185.py const), prompt scale 1. R's U8a is NOT that: it copies at 8 bit the loss of old content that the A2 widths have (mk185.py law)
  A2 width  constants A2 as in R: also fitted to a = b = c = 0 (a head's constants at its width, from U2u .. U8u), nothing changed
  loss      none: meta.res = NONE, x = 0 in all 768 heads. R's loss code still runs, with factor 1, so its counters and its check 'matrix read = matrix stored' stay
Widths, order and token of every lowering, KV, ledger: R's code, R's tables. Runs through refill185.py --driver joint185"""
def text():
    import joint179;s,F=joint179.text()
    for a,b in(("CASES=(('U8','U8a','A2','A2'),)","CASES=(('U8','U8z','A2','A2'),)"),
        ("assert (SPEC['cmp']=='U8a')==(set(res)=={'A2F'}) and (SPEC['cmp']=='U8h')==(set(res)=={'NONE'}),(SPEC['cmp'],set(res));","assert SPEC['cmp']==C.NAME=='U8z' and set(res)=={'NONE'} and not XL.X.any() and not C.CO[...,0].any() and (np.asarray(C.Z['ph'])==1).all(),(SPEC['cmp'],set(res));print('[j185] arm Z: state constants',C.NAME,'(kap',C.KAP,') >',SPEC['cmp2'],', heads with an added loss',int(XL.X.any(0).sum()),', prompt scale 1',flush=True);")):
        assert s.count(a)==1,('joint185: the text has changed',s.count(a),a[:90]);s=s.replace(a,b)
    return s,F
