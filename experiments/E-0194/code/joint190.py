"""joint190.py (step 190): arm C = PM-KVQ on the 8-bit state that arms Y and Z hold at 8 bit: the write correction b, c (constants U8z: quad phase + RSR, clip .5, prompt scale 1) and NO added forgetting (res NONE, x = 0). joint184.py's text (read, not edited) with that one case let in.
Y - C = which state / KV head goes down and when, with the same writes at 8 bit in both"""
def text():
    import joint184;s,F=joint184.text()
    def one(t,a,b): assert t.count(a)==1,('joint190: the text has changed',t.count(a),a[:90]);return t.replace(a,b)
    s=one(s,"(('ZERO','NONE','U8','nearest'),('U8a','U8a','U8','comp'))","(('U8z','U8z','U8','comp'),)")
    s=one(s,"BN.install=lambda:(install(rows),xl_install(rows))","assert {x['meta'].get('res') for x in rows}=={'NONE'} and float(np.abs(np.asarray(C.Z['ph'])-1).max())==0.;BN.install=lambda:(install(rows),xl_install(rows))")
    s=one(s,"set(res)==({'A2F'} if XL.act else {'NONE'})","set(res)=={'NONE'}")      # NONE = x 0 everywhere: the loss code runs with factor 1
    s=one(s,"XL.X=np.stack([Z[a] for a in res]).astype(np.float32);","XL.X=np.zeros((N,24,32),np.float32);")
    s=one(s,"assert (XL.X<=0).all() and (XL.X>-.5).all();","assert not XL.X.any();")
    return s,F
