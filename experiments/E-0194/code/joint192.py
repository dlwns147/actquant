"""joint192.py (step 192b): arm D = arm G (GGA + PW's fixed state plan at the bytes a cap leaves beside 2-bit KV; joint179f.py) with the write correction b, c that arms Y, Z, C have: quad phase + RSR + constants <plan>z = U{w}z_cmp.npz of each head's own width (mk192.py), prompt scale 1, NO added forgetting (res NONE, x = 0).
Y - D = lowering state and KV step by step by our rule against one fixed split, same codec. At .50 the plan is 2 bit for every head: the only fixed plan that lasts to the class's last token, so there D is also the best static plan"""
def text():
    import joint179f;s,F=joint179f.text()
    def one(t,a,b): assert t.count(a)==1,('joint192: the text has changed',t.count(a),a[:90]);return t.replace(a,b)
    s=one(s,"S['plan'][:3]=='G79' and (S['cmp'],S['codec'])==('NONE','nearest')","S['plan'][:3]=='G79' and (S['cmp'],S['codec'])==(S['plan']+'z','comp') and C.NAME==S['cmp']")
    s=one(s,"BN.install=lambda:(install(rows),xl_install(rows))","assert {x['meta'].get('res') for x in rows}=={'NONE'} and all(x['meta']['j']=='SPs' for x in rows) and float(np.abs(np.asarray(C.Z['ph'])-1).max())==0. and not np.asarray(C.Z['ah']).any();BN.install=lambda:(install(rows),xl_install(rows))")
    s=one(s,"set(res)==({'A2F'} if XL.act else {'NONE'})","set(res)=={'NONE'}")
    s=one(s,"XL.X=np.stack([Z[a] for a in res]).astype(np.float32);","XL.X=np.zeros((N,24,32),np.float32);")
    s=one(s,"assert (XL.X<=0).all() and (XL.X>-.5).all();","assert not XL.X.any();")
    return s,F
