"""joint184.py (step 184): two more PM-KVQ rows for step 179, KV side = arm P's by construction: joint179p.text() (nothing edited), only what is written into the 8-bit state differs. All heads 8 bit, plan U8, 14,598,240 B, as P. The spec's codec decides
  nearest  arm N: the published state codec as arm G has it (joint166.py's step_near: GGA + PW 2610.39931, nearest rounding, FP8 queue of 8 writes). No quad phase (d170.DM = 0, prompt too), no RSR, no constants, no added loss, and no scale on the prompt's matrices ('ph', a constant of ours: P has U8h's, G none)
  comp     arm M: what arm R writes while a head is at 8 bit: quad phase + RSR + constants U8a (their 'ph' at the prompt), and the added loss A2F from the first decoded token to the row's own first </think> (joint166.py's step_loss = joint149.py; R's xl_layer has the same factor in its 8-bit store). R - M = when and how far state heads go down, and the KV order that goes with it
joint166.py's two-constant kernel launch (comp_two) is taken out: one set of constants here. Runs through refill184.py --driver joint184"""
def text():
    import joint179p,joint166;s,F=joint179p.text();X=joint166.EXTRA
    def one(t,a,b): assert t.count(a)==1,('joint184: the text has changed',t.count(a),a[:90]);return t.replace(a,b)
    X=one(X,"XL.K9=C.K9;C.K9=types.SimpleNamespace(m0=XL.K9.m0,comp=comp_two);","assert 'cmp2r' not in SPEC;")
    for a,b in(("(C.NAME,S['cmp'],S['plan'])==('U8h','U8h','U8') and all(x['meta']['j'] in('PMK','SPs') for x in rows)","(C.NAME,S['cmp'],S['plan'],S['codec']) in(('ZERO','NONE','U8','nearest'),('U8a','U8a','U8','comp')) and all(x['meta']['j']=='PMK' for x in rows)"),
        ("phook(eng.state_store.base,C.Z['ph'],dev,N)","phook(eng.state_store.base,C.Z['ph'] if SPEC['codec']=='comp' else None,dev,N)"),
        ("BN.install=lambda:install(rows)","BN.install=lambda:(install(rows),xl_install(rows))"),("def finish(out):\n","def finish(out):\n    xl_finish(out)\n"),("def main():\n",X+"def main():\n")): s=one(s,a,b)
    return s,F
