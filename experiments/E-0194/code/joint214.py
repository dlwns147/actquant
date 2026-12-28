"""joint214.py (step 214, arms A, H, I): PM-KVQ 4 > 3 > 2 (2505.18610) on a FIXED GGA + PW state (2610.39931) at mean 4 | 5 | 6 code bits (plans G79g4 | G79g5 | G79g6, mk214.py). Published parts only.
= joint184.text(), arm N, not edited; so by construction
  KV side     arm N's = arm P's: ref172.py's ladder, code, window, signs, exact first token
  state codec arm N's = arm G's: joint166.py step_near (nearest rounding, FP8 queue of 8 writes). No quad phase (d170.DM = 0, prompt too), no write correction (constants ZERO), no added loss
What differs from N is the plan alone: widths 2, 3, 4, 6, 8 a head in place of 8. The engine takes widths from the plan file (E168_PLAN), as in arm G
BYTES  the ledger (Row.now, win179.sb, pkv179k.same) charges LS = head 'ledger_state'. Head pb = ledger_state = real = the plan's bytes = meta.state of every row, asserted here; that they are the bytes of the widths the engine has loaded is the driver's own 'plan bytes' check, to which the paper's constraint (sum of code bits <= 768 x mean) is added
The second pair joint184.py admits (U8a, comp: arm M) is taken out: nothing of ours can be asked for. Runs through refill214.py --driver joint214"""
def text():
    import joint184;s,F=joint184.text()
    for a,b in(("(C.NAME,S['cmp'],S['plan'],S['codec']) in(('ZERO','NONE','U8','nearest'),('U8a','U8a','U8','comp')) and all(x['meta']['j']=='PMK' for x in rows)","(C.NAME,S['cmp'],S['codec'])==('ZERO','NONE','nearest') and S['plan'] in('G79g4','G79g5','G79g6') and S['pb']==S['ledger_state']==S['real'] and all(x['meta']['j']=='PMK' and x['meta']['state']==S['real'] and x['meta']['plan']==S['plan'] for x in rows)"),
        ("==SPEC['real'],'plan bytes'","==SPEC['real'] and sum(bits)<=768*int(SPEC['plan'][4:]),'plan bytes'")): assert s.count(a)==1,('joint214: the text has changed',s.count(a),a[:90]);s=s.replace(a,b)
    return s,F
