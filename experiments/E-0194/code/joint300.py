"""joint300.py (step 300): joint207.py's text (arm X / V; read at run time, not edited) with a WRITE RULE a row: meta.wr = 'each' (deployed, default) | 'fill' (stored state rounded once in 9 writes; fill300.py, kern300.py).
Tables, ledger, KV, window, caps, items, seeds, sampling: joint207's; a fill row's table steps must say K = 8 (the 8 slots are the rule's buffer). The driver's own torch decode of the stored state goes through fill300.mat
Runs through go300.py refill179kq.py --base refill300.py | refill300p.py --driver joint300"""
def text():
    import joint207;s,F=joint207.text()
    for a,b in(("PB=SPEC['pb'];","PB=SPEC['pb'];import fill300;fill300.on(S158,SPEC['rows']);"),
        ("def step(sl,toks,m=None):\n            if not J.led:","def step(sl,toks,m=None):\n            S158.X.sync_rows(sl)\n            if not J.led:"),
        ("o.append(V2.SW.mat(L,d,r,z,t));d['aux'][r]=q","o.append(S158.X.mat(L,d,r,z,t));d['aux'][r]=q")): assert s.count(a)==1,('joint300: the text has changed',s.count(a),a[:90]);s=s.replace(a,b)
    return s,F
