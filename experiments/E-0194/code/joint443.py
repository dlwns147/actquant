"""joint443.py (step 443): joint300.py's text (read at run time, not edited) with a write rule a HEAD: meta.wr = 'each' | 'fill' | 'mix', for 'mix' meta.wf = sorted ids (layer * 32 + head) of the heads under 'fill' (fill443.py, kern443.py).
Tables, ledger, KV, window, caps, seeds, sampling: joint300's; every table step of a mixed row says K = 8. After every step fill443.look (a sample of steps and rows: codes of fill heads stand still between folds)
Runs through k443.sh: kivi358.py (G353=go443.py) refill179kq.py --base refill346.py (E346_BASE=refill443.py) --driver joint443"""
def text():
    import joint300;s,F=joint300.text()
    for a,b in(("import fill300;fill300.on(S158,SPEC['rows']);","import fill443 as fill300;fill300.on(S158,SPEC['rows']);"),      # the name stays: hook346.py knows the driver by it
        ("J.nst+=1;return xl_step(st,sl,toks,m)","J.nst+=1;o443=xl_step(st,sl,toks,m);S158.X.look(sl);return o443")): assert s.count(a)==1,('joint443: the text has changed',s.count(a),a[:90]);s=s.replace(a,b)
    return s,F
