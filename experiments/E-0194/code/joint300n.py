"""joint300n.py (step 300): joint184.py's arm N (PM-KVQ 4 > 3 > 2 on a plain 8-bit state; text() taken as it is, not edited) with the state written once in 9 writes (fillr300.py). Runs through refill300r.py --driver joint300n"""


def text(base='joint184'):
    s, F = __import__(base).text()
    for a, b in (('BN.ls126.step_ls=step_near;', "BN.ls126.step_ls=__import__('fillr300').wrap(BN,C,d170,SPEC,rows,step_near);"),
                 ('def finish(out):\n', "def finish(out):\n    __import__('fillr300').finish(out)\n")):
        assert s.count(a) == 1, ('joint300n: the text has changed', s.count(a), a)
        s = s.replace(a, b)
    return s, F
