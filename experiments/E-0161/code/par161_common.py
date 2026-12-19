BEST = {4: 2, 6: 4, 8: 2}
DEP = {2: (dict(fq=1, fd=1), 2), 3: (dict(rc=1, wp=1, fq=1, fd=1), 4), 4: (dict(rc=1, wp=1, fq=1, fd=1), 2), 6: (dict(rc=1, wp=1, fq=1, fd=1), 4), 8: (dict(rc=1, wp=1, fq=1, fd=1), 2), 16: ({}, 4), 32: ({}, 4)}
def mkper(var, classes):
    assert var in ('dep', 'so')
    per = {}
    for c in classes:
        z, nw = DEP[c]; z = dict(z); z['nw'] = nw
        if var == 'so' and c < 16:
            z['so'] = 1; z['rc'] = 0
            import os
            if os.environ.get('E161_NW'): z['nw'] = int(os.environ['E161_NW'])
        per[c] = z
    return per
