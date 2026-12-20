import re, sys
def parse(path):
    L = open(path).read().split('\n')
    defs = {}
    for l in L:
        m = re.match(r'#(blocked\d*) = #ttg.blocked<\{(.*)\}>', l)
        if m: defs[m.group(1)] = m.group(2).replace('sizePerThread', 'spt').replace('threadsPerWarp', 'tpw').replace('warpsPerCTA', 'wpc')
    out = []
    for i, l in enumerate(L):
        if '"tt.reduce"(' in l:
            ax = re.search(r'axis = (\d)', l).group(1)
            j = i
            while not re.match(r'\s*\}\)', L[j]): j += 1
            ty = L[j]
            lay = re.findall(r'#(blocked\d*|ttg.slice<\{[^}]*parent = #blocked\d*\}>)', ty)
            shp = re.findall(r'tensor<([0-9x]+x[a-z0-9]+)', ty)
            norm = lambda s: re.sub(r'#?blocked\d*', lambda m: '{' + defs.get(m.group(0).lstrip('#'), '?') + '}', s)
            out.append((ax, shp[0], norm(lay[0]) if lay else '?'))
    return out
a = parse(sys.argv[1]); b = parse(sys.argv[2])
print('reduces', len(a), len(b), 'equal:', a == b)
for i,(x,y) in enumerate(zip(a,b)):
    print(i, 'SAME' if x==y else 'DIFF', x, '' if x==y else y)
