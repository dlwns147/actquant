import sys
for l in open(sys.argv[1]):
    if l.startswith('{'):
        d = eval(l)
        print({k: (int(v) if v == int(v) else round(v, 2)) for k, v in d.items() if v and not k.startswith('in_') and k != 'tile_neq' and not (k.endswith('_mis') and not k.startswith(('scale', 'byte')) and 'e' in k[:2] and False)})
    else: print(l.strip())
