import json, sys
r = json.load(open(sys.argv[1]))
for v, O in r['out'].items():
    print('==', v, O.get('heads_per_width'), 'initq', O.get('init_queue_unequal'), 'resq', O.get('resync_queue_unequal'))
    for k, d in O.items():
        if isinstance(d, dict) and k != 'heads_per_width': print(' ', k, {w: (z['neq'], z['tot'], '%.1e' % z['maxrel']) for w, z in d.items()})
