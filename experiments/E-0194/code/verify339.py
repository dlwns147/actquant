"""verify339.py SPEC [OUT] (container or host; numpy; step 339): verify300.py (bytes, widths, write rules; unchanged), then the records of the exact rows: the exact-state rows of the spec are those exact300 ran and none
was encoded; the exact-KV rows of the spec are those xkv339 ran and each of its checks ran"""
import json, sys, numpy as np, mk179 as K9, verify300


def main(spec, out=None):
    out = out or f'{K9.OUT}/{spec}.jsonl'
    verify300.main(spec, out)
    X = json.load(open(f'{K9.SP}/{spec}.json'))['rows']
    es = [x['rid'] for x in X if x['meta'].get('x')]
    ek = [x['rid'] for x in X if x['meta'].get('xkv')]
    if es:
        z = np.load(out + '.s300e.npz')
        assert z['rids'].tolist() == es and int(z['encodes'].sum()) == 0, ('exact-state rows', z['rids'].tolist()[:3], float(z['encodes'].sum()))
    if ek:
        z = np.load(out + '.x339.npz')
        assert z['rids'].tolist() == ek and all(int(z[k]) > 0 for k in ('prompts', 'blocks', 'ring', 'looks')) and float(z['err']) < .02, ('exact-KV rows', {k: z[k].tolist() for k in z.files if k != 'rids'})
    print(f'[verify339] {spec}: exact-state rows {len(es)} (never encoded), exact-KV rows {len(ek)} (checked): PASS')


if __name__ == '__main__':
    main(*sys.argv[1:3])
