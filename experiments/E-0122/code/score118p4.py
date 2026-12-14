"""E-0118 p4 scorer: E-0106's RULER scorer (common106.score -> E-0099 tasks99.score: RULER string match, qa2 = process_results_part) on the
p4 rows. Run in env118s.sh (tf5) with E-0099 / E-0106 code on PYTHONPATH, cwd anywhere.
  python score118p4.py <rows dir> <out per_unit.jsonl> [--gold]   (--gold: gold / empty test of the scorer on 10 items per cell instead)"""
import glob, json, os, sys
X = '/SSD/actquant_rloop/work/rloop/experiments'
sys.path[:0] = [f'{X}/E-0106/code', f'{X}/E-0099/code']
import common106 as C

ITEMS = f'{X}/E-0106/results/raw/items'
_it = {}


def item(cell, id_):
    if cell not in _it: _it[cell] = {x['id']: x for x in json.load(open(f'{ITEMS}/{cell}.json'))}
    return _it[cell][id_]


if __name__ == '__main__':
    if '--gold' in sys.argv:
        out = {}
        for t in ('ru_mk3', 'ru_vt', 'ru_cwe', 'ru_qa2'):
            for L in ('8k', '16k', '32k'):
                cell = f'{t}@{L}'; xs = json.load(open(f'{ITEMS}/{cell}.json'))[:10]
                out[cell] = (sum(C.score(cell, x, C.gold_text(cell, x))['value'] for x in xs) / 10, sum(C.score(cell, x, '')['value'] for x in xs) / 10)
        print(json.dumps(out)); sys.exit(0)
    rows_dir, outf = sys.argv[1:3]; n = 0
    with open(outf, 'w') as fo:
        for fn in sorted(glob.glob(f'{rows_dir}/*.jsonl')):
            if os.path.basename(fn).startswith(('timing_', 'per_unit')) or os.path.abspath(fn) == os.path.abspath(outf): continue   # never read the output itself
            for l in open(fn):
                r = json.loads(l); x = item(r['cell'], r['id'])
                s = C.score(r['cell'], x, r['text'])
                r.pop('gen_ids', None); r['score'] = s['value']; r['gold'] = x['gold']; r['file'] = os.path.basename(fn)
                fo.write(json.dumps(r) + '\n'); n += 1
    print('scored', n, 'rows ->', outf)
