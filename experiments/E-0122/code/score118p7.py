"""E-0118 p7 scorer = E-0106's RULER scorer (common106.score -> tasks99.score -> RULER common_utils.process_results, qa = process_results_part),
run without the tf5 container: the very same common_utils.py file is executed with a stub `data` module (its only import, get_tokenizer, is
not used by the scorer). qa_squad (ru_qa1) uses process_results_part like qa_hotpot (RULER yaml). Prints the sha256 of the common_utils file.
  python3 score118p7.py <rows dir> <out per_unit.jsonl> <items dir> [--gold]"""
import glob, hashlib, importlib.util, json, os, sys, types
CU = os.environ.get('RULER_CU', '/login2-data/leesangjun/SJ/actquant/search_tf5/utils/ruler_utils/common_utils.py')
sys.modules.setdefault('data', types.SimpleNamespace(get_tokenizer=None))
_sp = importlib.util.spec_from_file_location('ruler_common_utils', CU); C = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(C)
PART = ('ru_qa1', 'ru_qa2')


def score(task, x, text):
    f = C.process_results_part if task in PART else C.process_results
    doc = dict(outputs=x['gold'], max_length=x['meta']['max_length'])
    return float(f(doc, [text])[str(doc['max_length'])])


_it = {}


def item(items, cell, id_):
    if cell not in _it: _it[cell] = {x['id']: x for x in json.load(open(f'{items}/{cell}.json'))}
    return _it[cell][id_]


if __name__ == '__main__':
    print('common_utils sha256', hashlib.sha256(open(CU, 'rb').read()).hexdigest()[:16])
    rows_dir, outf, items = sys.argv[1:4]
    if '--gold' in sys.argv:
        for fn in sorted(glob.glob(f'{items}/ru_*@*.json')):
            cell = os.path.basename(fn)[:-5]; t = cell.split('@')[0]; xs = json.load(open(fn))
            g = sum(score(t, x, ' '.join(x['gold'])) for x in xs) / len(xs); e = sum(score(t, x, '') for x in xs) / len(xs)
            print(f'{cell}: gold {g:.3f} empty {e:.3f} (n {len(xs)})')
        sys.exit(0)
    n = 0
    with open(outf, 'w') as fo:
        for fn in sorted(glob.glob(f'{rows_dir}/*.jsonl')):
            if os.path.basename(fn).startswith(('timing_', 'per_unit')) or os.path.abspath(fn) == os.path.abspath(outf): continue
            for l in open(fn):
                r = json.loads(l); x = item(items, r['cell'], r['id'])
                r['score'] = score(r['task'], x, r['text']); r['gold'] = x['gold']; r['file'] = os.path.basename(fn)
                fo.write(json.dumps(r) + '\n'); n += 1
    print('scored', n, 'rows ->', outf)
