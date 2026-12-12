"""E-0106 scorer checks and LiveCodeBench scoring.
  python score106.py gold [smoke]      (CPU, tf5 container) every cell with items: official scorer on a gold text (must be 1) and on '' (must be 0),
                                       first 10 items; results/smoke/gold.json. LCB: E-0099 lcb99 gold test (gold_tests / sanity3) is not re-run.
  python3 score106.py lcb-prep <rows dir> <tag>   (host) rows/<lcb>/<arm>.jsonl -> results/lcb/in_<tag>_<arm>.jsonl ({id, text}); prints the sandbox commands
  sandbox job: python3 lcb99.py score /out/in_<tag>_<arm>.jsonl /out/out_<tag>_<arm>.json  (LCB_V=6,5; no network)"""
import glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def gold(smoke):
    import common106 as C
    out = {}
    for cell in C.CELLS:
        fi = C.item_file(cell)
        if not os.path.exists(fi) or C.task_of(cell) == 'lcb': continue
        its = json.load(open(fi))[:10]; g, e, err = [], [], []
        for x in its:
            try:
                gt = C.gold_text(cell, x)
                g.append(C.score(cell, x, gt, gt)['value']); e.append(C.score(cell, x, '', '')['value'])
            except Exception as ex: err.append(repr(ex)[:200])
        out[cell] = dict(n=len(its), gold=sum(g) / len(g) if g else None, empty=sum(e) / len(e) if e else None, errors=err[:3])
        print(cell, out[cell], flush=True)
    os.makedirs(f'{C.E}/results/smoke', exist_ok=True)
    json.dump(out, open(f'{C.E}/results/smoke/gold.json', 'w'), indent=1)
    bad = [c for c, v in out.items() if v['gold'] != 1.0 or v['empty'] != 0.0]
    print('NOT gold 1 / empty 0:', bad)


def lcb_prep(rows, tag):
    os.makedirs(f'{HERE}/results/lcb', exist_ok=True); cmds = []
    for f in sorted(glob.glob(f'{rows}/lcb/*.jsonl')):
        arm = os.path.basename(f)[:-6]
        if arm.startswith('timing'): continue
        rs = [json.loads(l) for l in open(f)]
        with open(f'{HERE}/results/lcb/in_{tag}_{arm}.jsonl', 'w') as o:
            for r in rs: o.write(json.dumps(dict(id=r['id'], text=r['text'])) + '\n')
        cmds.append(f'python3 lcb99.py score /out/in_{tag}_{arm}.jsonl /out/out_{tag}_{arm}.json')
    print(' && '.join(cmds))


if __name__ == '__main__':
    if sys.argv[1] == 'gold': gold(len(sys.argv) > 2)
    elif sys.argv[1] == 'lcb-prep': lcb_prep(sys.argv[2], sys.argv[3])
