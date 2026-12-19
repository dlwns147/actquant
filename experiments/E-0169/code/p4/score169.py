"""E-0169 scorer = score168.py unchanged except the RULER item lookup: E169_RULER_ITEMS/<cell>.json first (the fresh seed-169106 items), then the E-0106 / E-0108 files.
  math : E-0111 / E-0118 path: finalize87.score(row, 16384, tok) on gen_ids, model 'hybrid' (a capped row = 0).
  zebra: E-0132 score_p5 path: tasks99.zebra_score(text after </think>, gold); value = exact; a capped row = 0 (the brief counts cap hits as wrong); cell_acc kept.
  ruler: E-0108 score108 path: common106.score(cell, item, text); items looked up by cell/id in E-0106 raw items (or E-0108 items_extra).
usage: python score168.py rows.jsonl[,rows2.jsonl] --task math|zebra|ruler --out per_unit.jsonl   (env: E-0098 env.sh + PYTHONPATH of E-0128 code125; ruler needs the tf5 env's nltk)"""
import json, sys, os, argparse
ap = argparse.ArgumentParser(); ap.add_argument('f'); ap.add_argument('--task', required=True); ap.add_argument('--out', required=True); a = ap.parse_args()
X = '/SSD/actquant_rloop/work/rloop/experiments'
rows = [json.loads(l) for fn in a.f.split(',') for l in open(fn) if l.strip()]
out = []
if a.task == 'math':
    sys.path[:0] = [X + '/E-0087/code', X + '/E-0074/code', X + '/E-0068/code']
    import finalize87 as F
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained('/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16')
    for r in rows:
        r['bench'] = 'math'; sc = F.score(r, 16384, tok)
        out.append(dict(task='math', arm=r['arm'], id=r['id'], idx=r['idx'], seed=r['seed'], value=float(sc['correct']) * (0 if r['hit_cap'] else 1), hit_cap=bool(r['hit_cap']), n_in=r['prompt_len'], n_gen=r['n_tokens']))
elif a.task == 'zebra':
    sys.path.insert(0, X + '/E-0099/code')
    import tasks99
    for r in rows:
        s = tasks99.zebra_score(r['text'].split('</think>')[-1], r['gold'])
        out.append(dict(task='zebra', arm=r['arm'], id=r['id'], idx=r['idx'], seed=r['seed'], value=0.0 if r['hit_cap'] else float(s['value']), cell_acc=0.0 if r['hit_cap'] else float(s['cell_acc']),
                        parsed=s['parsed'], hit_cap=bool(r['hit_cap']), n_in=r['prompt_len'], n_gen=r['n_tokens']))
else:
    sys.path.insert(0, X + '/E-0106/code'); import common106 as C
    items = {}
    for r in rows:
        cell = r['cell']
        if cell not in items:
            fe = os.path.join(os.environ.get('E169_RULER_ITEMS', '/SSD/actquant_rloop/E-0169/p3/ruler/cells'), cell + '.json'); fo = C.item_file(cell); fo = fo if os.path.exists(fo) else f'/SSD/actquant_rloop/E-0108/items_extra/{cell}.json'
            items[cell] = {x['id']: x for x in json.load(open(fo))} if os.path.exists(fo) else {}   # p4: old E-0106 / E-0108 items first (non-verdict smoke ids), the fresh seed-169106 items override; ids differ (s106106 vs s169106)
            if os.path.exists(fe): items[cell].update({x['id']: x for x in json.load(open(fe))})
        sc = C.score(cell, items[cell][r['id']], r['text']); s = sc['value'] if isinstance(sc, dict) and 'value' in sc else sc
        out.append(dict(task='ruler', arm=r['arm'], cell=cell, id=r['id'], seed=r['seed'], value=float(s), hit_cap=bool(r['hit_cap']), n_in=r['n_in'], n_gen=r['n_tokens']))
with open(a.out, 'w') as f:
    for o in out: f.write(json.dumps(o) + '\n')
print(f'[score168] {a.task}: {len(out)} rows -> {a.out}; mean value {sum(o["value"] for o in out) / max(1, len(out)):.4f}; capped {sum(o["hit_cap"] for o in out)}')
