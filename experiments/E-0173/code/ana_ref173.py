"""E-0170 p1 step 1 summary: reduction vs rtn at 255 / 511, after removing the 5 / 20 heads with the largest rtn error (ranked per checkpoint, pooled over layers), share of heads where quad (iid) is worse than rtn."""
import json, sys
CK = ['63', '127', '255', '511']
def load(f):
    d = json.load(open(f))['layers']; rows = []          # (layer, head, {arm:{ck:err}}, {ck:norm})
    for j, L in d.items():
        for i, h in enumerate(L['heads']):
            rows.append((int(j), h, {a: {c: L['err'][a][c][i] for c in CK} for a in L['err']}, {c: L['norm'][c][i] for c in CK}))
    return rows
out = {}
for name, f in zip(sys.argv[1::2], sys.argv[2::2]):
    rows = load(f); o = {}
    for c in CK:
        rel = {a: sum(r[2][a][c] for r in rows) / sum(r[3][c] for r in rows) for a in ('rtn', 'quad', 'iid', 'srq', 'b2')}
        o[c] = dict(rel=rel, red_quad=1 - rel['quad'] / rel['rtn'], red_iid=1 - rel['iid'] / rel['rtn'])
        order = sorted(rows, key=lambda r: -r[2]['rtn'][c])
        for k in (5, 20):
            rest = order[k:]; rr = {a: sum(r[2][a][c] for r in rest) / sum(r[3][c] for r in rest) for a in ('rtn', 'quad', 'iid', 'srq', 'b2')}
            o[c][f'minus{k}'] = dict(rel=rr, red_quad=1 - rr['quad'] / rr['rtn'], red_iid=1 - rr['iid'] / rr['rtn'], dropped=[(r[0], r[1]) for r in order[:k]])
        o[c]['heads'] = len(rows); o[c]['share_quad_worse'] = sum(r[2]['quad'][c] > r[2]['rtn'][c] for r in rows) / len(rows); o[c]['share_iid_worse'] = sum(r[2]['iid'][c] > r[2]['rtn'][c] for r in rows) / len(rows)
    out[name] = o
json.dump(out, open('results/p1/ref_summary.json', 'w'), indent=1)
for n, o in out.items():
    print(n)
    for c in CK:
        x = o[c]; print(f" t={c}: rtn {x['rel']['rtn']:.4f} quad {x['rel']['quad']:.4f} iid {x['rel']['iid']:.4f} | red quad {100*x['red_quad']:.1f}% iid {100*x['red_iid']:.1f}% | -5 heads quad {100*x['minus5']['red_quad']:.1f}% iid {100*x['minus5']['red_iid']:.1f}% | -20 heads quad {100*x['minus20']['red_quad']:.1f}% iid {100*x['minus20']['red_iid']:.1f}% | worse: quad {100*x['share_quad_worse']:.1f}% iid {100*x['share_iid_worse']:.1f}% of {x['heads']} heads")
