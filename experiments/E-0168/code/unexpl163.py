"""list every unexplained mismatch in st163 outputs. usage: unexpl163.py files..."""
import sys, torch
for f in sys.argv[1:]:
    o = torch.load(f)
    for j, r in o['layers'].items():
        for c in r['cls']:
            for ev in ('e1', 'e2'):
                for k in ('code_unexpl', 'row_unexpl', 'col_unexpl'):
                    v = c[ev][k]
                    for i in (v > 0).nonzero()[:, 0].tolist():
                        print(f, 'layer', j, 't', c['t'], ev, k, int(v[i]), 'item', int(c['item'][i]), 'head', int(c['head'][i]), 'bits', r['bits'][int(c['head'][i])], 'code_mis', int(c[ev]['code_mis'][i]))
        pe = r.get('pe', {})
        if 'cls' in pe:
            for k in ('code_unexpl', 'row_unexpl', 'col_unexpl'):
                v = pe['cls'][k]
                for i in (v > 0).nonzero()[:, 0].tolist(): print(f, 'layer', j, 'PROMPT END', k, int(v[i]), pe['cls_idx'][i].tolist())
        for c in r.get('cls_q', []) + r.get('cls_q7', []):
            if float(c['scale_unexpl'].sum()) or float(c['byte_unexpl'].sum()): print(f, 'layer', j, 'queue unexplained t', c['t'], float(c['scale_unexpl'].sum()), float(c['byte_unexpl'].sum()))
        for c in r.get('cls_qb', []):
            if c['unexpl_bound']: print(f, 'layer', j, 'probe-vs-ref beyond bound t', c['t'], c['unexpl_bound'])
