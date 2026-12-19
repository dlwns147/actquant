"""E-0168 p2: markdown tables from sumTb_<plan>.txt / sumRb_<plan>.txt (sum163.py output of st168b.py) -- unequal and unexplained counts per width and phase. usage: tab168.py T|R plan..."""
import sys, os
kind = sys.argv[1]; plans = sys.argv[2:]; D = os.environ.get('RES', '.')
def parse(f):
    w = None; d = {}; S = 0
    for l in open(f):
        if l.startswith('checkpoints'): S = int(l.split()[1])
        elif l.startswith('== width'): w = l.split()[2]; d[w] = dict(heads=int(l.split()[4]) if len(l.split()) > 4 else 0)
        elif l.startswith('{') and w: d[w].update(eval(l))
    return S, d
print(f'| plan | width | heads | E2 codes unequal | E2 codes UNEXPLAINED | E2 row units unequal / unexpl | E2 col factors unequal / unexpl | E1 codes unequal / unexpl | queue bytes (P+V) unequal | queue scales unequal | chain codes unequal first / mid / last |')
print('|---|---|---|---|---|---|---|---|---|---|---|')
for p in plans:
    S, d = parse(f'{D}/sum{kind}b_{p}.txt')
    for w in sorted([k for k in d if k.isdigit()], key=int):
        x = d[w]; g = lambda k: int(x.get(k, 0))
        print(f"| {p} | {w} | {x['heads']} | {g('e2_code_mis') if w != '16' else '-'} | {g('e2_code_unexpl')} | {g('e2_row_mis')} / {g('e2_row_unexpl')} | {g('e2_col_mis')} / {g('e2_col_unexpl')} | {g('e1_code_mis')} / {g('e1_code_unexpl')} | {g('q_bytes_P') + g('q_bytes_V')} | {g('q_scale')} | {g('ch_code_t_first')} / {g('ch_code_t_mid')} / {g('ch_code_t_last')} |")
    print(f'| {p} | (checkpoints {S}) | | | | | | | | | |')
