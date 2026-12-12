"""E-0105 unit tests (reads the smoke rows of run105.py; CPU, no model): python test105.py <smoke_dir> <out.md>
(a) H with t = cap vs S5, same items / seed / B: gen_ids bitwise equal; (b) H with t = 0 vs R: gen_ids, margins, lps, ents equal;
(c) the probe run (H t = 1024, eager): at each row's first fp32 step, the state fed to the op (F) == the codec's decode of that step, every GDN layer."""
import json, sys
d, out = sys.argv[1], sys.argv[2]
rows = lambda n: {json.loads(l)['id']: json.loads(l) for l in open(f'{d}/{n}.jsonl')}
tim = lambda n: [json.loads(l) for l in open(f'{d}/timing_{n}.jsonl')][-1]
L = ['# E-0105 unit tests (smoke items, cap 2,048, B 2, gs15 RTXPro6000, engine98i)', '']
ok = True


def pair(a, b, what):
    global ok
    A, Bq = rows(a), rows(b); res = []
    for i in sorted(A):
        x, y = A[i], Bq[i]; n = min(len(x['gen_ids']), len(y['gen_ids']))
        first = next((k for k in range(n) if x['gen_ids'][k] != y['gen_ids'][k]), None)
        sig = {s: x[s] == y[s] for s in ('gen_ids', 'margins', 'lps', 'ents')}
        res.append(f"| {i} | {x['n_tokens']} / {y['n_tokens']} | {first if first is not None else ('none' if len(x['gen_ids']) == len(y['gen_ids']) else 'length')} | {sig} | {y.get('switched')} |")
        ok &= sig['gen_ids']
    return [f'## {what}: {a} vs {b}', '', '| item | tokens | first differing token | equal signals | switched |', '|---|---|---|---|---|'] + res + ['']


L += pair('t_S5', 't_Hcap', '(a) H_t, t = cap (never switched) vs S5')
L += pair('t_R', 't_H0', '(b) H_t, t = 0 (fp32 from the prompt) vs R')
pr = tim('t_Hprobe'); p = pr.get('probe', {})
okc = bool(p.get('all_equal')) and p.get('n', 0) == 24 * pr['switched'] and pr['switched'] > 0
ok &= okc
L += ['## (c) state at the switch step (H, t = 1024, eager, probe)', '', f"rows switched {pr['switched']}, handoffs {pr['handoffs']}, layer checks {p.get('n')}, all bitwise equal {p.get('all_equal')}, "
      f"max |F - codec decode| {p.get('max_abs')}, unchecked rows left {p.get('pending_left')} -> {'PASS' if okc else 'FAIL'}", '']
for n in ('t_S5', 't_Hcap', 't_R', 't_H0', 't_Hprobe'):
    t = tim(n); L.append(f"- {n}: B {t['B']} graph {t['graph']} tok/s {t['tok_per_s']:.0f} peak {t['peak_gib']:.1f} GiB tiers {t['tiers']} attn {t['attn']}")
L += ['', f'**overall: {"PASS" if ok else "FAIL"}**']
open(out, 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
