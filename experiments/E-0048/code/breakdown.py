"""E-0048 breakdown of the full run (login node, small JSON): per model x arm x task x L, and per model x arm x factor
(bits / group / sink / think): top-1 agreement vs fake, mean |dlogp|, identical-64 rate; the same for arm vs fake32 and
fake32 vs fake (the noise floor); mismatch failure types from outputs.jsonl; step-0 (prefill) max |dlogit| per arm.
  python3 breakdown.py <results dir>  -> prints markdown tables"""
import json, os, sys
from collections import defaultdict

R = sys.argv[1]
rows = []
for dp, _, fs in sorted(os.walk(os.path.join(R, 'full'))):
    for f in fs:
        if f.startswith('steps_'):
            rows += [json.loads(l) for l in open(os.path.join(dp, f)) if l.strip()]
U = {}
for r in rows:
    U[(r['model'], r['config'], r['unit'], r['arm'])] = r
rows = [r for r in U.values() if r['arm'] != 'fake' and not r.get('error')]


def cfgd(c):
    b, g, s, t = c.split('_')
    return dict(bits=b, group=g, sink=s, think=t)


def acc(keyf):
    A = defaultdict(lambda: [0, 0, 0.0, 0, 0])  # steps, agree, dlp, n, ident
    for r in rows:
        k = keyf(r)
        if k is None:
            continue
        tf, ta = r['fake_tokens'], r['arm_top1']
        ag = sum(x == y for x, y in zip(tf, ta))
        a = A[k]; a[0] += len(tf); a[1] += ag; a[2] += sum(abs(x - y) for x, y in zip(r['lp_fake'], r['lp_arm'])); a[3] += 1
        a[4] += int(ag == len(tf))
    return A


def table(title, A, cols):
    print(f'\n{title}\n')
    print('| ' + ' | '.join(cols) + ' | n | top-1 agree | mean \\|Δlog p\\| | identical 64 |')
    print('|' + '---|' * (len(cols) + 4))
    for k in sorted(A, key=str):
        s, ag, d, n, i = A[k]
        print('| ' + ' | '.join(map(str, k)) + f' | {n} | {ag / s:.4f} | {d / s:.4f} | {i / n:.3f} |')


table('By model x arm x task x L (vs fake)', acc(lambda r: (r['model'], r['arm'], r['task'], r['L'])), ['model', 'arm', 'task', 'L'])
for fac in ('bits', 'group', 'sink', 'think'):
    table(f'By model x arm x {fac} (vs fake)', acc(lambda r, f=fac: (r['model'], r['arm'], cfgd(r['config'])[f])), ['model', 'arm', fac])

# new vs fake32 by task x L
B = defaultdict(lambda: [0, 0, 0.0, 0, 0])
for r in rows:
    v = r.get('vs_fake32')
    if not v:
        continue
    k = (r['model'], r['arm'], r['task'], r['L'])
    n = len(r['arm_top1']); ag = sum(x == y for x, y in zip(v['top1'], r['arm_top1']))
    b = B[k]; b[0] += n; b[1] += ag; b[2] += sum(abs(x - y) for x, y in zip(v['lp32'], r['lp_arm'])); b[3] += 1; b[4] += int(ag == n)
table('By model x arm x task x L (arm vs fake32)', B, ['model', 'arm', 'task', 'L'])

# json_kv exact answer per arm (arm text from teacher-forced top-1 is not a free run: report fake / fake32 exact only)
E = defaultdict(lambda: [0, 0])
for r in rows:
    if r['task'] == 'json_kv' and r.get('answer'):
        E[(r['model'], r['L'])][0] += 1; E[(r['model'], r['L'])][1] += int(r['answer'] in r['fake_text'])
print('\nfake greedy json_kv exact (per model x L, counted once per arm row):', {k: f'{v[1]}/{v[0]}' for k, v in sorted(E.items())})

# step 0 (prefill logits) max |dlogit| per model x arm
S = defaultdict(list)
for r in rows:
    S[(r['model'], r['arm'])].append(r['max_dlogit'][0])
print('\nstep-0 (prefill) max |Δlogit| vs fake: ' + '; '.join(
    f'{k[0]} {k[1]}: zero {sum(x == 0 for x in v)}/{len(v)}, max {max(v):.3f}' for k, v in sorted(S.items())))

# failure types: mismatches of arm new by fake margin and by whether the step is the first divergence
F = defaultdict(lambda: defaultdict(int))
for l in open(os.path.join(R, 'outputs.jsonl')):
    o = json.loads(l)
    if o.get('error'):
        F[o['arm']]['error'] += 1
        continue
    for m in o['mismatch_margin']:
        F[o['arm']]['margin<=0.125' if m <= 0.125 + 1e-6 else 'margin<=0.5' if m <= 0.5 else 'margin>0.5'] += 1
    F[o['arm']]['prompts_with_mismatch'] += int(bool(o['mismatch_steps']))
    F[o['arm']]['prompts'] += 1
print('\nmismatch steps by fake top1-top2 margin (all models): ' + json.dumps({k: dict(v) for k, v in F.items()}))
