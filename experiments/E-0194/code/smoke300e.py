"""smoke300e.py [dir] (container or host; numpy; step 300 b): run s300e (an exact row beside R, X, F, G, U) against s300ev (the same batch with a coded row in the exact row's slot). -> 'smoke300e PASS' | 'smoke300e FAIL'
 1 the exact row: no encode after the prompt, mode 0 at every step, codes untouched        2 its state = a plain torch recurrence (both from exact300.py's record)
 3 R, X, F, G, U: tokens, step records and laws against R equal to the run without the exact row, bit for bit      4 KL(exact || U, uncut fill row) below KL(exact || R), tokens before R's dummy cut"""
import json, sys, numpy as np, mk179 as K9

O = sys.argv[1] if len(sys.argv) > 1 else '/SSD/actquant_rloop/E-0194/b'
a, b = f'{O}/s300e_pk.jsonl', f'{O}/s300ev_pk.jsonl'
A, B = ([json.loads(l) for l in open(f)] for f in (a, b))
bad = []
assert len(A) == len(B) == 6 and [x['rid'] for x in A[1:]] == [x['rid'] for x in B[1:]] and A[0]['rid'].endswith('_s300eE#1')
u, v, w = np.load(a + '.sx.npz'), np.load(b + '.sx.npz'), np.load(a + '.sxe.npz')
z = np.load(a + '.s300e.npz')
s = {k: z[k].item() for k in ('rowsteps', 'badmode', 'moved', 'twin', 'err')}
enc = int(z['encodes'].sum())
if enc or not s['rowsteps'] or s['badmode'] or s['moved']:
    bad.append(('1: the exact row is not uncoded', enc, s))
if not (s['twin'] >= 200 and s['err'] < 1e-3):
    bad.append(('2: torch recurrence', s))
for x, y in zip(A[1:], B[1:]):
    for k in ('gen', 'st'):
        if x[k] != y[k]:
            bad.append(('3', k, x['rid']))
    if not np.array_equal(u[x['rid']], v[x['rid']], equal_nan=True):
        bad.append(('3: law against R', x['rid']))
kl = w['COL'].tolist().index('kl_pq')
rid = {x['rid'].rsplit('_', 1)[1][len('s300e'):-2]: x['rid'] for x in A}
if np.abs(w[rid['E']][:, kl]).max() > 1e-6:
    bad.append(('the exact row against itself is not 0', float(np.abs(w[rid['E']][:, kl]).max())))
p = len(A[1]['prompt_ids'])
tab = json.load(open(f'{K9.SP}/s300e.json'))['rows'][1]['meta']['tab']
n = tab[0][0] - p
m = {k: round(1e3 * float(w[q][:n, kl].mean()), 3) for k, q in rid.items() if k != 'E'}
if not (np.isfinite(w[rid['U']]).all() and m['U'] < m['R']):
    bad.append(('4: uncut fill row is not below R', m['U'], m['R']))
print(f'[smoke300e] exact row: encodes {enc}, row-steps {s["rowsteps"]}, not mode 0 {s["badmode"]}, codes moved {s["moved"]}; torch recurrence {s["twin"]} steps, largest difference / rms {s["err"]:.2e}')
print(f'[smoke300e] KL(exact || row), m nats a token over the first {n} tokens (R: rounded at every write, U: the same uncut under fill; X, F, G cut):', m)
for x in bad:
    print('[smoke300e]', x)
print('smoke300e', 'PASS' if not bad else 'FAIL')
sys.exit(bool(bad))
