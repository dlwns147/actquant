"""E-0094 exec_2 diagnosis of check_b (CPU, reads check.json + check_tokens.npz): per row, the fp16 path offset
o = mean(lp_fp_sim - lp_fp_dec) and the quantized-path offset mean(lp_q_sim - lp_q_dec) = o - gap_mean, at m = 400 / 1024 / 2048 / 4096.
Calibration traces are greedy argmax of the fp decode (calib lp == fp decode lp bitwise), so any other arithmetic path loses the
near-tie selection advantage of the decode-fp path; the test is whether the quantized paths agree (|mean(lp_q_sim - lp_q_dec)|)."""
import json, sys, numpy as np
d = json.load(open(sys.argv[1])); Z = np.load(sys.argv[2]); out = []
fp = {r['idx']: r for r in d['rows'] if r['comp'] == 'fp16'}
for r in d['rows']:
    if r['comp'] == 'fp16': continue
    i = r['idx']; g = Z[f"gap_{r['comp']}_{i}"]; base = 'fp_decX' if r['comp'].startswith('W') else 'fp_decF'
    off = Z[f'fp_sim_{i}'] - Z[f'{base}_{i}']; row = dict(idx=i, n=r['n'], comp=r['comp'])
    for P in (400, 1024, 2048, 4096):
        row[f'm{P}'] = dict(fp_offset=float(off[:P].mean()), q_offset=float((off - g)[:P].mean()), gap=float(g[:P].mean()))
    row['q_offset_pass_1e-3'] = abs(row['m4096']['q_offset']) <= 1e-3; out.append(row)
print('| trace (n) | component | fp offset sim-dec @4096 | quantized offset sim-dec @4096 | gap = registered diff (signed) | |q offset| @400 / 1024 / 2048 |')
for r in out:
    m = r['m4096']; print(f"| {r['idx']} ({r['n']}) | {r['comp']} | {m['fp_offset']:+.5f} | {m['q_offset']:+.5f} | {m['gap']:+.5f} | " + ' / '.join(f"{abs(r[f'm{P}']['q_offset']):.5f}" for P in (400, 1024, 2048)) + ' |')
print('max |q offset| @4096 =', max(abs(r['m4096']['q_offset']) for r in out), ' rows within 1e-3:', sum(r['q_offset_pass_1e-3'] for r in out), '/', len(out))
print('max |fp offset| @4096 =', max(abs(r['m4096']['fp_offset']) for r in out))
json.dump(out, open(sys.argv[3], 'w'), indent=1)
