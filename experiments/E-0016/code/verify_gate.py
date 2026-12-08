"""E-0016 gate verification (CPU only, reads stored JSON).

Recomputes the E-0016 prereg gate ("cancel unrun if E-0012's locked rule falsifies C-0042")
from immutable copies of E-0012's outputs, and compares every field against
results/gate_check.json written in the first execution round.

Usage: python3 verify_gate.py <E-0016 dir>
Writes: results/gate_verification.json (with sha256 of every input).
"""
import hashlib, json, re, sys
from pathlib import Path

root = Path(sys.argv[1])
up = root / 'results' / 'upstream_E-0012'
orig = root.parent / 'E-0012'

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

files = ['summary.json', 'audit.json', 'prereg.md', 'prereg.lock', 'e0012_analyze_fix1.py']
orig_paths = {'summary.json': orig / 'results/summary.json', 'audit.json': orig / 'audit.json',
              'prereg.md': orig / 'prereg.md', 'prereg.lock': orig / 'prereg.lock',
              'e0012_analyze_fix1.py': orig / 'code/e0012_analyze_fix1.py'}
hashes = {f: {'copy': sha(up / f), 'original': sha(orig_paths[f]) if orig_paths[f].exists() else None} for f in files}
copies_identical = all(h['copy'] == h['original'] for h in hashes.values())

# E-0012 prereg lock: the lock holds the sha256 of prereg.md
lock = (up / 'prereg.lock').read_text().strip()
prereg_lock_ok = lock.split()[-1] == hashes['prereg.md']['copy'] or hashes['prereg.md']['copy'] in lock

summary = json.loads((up / 'summary.json').read_text())
audit = json.loads((up / 'audit.json').read_text())
gate = json.loads((root / 'results' / 'gate_check.json').read_text())

# Archived winners, three independent sources that must agree
src = (up / 'e0012_analyze_fix1.py').read_text()
pred_win_code = eval(re.search(r"PRED_WIN = (\{[^}]*\})", src).group(1))
# C-0042 prediction (ledger): knapsack higher at 5.155 and 5.762, lower (s0le) at 4.548 and 5.357
pred_win_claim = {'4.548': 's0le', '5.155': 'knap', '5.357': 's0le', '5.762': 'knap'}
claims = [json.loads(l) for l in (root.parents[1] / 'knowledge/claims.jsonl').read_text().splitlines() if l.strip()]
c42 = next(c for c in claims if c['id'] == 'C-0042')
claim_text_ok = ('higher for the knapsack than for s0le at 5.155 and 5.762 GiB and lower at 4.548 and 5.357 GiB'
                 in c42['predictions'][0])

P = summary['designs']['primary_all_prompts_4_orders']
budgets = ['4.548', '5.155', '5.357', '5.762']
rows, mism = {}, []
for b in budgets:
    r = P[b]
    d = r['agreement']['knap'] - r['agreement']['s0le']
    sign = 'knap' if d > 0 else 's0le' if d < 0 else 'tie'
    rows[b] = dict(agreement=r['agreement'], diff=d, ci95=r['agreement_diff_ci95'], sign_recomputed=sign,
                   sign_in_summary=r['sign'], archived_winner_summary=r['archived_winner'],
                   archived_winner_code=pred_win_code[b], archived_winner_claim=pred_win_claim[b])
    g = gate['per_budget'][b]
    checks = {
        'agreement_knap': g['agreement']['knap'] == r['agreement']['knap'],
        'agreement_s0le': g['agreement']['s0le'] == r['agreement']['s0le'],
        'diff': g['agreement_diff_knap_minus_s0le'] == r['agreement_diff_knap_minus_s0le'],
        'diff_recomputed': abs(d - g['agreement_diff_knap_minus_s0le']) < 1e-12,
        'ci95': g['agreement_diff_ci95'] == r['agreement_diff_ci95'],
        'sign': g['sign'] == sign == r['sign'],
        'archived_winner': g['archived_winner'] == r['archived_winner'] == pred_win_code[b] == pred_win_claim[b],
    }
    rows[b]['checks'] = checks
    mism += [f'{b}:{k}' for k, v in checks.items() if not v]

opp = [b for b in budgets if rows[b]['sign_recomputed'] not in (pred_win_claim[b], 'tie')]
max_agree = max(v for b in budgets for v in P[b]['agreement'].values())
saturated = all(v > 0.98 for b in budgets for v in P[b]['agreement'].values())
falsifier_met = len(opp) >= 2 or saturated

top = {
    'n_opposite': len(opp) == gate['n_opposite'],
    'opposite_budgets': opp == gate['opposite_budgets'],
    'max_agreement': max_agree == gate['max_agreement'],
    'falsifier_met': falsifier_met == gate['falsifier_met'],
    'audit_record': all(gate['E0012_audit'][k] == audit[k] for k in audit),
    'audit_pass': audit['pass'] is True,
    'design_has_4_orders_201_prompts': summary['n_base_prompts'] == 201,
}
mism += [k for k, v in top.items() if not v]
out = dict(inputs_sha256=hashes, copies_identical_to_E0012=copies_identical, E0012_prereg_lock_matches=prereg_lock_ok,
           C0042_prediction_text_matches_archived_winners=claim_text_ok, design='primary_all_prompts_4_orders',
           per_budget=rows, n_opposite=len(opp), opposite_budgets=opp, max_agreement=max_agree,
           saturation_met=saturated, falsifier_met=falsifier_met, top_level_checks=top,
           mismatches=mism, gate_check_json_verified=(not mism and copies_identical and prereg_lock_ok and claim_text_ok),
           decision='cancelled_unrun' if falsifier_met else 'RUN_REQUIRED')
(root / 'results' / 'gate_verification.json').write_text(json.dumps(out, indent=1))
print(json.dumps({k: out[k] for k in ('copies_identical_to_E0012', 'E0012_prereg_lock_matches',
      'C0042_prediction_text_matches_archived_winners', 'n_opposite', 'opposite_budgets', 'max_agreement',
      'falsifier_met', 'mismatches', 'gate_check_json_verified', 'decision')}, indent=1))
sys.exit(0 if out['gate_check_json_verified'] else 1)
