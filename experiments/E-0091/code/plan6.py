"""E-0091 rev 6 (engine93 / 93x / 93hp): fix n per cell from the timing items ONLY (reads timing.jsonl and jobs.jsonl; never a score or an output text) -> results/plan.json, plan.md.
Rule (fixed before any timing exists, written to report.md):
  t[model,cell,arm] = measured seconds per timing item (cell wall / 8, batch as run); load[model,arm] = measured model-ready seconds.
  N[model,cell] = cell items - 8.  P_full = sum_{model,cell,arm} N * t + sum_units load   (GPU-seconds; conservative: the rest runs at a larger batch).
  used = GPU-seconds of every E-0091 rev 5 job so far (smoke ended: end - start; lanes: now - launch).  B = 0.9 * (15 GPU-h - used)  (0.9: idle tail of 2 lanes).
  P_full <= B -> n = N.  Else f = (B - sum load) / (P_full - sum load), n[model,cell] = floor(f * N[model,cell]) (same n for every arm of a cell; same f for all cells).
  Unit timeout = 1.5 x the unit's projected seconds at n + 900 s.  Unit order in the rest queue = projected seconds, largest first.
Idempotent: if results/plan.json exists it is left unchanged."""
import json, math, os, sys, time, datetime
E = '/SSD/actquant_rloop/work/rloop/experiments/E-0091'; O = os.environ.get('PLAN_OUT', E + '/results'); R = sys.argv[1] if len(sys.argv) > 1 else '/SSD/actquant_rloop/E-0091/raw6'
if os.path.exists(f'{O}/plan6.json'): print('plan exists'); raise SystemExit(0)
ARMS = dict(dense=['fp16', 'w4kv4', 'w4kv2', 'knap5.155', 'grid5.155'], hybrid=['fp', 'kv4', 'kv2'])
NI = {m: {c: sum(x['cell'] == c for x in json.load(open(f'/SSD/actquant_rloop/E-0091/items/r5_{m}.json'))) for c in 'AB'} for m in ARMS}
T = {}; L = {}
for m in ARMS:
    for l in (open(f'{R}/{m}/timing.jsonl') if os.path.exists(f'{R}/{m}/timing.jsonl') else []):
        r = json.loads(l)
        if r['sel'] != 'timing': continue
        T[(m, r['cell'], r['arm'])] = r['sec'] / r['n']; L[(m, r['arm'])] = r['load_sec']
# Arms whose rev-6 timing does not exist yet are budgeted (never run by this plan call) from assumptions, labelled in plan6.md:
#   dense knap5.155 / grid5.155 (engine93x): = the slower of the measured w4kv4 / w4kv2 per cell; hybrid fp / kv4 / kv2 (engine93hp): the DISCARDED r5 hybrid90
#   timing per item (raw5/hybrid/timing.jsonl), used only as a reservation so that n leaves room for them; their own 8 timing items are rerun when they start.
ASSUMED = []
for c in 'AB':
    for a in ('knap5.155', 'grid5.155'):
        o = [T[('dense', c, b)] for b in ('w4kv4', 'w4kv2') if ('dense', c, b) in T]
        if o and ('dense', c, a) not in T: T[('dense', c, a)] = max(o); ASSUMED.append(('dense', c, a, 'max(w4kv4,w4kv2)'))
for l in (open('/SSD/actquant_rloop/E-0091/raw5/hybrid/timing.jsonl') if os.path.exists('/SSD/actquant_rloop/E-0091/raw5/hybrid/timing.jsonl') else []):
    r = json.loads(l)
    if r['sel'] == 'timing': T[('hybrid', r['cell'], r['arm'])] = r['sec'] / r['n']; L[('hybrid', r['arm'])] = r['load_sec']; ASSUMED.append(('hybrid', r['cell'], r['arm'], 'r5 discarded timing'))
for a in ('knap5.155', 'grid5.155'): L.setdefault(('dense', a), max(v for k, v in L.items() if k[0] == 'dense') if any(k[0] == 'dense' for k in L) else 60)
miss = [(m, c, a) for m in ARMS for c in 'AB' for a in ARMS[m] if (m, c, a) not in T]
if miss:                                     # a timing unit failed: its time is taken as the slowest arm of the same model x cell (stated in plan6.md)
    for (m, c, a) in miss:
        o = [T[(m, c, b)] for b in ARMS[m] if (m, c, b) in T]; T[(m, c, a)] = max(o) if o else 3600.0; L.setdefault((m, a), max([v for k, v in L.items() if k[0] == m] or [60]))
N = {m: {c: NI[m][c] - 8 for c in 'AB'} for m in ARMS}
loads = sum(L[(m, a)] for m in ARMS for a in ARMS[m])
P_full = sum(N[m][c] * T[(m, c, a)] for m in ARMS for c in 'AB' for a in ARMS[m]) + loads
now = time.time(); used = 0.0; launch = {}; ends = {}
for l in open(f'{E}/jobs.jsonl'):
    r = json.loads(l)
    if not r.get('run_id', '').startswith('E-0091-r6-'): continue
    if r.get('event') == 'launch': launch[r['run_id']] = datetime.datetime.fromisoformat(r['launched']).timestamp()
    if r.get('event') == 'end': ends[r['run_id']] = (r['start'], r['end'])
for rid, t0 in launch.items():
    used += (ends[rid][1] - ends[rid][0]) if rid in ends else (now - t0)
Bud = 0.9 * (15 * 3600 - used)
if P_full <= Bud: f = 1.0; n = {m: dict(N[m]) for m in ARMS}
else:
    f = max(0.0, (Bud - loads) / (P_full - loads)); n = {m: {c: int(math.floor(f * N[m][c])) for c in 'AB'} for m in ARMS}
unit = {f'{m}:{a}': L[(m, a)] + sum(n[m][c] * T[(m, c, a)] for c in 'AB') for m in ARMS for a in ARMS[m]}
P_n = sum(unit.values())
plan = dict(n_rest=n, N_rest_available=N, f=f, sec_per_item=({f'{m}|{c}|{a}': T[(m, c, a)] for m in ARMS for c in 'AB' for a in ARMS[m]}), load_sec={f'{m}:{a}': L[(m, a)] for m in ARMS for a in ARMS[m]},
            missing_timing=[list(x) for x in miss], P_full_gpu_h=P_full / 3600, used_gpu_h=used / 3600, budget_gpu_h=Bud / 3600, P_at_n_gpu_h=P_n / 3600,
            unit_sec=unit, unit_timeout={u: int(1.5 * s + 900) for u, s in unit.items()}, rest_order=sorted(unit, key=lambda u: -unit[u]), assumed=[list(x) for x in ASSUMED], written=datetime.datetime.utcnow().isoformat())
json.dump(plan, open(f'{O}/plan6.json', 'w'), indent=1)
md = [f"# E-0091 rev 6 plan (timing only; written {plan['written']} UTC)", '',
      f"used so far (smoke + lanes) = {used / 3600:.2f} GPU-h; budget for the rest B = 0.9 x (15 - {used / 3600:.2f}) = {Bud / 3600:.2f} GPU-h",
      f"P_full (all remaining items, all arms) = {P_full / 3600:.2f} GPU-h (loads {loads / 3600:.3f}); f = {f:.3f}", '',
      '| model | cell | items | timing | rest available N | rest n | sec/item per arm |', '|---|---|---|---|---|---|---|']
for m in ARMS:
    for c in 'AB':
        md.append(f"| {m} | {c} | {NI[m][c]} | 8 | {N[m][c]} | {n[m][c]} | " + ', '.join(f"{a} {T[(m, c, a)]:.1f}" for a in ARMS[m]) + ' |')
md += ['', f"projected rest at n = {P_n / 3600:.2f} GPU-h; unit timeouts (s): {plan['unit_timeout']}", f"missing timing (filled with the slowest arm): {miss}", f"assumed (not measured in rev 6): {ASSUMED}"]
open(f'{O}/plan6.md', 'w').write('\n'.join(md) + '\n'); print('\n'.join(md))
