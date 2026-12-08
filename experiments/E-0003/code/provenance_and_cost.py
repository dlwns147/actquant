"""E-0003 audit fix round 1 (CPU-only bookkeeping, no model or GPU).
(1) Provenance: for every execution log under results/jobs/ record sha256, SLURM job id (from the [cpu_job] line),
    in-job start/end timestamps (__RLOOP_T0/T1), the replay's own timer, GPU name, and whether results/jobs.jsonl
    has a ledger row for it.
(2) Cost sensitivity: GPU-hours for three 50x200 searches as a function of the exact-hit rate h, using
    per-round proposal overhead measured in these logs and a per-miss cost DERIVED from the LEDGER's recorded
    whole-search totals (31-48 GPU-h per ~10,000 evaluations), because the archive holds no per-evaluation timings.
usage: python3 code/provenance_and_cost.py   (run from experiments/E-0003)"""
import json, hashlib, re, glob, os

R = 'results'
ledger = {json.loads(l)['log']: json.loads(l) for l in open(f'{R}/jobs.jsonl') if l.strip()}
prov = []
for f in sorted(glob.glob(f'{R}/jobs/*.log')):
    t = open(f).read()
    g = lambda p: (m.group(1) if (m := re.search(p, t)) else None)
    t0, t1 = g(r'__RLOOP_T0 (\d+)'), g(r'__RLOOP_T1 (\d+)')
    sel = re.search(r'\((\d+)s = fit/predict (\d+) \+ select (\d+) \+ map (\d+)\)', t)
    base = os.path.basename(f)
    raw = open(f, 'rb').read()
    jid = g(r'leesangjun_actquant_(\d+)_')
    prov.append(dict(log=base, sha256=hashlib.sha256(raw).hexdigest(), log_bytes=len(raw), slurm_job_id=jid,
                     ledger_job_id=ledger[base]['job_id'] if base in ledger else None,
                     job_id_matches_ledger=(ledger[base]['job_id'] == jid) if base in ledger else None,
                     start_epoch=int(t0) if t0 else None, end_epoch=int(t1) if t1 else None,
                     in_job_secs=(int(t1) - int(t0)) if t0 and t1 else None, replay_secs=int(g(r'done in (\d+)s') or -1),
                     round1_proposal_secs=int(sel.group(1)) if sel else None, gpu=g(r'done in \d+s on (.+)'),
                     hits_line=g(r'(\[e0003\] seed .*)'), in_ledger=base in ledger,
                     ledger_secs=ledger[base]['secs'] if base in ledger else None,
                     ledger_gpu_h=ledger[base]['gpu_h'] if base in ledger else None,
                     pool_check_line=g(r'(\[bo3\] pool check: .*)'),
                     pool_check_meaning='archive-lookup consistency only: the replay evaluator returns stored J for these 6 seed-pool configs and never runs the model, so "re-measured" in the search routine\'s print means "looked up"; no independent prose rescoring was performed',
                     log_text=t))
for s in sorted(glob.glob(f'{R}/jobs/*.sbatch')):
    if not os.path.exists(s[:-7] + '.log'):
        prov.append(dict(sbatch=os.path.basename(s), log=None, note='sbatch written; no log, no jobs.jsonl row, no result JSON and an empty submit output. No recorded result exists; whether it executed is unverified (no authorized scheduler record consulted)'))
rec = sum(p['ledger_gpu_h'] or 0 for p in prov if p.get('log'))
unrec = sum(p['in_job_secs'] / 3600 for p in prov if p.get('log') and not p['in_ledger'])
json.dump(dict(jobs=prov, recorded_gpu_h=round(rec, 6), unrecorded_in_job_gpu_h=round(unrec, 6),
               note='unrecorded = in-job T1-T0 of logs without a jobs.jsonl row (1 GPU); UNVERIFIED: no jobs.jsonl row and not reconciled against any scheduler accounting record. recorded_gpu_h is the only ledger-verified compute.',
               deployed_replay_script=dict(path='search/tests/rloop/e0003_replay.py', sha256=hashlib.sha256(open('code/e0003_replay.py','rb').read()).hexdigest(), note='code/e0003_replay.py is a copy; the deployed file under search/tests/rloop/ had the same sha256 when this script was run (checked separately with sha256sum)')),
          open(f'{R}/provenance.json', 'w'), indent=1)

# --- cost sensitivity -------------------------------------------------------------------------------------------
prop = [p['round1_proposal_secs'] for p in prov if p.get('round1_proposal_secs')]
p_lo, p_hi = min(prop), max(prop)                       # measured round-1 proposal overhead, s per round (1 GPU)
c_lo, c_hi = 31 * 3600 / 10000, 48 * 3600 / 10000       # s per evaluation, from LEDGER whole-search totals
rounds, per, seeds, cap = 200, 50, 3, 64.0
rows = []
for h in [0.0, 0.05, 0.10, 0.16, 0.30, 0.50, 0.75, 1.0]:
    lo = seeds * rounds * (p_lo + per * (1 - h) * c_lo) / 3600
    hi = seeds * rounds * (p_hi + per * (1 - h) * c_hi) / 3600
    rows.append(dict(hit_rate=h, search_gpu_h_low=round(lo, 1), search_gpu_h_high=round(hi, 1),
                     room_left_for_benchmarks_and_checks_low=round(cap - hi, 1), room_left_high=round(cap - lo, 1)))
# hit rate at which search alone fits under the cap (miss cost and overhead at their low / high ends)
need = lambda p, c: 1 - (cap * 3600 / (seeds * rounds) - p) / (per * c)
json.dump(dict(assumptions=dict(proposal_secs_per_round=[p_lo, p_hi], proposal_source='round-1 proposal time in the 5 replay logs (L40S); later rounds not timed',
                                miss_secs=[round(c_lo, 2), round(c_hi, 2)], miss_source='LEDGER stage-2 row: typical recorded cost 31-48 GPU-h per model for ~10,000 evaluations (includes the historical proposal overhead, so adding p double-counts some overhead); no per-evaluation trace timing exists in the archive',
                                hit_secs=0.0, hit_source='archive lookup; evaluator never runs the model',
                                rounds=rounds, per_round=per, seeds=seeds, cap_gpu_h=cap,
                                benchmark_and_check_reserve='NOT PRICED: no recorded per-pick HELMET-200 / LongBench-16K or repeat-scoring cost was located for this report'),
               rows=rows, hit_rate_needed_for_search_alone_under_cap=dict(low_cost_end=round(need(p_lo, c_lo), 3), high_cost_end=round(need(p_hi, c_hi), 3)),
               observed_round1_hit_rates_new_seeds=[0.16, 0.10, 0.00]),
          open(f'{R}/cost_sensitivity.json', 'w'), indent=1)
print(json.dumps(dict(recorded=rec, unrecorded=unrec, prop=[p_lo, p_hi], need=[need(p_lo, c_lo), need(p_hi, c_hi)]), indent=0))
for r in rows: print(r)
