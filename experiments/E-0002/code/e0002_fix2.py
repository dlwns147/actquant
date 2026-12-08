"""E-0002 audit round 2 supplement (CPU only, no model calls). Usage: python3 e0002_fix2.py <experiment_dir>

1. Runtime logs: the audit bundle drops files matching *.log, so every SLURM log in results/jobs/ is copied verbatim to
   results/job_logs/<name>.log.txt (sha256 of original and copy recorded), and its __RLOOP_T0/__RLOOP_T1 stamps are
   checked against the seconds recorded in results/jobs.jsonl.
2. Requeue reconciliation: the first allocation of job 1701208 is reconstructed only from the operator record
   results/operator_record/squeue_snapshots.txt (verbatim squeue/scontrol output captured in the executor sessions).
3. Input-identity scope: which archived-generation inputs are shown identical to the new scoring inputs, and by what.
4. Ceiling contrasts with both endpoints of every bracketed optimum.
5. Availability of generated token sequences in the archived generator output.
"""
import hashlib, json, os, re, sys, datetime as dt
E = sys.argv[1]; R = f'{E}/results'; A = f'{R}/analysis'
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
def dump(o, p):
    json.dump(o, open(p, 'w'), indent=1); print('wrote', p, flush=True)

# ------------------------------------------------------------------ 1. logs
os.makedirs(f'{R}/job_logs', exist_ok=True)
recs = [json.loads(l) for l in open(f'{R}/jobs.jsonl')]
logs = {}
for fn in sorted(os.listdir(f'{R}/jobs')):
    if not fn.endswith('.log'): continue
    src = f'{R}/jobs/{fn}'; dst = f'{R}/job_logs/{fn}.txt'
    data = open(src, 'rb').read(); open(dst, 'wb').write(data)
    txt = data.decode('utf-8', 'replace')
    t0 = re.search(r'^__RLOOP_T0 (\d+)', txt, re.M); t1 = re.search(r'^__RLOOP_T1 (\d+)', txt, re.M)
    logs[fn] = dict(copy=f'job_logs/{fn}.txt', sha256_original=sha(src), sha256_copy=sha(dst), bytes=len(data),
                    t0=int(t0.group(1)) if t0 else None, t1=int(t1.group(1)) if t1 else None)
ledger = []
for r in recs:
    L = logs.get(r['log'])
    row = dict(job_id=r['job_id'], name=r['name'], gpus=r['gpus'], rc=r['rc'], secs_recorded=r['secs'], gpu_h_recorded=r['gpu_h'],
               log_present=L is not None)
    if L:
        row.update(log_copy=L['copy'], sha256=L['sha256_original'], copy_identical=L['sha256_original'] == L['sha256_copy'])
        if L['t0'] and L['t1']:
            row.update(stamp_secs=L['t1'] - L['t0'], stamps_match_record=abs((L['t1'] - L['t0']) - r['secs']) <= 1,
                       start_kst=dt.datetime.utcfromtimestamp(L['t0'] + 9 * 3600).strftime('%H:%M:%S'),
                       end_kst=dt.datetime.utcfromtimestamp(L['t1'] + 9 * 3600).strftime('%H:%M:%S'))
        else:
            row.update(stamp_secs=None, stamps_match_record=None,
                       note='no __RLOOP_T1 stamp: the job was cancelled (scancel) before completion; rloop recorded the wall time it measured')
    ledger.append(row)
sbatch_without_record = sorted({f[:-7] for f in os.listdir(f'{R}/jobs') if f.endswith('.sbatch')} - {r['name'] for r in recs})

# ------------------------------------------------------------------ 2. requeue of job 1701208 from the operator record
snap = open(f'{R}/operator_record/squeue_snapshots.txt').read()
blocks = [b for b in snap.split('\n=== ')[1:]]
obs = []
for b in blocks:
    ts = b.split()[0]
    for line in b.splitlines():
        if re.match(r'\s*1701208\b', line):
            obs.append(dict(utc=ts, line=' '.join(line.split())))
utc = lambda s: dt.datetime.strptime(s[:19], '%Y-%m-%dT%H:%M:%S')
# time-left 2-23:35:39 of a 3-00:00:00 limit at the snapshot -> start; RUNNING 47:15 last seen, PENDING 0:00 next
first_run = [o for o in obs if 'n86' in o['line']]
tl = re.search(r'3-00:00:00\s+2-(\d+):(\d+):(\d+)', first_run[-1]['line']).groups()
el = 24 * 3600 - (int(tl[0]) * 3600 + int(tl[1]) * 60 + int(tl[2]))
start = utc(first_run[-1]['utc']) - dt.timedelta(seconds=el)
last_run = [o for o in obs if 'RUNNING' in o['line'] and '47:15' in o['line']][0]
pend = [o for o in obs if 'PENDING' in o['line']][0]
lo_s = 47 * 60 + 15; hi_s = (utc(pend['utc']) - start).total_seconds()
second = [r for r in ledger if r['job_id'] == '1701208'][0]
requeue = dict(
    evidence='Operator record only: verbatim squeue/scontrol lines captured in the executor session transcripts at the listed UTC times '
             '(results/operator_record/squeue_snapshots.txt). No scheduler accounting record exists for this user (sacct: Permission denied). '
             'The first allocation\'s own SLURM log was overwritten when SLURM requeued the job, so that allocation\'s runtime output is '
             'UNVERIFIABLE apart from the partial log tail (progress lines up to 101/175) and the 19,249-byte log listing captured at '
             '2026-12-02T18:40Z (03:40 KST) in the same operator record.',
    observations_1701208=obs,
    first_allocation=dict(node='n86', start_utc_from_time_left=start.isoformat(), last_seen_running_utc=last_run['utc'],
                          first_seen_pending_utc=pend['utc'], elapsed_lower_s=lo_s, elapsed_upper_s=hi_s,
                          gpu_h=[round(lo_s / 3600, 4), round(hi_s / 3600, 4)]),
    second_allocation=dict(node='n83', start_kst=second.get('start_kst'), end_kst=second.get('end_kst'), secs=second.get('stamp_secs'),
                           gpu_h_recorded=second['gpu_h_recorded'], log=second.get('log_copy')),
    output_writer='fp16.jsonl was written by the second allocation only (scorer opens the file with mode "w"; 175 lines; its records '
                  'differ from the first allocation\'s logged progress timings).')
total_rec = round(sum(r['gpu_h'] for r in recs), 6)
charge = dict(recorded_in_jobs_jsonl=total_rec, unrecorded_first_allocation_1701208=requeue['first_allocation']['gpu_h'],
              corrected_total=[round(total_rec + g, 4) for g in requeue['first_allocation']['gpu_h']],
              unobserved_windows_max_gpu_h={'1701429': 0.089, '1701433': 0.257},
              corrected_total_if_both_windows_were_used=round(total_rec + requeue['first_allocation']['gpu_h'][1] + 0.089 + 0.257, 4),
              cap=3.0,
              status='The cap is exceeded under every reconstruction. The first-allocation term rests on the operator record, not on a '
                     'scheduler accounting record, and is labelled unverifiable at the level of runtime output.')
dump(dict(logs=ledger, sbatch_scripts_without_job_record=sbatch_without_record, requeue_1701208=requeue, charge=charge,
          bundle_note='results/jobs/*.log are excluded by the audit bundler (shutil.ignore_patterns("*.log")); results/job_logs/*.log.txt are '
                      'byte-identical copies made so the logs reach the auditor.'),
     f'{A}/job_logs_reconciliation.json')

# ------------------------------------------------------------------ 3. input-identity scope
TAGS = ['fp16', 'finals:7', 'finals:13', 's0le:3', 's0le:6']
fn = {'fp16': 'fp16', 'finals:7': 'finals_7', 'finals:13': 'finals_13', 's0le:3': 's0le_3', 's0le:6': 's0le_6'}
dv = json.load(open(f'{A}/decoder_verification.json'))
scope = {}
for t in TAGS:
    G = {r['h']: r for r in json.load(open(f'{R}/archived_inputs/R17_rename_{fn[t]}_icl_trec_coarse.json'))['recs']}
    S = {}
    for l in open(f'{R}/raw_scores/{fn[t]}.jsonl'):
        r = json.loads(l); S[r['h']] = r
    H = sorted(set(G) & set(S))
    gen_keys = sorted({k for h in H for m in G[h]['maps'] for k in m})
    for k in range(4):
        new_eq_ref = sum(S[h]['maps'][k]['prompt_sha256'] == h for h in H)
        hist_hash = sum('prompt_sha256' in G[h]['maps'][k] or 'input_sha256' in G[h]['maps'][k] for h in H)
        c = dv['cells'][f'{t}|map{k}']
        if k == 0:
            basis = ('All questions: the archived generator asserted, at run time and for every question it recorded, that the identity-map '
                     'token sequence hashes to the stored s0le-run input_sha256 h (assert at rename_probe_R17_archived_generator.py:115); '
                     f'the new scorer stored prompt_sha256 equal to h for {new_eq_ref}/{len(H)} questions. Both token sequences therefore '
                     'share one sha256.')
            n_identity = new_eq_ref
        else:
            basis = ('No historical mapped-input hash exists (the archived generator stored only k, gold, pred, ok, n_tok and, for some '
                     f'questions, lp). Direct evidence of identical inputs is limited to the {c["n_lp_verified"]} questions whose archived '
                     'teacher-forced label scores equal the new ones exactly; for the remaining questions only the mapped gold label (all '
                     f'{len(H)} match) and code identity of the map construction, substitution and tokenisation support identity.')
            n_identity = c['n_lp_verified']
        scope[f'{t}|map{k}'] = dict(n_questions=len(H), n_inputs_shown_identical=n_identity, basis=basis,
                                    historical_mapped_input_hashes=hist_hash, mapped_gold_match=len(H) - c['gold_mismatch'],
                                    parsed_class_agreement_all=c['agree_all'], gate_095=c['gate_095_all'])
ci = dv['code_identity']
dump(dict(
    claim='Identical archived inputs are SHOWN for all 175 questions on the original map (map0) in every arm, and on maps 1-3 only for the '
          'questions with exactly matching archived label scores (63-68 of 175 per arm and map). For the other maps 1-3 questions identity '
          'is NOT shown; it is only supported by identical mapped gold labels and identical source code. The round-1 statement '
          '"identical archived inputs throughout" is withdrawn.',
    flag_renamed={'item_rebuild_identical': 'renamed fwd_helper_and_row_selection_identical: it compares the forward-call helper fwd() '
                  'and the row-selection expression "sel = [j * b + j % b ...", not the rebuilt token sequences',
                  'fwd_helper_and_row_selection_identical': ci['item_rebuild_identical']},
    code_identity_other_flags={k: v for k, v in ci.items() if k not in ('item_rebuild_identical',)},
    archived_generator_record_keys=gen_keys,
    generated_tokens='UNAVAILABLE: the archived generator kept only the parsed class (pred) and the generated-token count (n_tok), not '
                     'the generated token sequence or text, so the discordance table can list parsed predictions only. The 95% gate is '
                     'therefore a parsed-class agreement gate.',
    cells=scope), f'{A}/input_identity_scope.json')

# ------------------------------------------------------------------ 4. ceiling endpoints
oc = json.load(open(f'{A}/offset_ceiling.json')); P = oc['per_arm_map']
def br(t, k):
    g = P[f'{t}|map{k}']['in_sample_gold_optimal']; return g['n_correct_verified'], g['n_correct_upper_bound']
ends = {}
for bud, kt, st in [('5.155', 'finals:7', 's0le:3'), ('5.762', 'finals:13', 's0le:6')]:
    for tag in (kt, st):
        for k in range(4):
            raw = round(P[f'{tag}|map{k}']['raw_constrained_acc'] * 175)
            fl, fu = br('fp16', k); kl, ku = br(tag, k)
            ends[f'{bud}|{tag}|map{k}'] = dict(
                fp16_ceiling_correct=[fl, fu], arm_ceiling_correct=[kl, ku], arm_raw_correct=raw,
                raw_minus_fp16_ceiling_questions=[raw - fu, raw - fl],
                raw_minus_fp16_ceiling_acc=[round((raw - fu) / 175, 4), round((raw - fl) / 175, 4)],
                ceiling_minus_fp16_ceiling_questions=[kl - fu, ku - fl],
                ceiling_minus_fp16_ceiling_acc=[round((kl - fu) / 175, 4), round((ku - fl) / 175, 4)])
dump(dict(definition='Endpoints [min, max] over the optimisation brackets. raw minus ceiling uses [raw - FP16 upper, raw - FP16 lower]; '
                     'ceiling minus ceiling subtracts opposing endpoints [arm lower - FP16 upper, arm upper - FP16 lower]. Counts out of 175 '
                     'questions; in-sample, gold-informed, no interval.', contrasts=ends), f'{A}/offset_ceiling_endpoints.json')
print('done')
