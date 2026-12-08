"""E-0012 fix1 (audit round 0): reconcile every measured job in results/jobs.jsonl with its log, the archived
architecture row it loaded, and the raw output it wrote. CPU only, reads files only.
    python3 tests/rloop/e0012_reconcile_logs.py <results_dir>          (cwd = search dir, for save/awq_table/...)
Writes <results_dir>/job_log_reconciliation.json and copies each log to <results_dir>/job_logs_txt/<name>.txt
(lines containing HF_TOKEN would be dropped; none are expected)."""
import ast, csv, hashlib, json, os, re, sys

R = sys.argv[1]
EXPECT = {'knap': {'4.548': '1', '5.155': '7', '5.357': '9', '5.762': '13'},
          's0le': {'4.548': '0', '5.155': '3', '5.357': '4', '5.762': '6'}}
os.makedirs(f'{R}/job_logs_txt', exist_ok=True)
jobs = [json.loads(l) for l in open(f'{R}/jobs.jsonl')]
rows, ok_all = [], True
for jb in jobs:
    lp = f'{R}/jobs/{jb["log"]}'
    chk = dict(name=jb['name'], job_id=jb['job_id'], ledger_rc=jb['rc'], ledger_secs=jb['secs'], ledger_gpu_h=jb['gpu_h'], log_present=os.path.exists(lp))
    lines = [l for l in open(lp, errors='replace').read().splitlines() if 'HF_TOKEN' not in l] if chk['log_present'] else []
    open(f'{R}/job_logs_txt/{jb["name"]}.txt', 'w').write('\n'.join(lines) + '\n')
    txt = '\n'.join(lines); cmd = jb['cmd'][-1]
    chk['log_mentions_job_id'] = jb['job_id'] in txt
    chk['log_has_traceback'] = 'Traceback' in txt
    tb = re.findall(r'^(\w+Error: .*)$', txt, re.M); chk['log_error_lines'] = tb
    outs = re.findall(r'--arm (\S+)( --smoke)? --out (\S+)', cmd)
    arms = []
    for arm, smoke, out in outs:
        w, b = arm.split(':'); a = dict(arm=arm, smoke=bool(smoke), out=os.path.relpath(out, os.path.dirname(os.path.abspath(R))) if out.startswith('/') else out)
        m = re.search(rf'\[e0012\] arm {re.escape(arm)}: (\S+) idx (\d+) (\{{.*\}})', txt)
        a['log_arch_dir'], a['log_idx'] = (m.group(1), m.group(2)) if m else (None, None)
        a['log_row'] = ast.literal_eval(m.group(3)) if m else None
        a['expected_idx'] = EXPECT[w][b]; a['idx_matches_expected'] = a['log_idx'] == a['expected_idx']
        if m:
            r = next(x for x in csv.DictReader(open(m.group(1) + '/archs.csv')) if x['idx'] == m.group(2))
            a['archs_csv_budget'] = r['budget']; a['budget_matches'] = r['budget'] == b
            a['archs_csv_who_or_memory'] = r.get('who') or r.get('memory_gib')
            a['memory_within_budget'] = (float(r['memory_gib']) <= float(b)) if 'memory_gib' in r else ('knap' in r['who'] and r['budget'] == b)
            a['arch_json_sha256_16'] = hashlib.sha256(r['arch_json'].encode()).hexdigest()[:16]
            a['log_row_equals_csv_row'] = {k: v for k, v in r.items() if k != 'arch_json'} == a['log_row']
        dm = re.search(rf'\[e0012\] {re.escape(arm)} done (\d+) prompts', txt); a['log_done_prompts'] = int(dm.group(1)) if dm else None
        rp = out if out.startswith('/') else None
        if rp and os.path.exists(rp):
            recs = [json.loads(l) for l in open(rp)]
            a['raw_rows'] = len(recs); a['raw_arm_field_all_match'] = all(x['arm'] == arm for x in recs)
            a['raw_unique_prompts'] = len({(x['seed'], x['j']) for x in recs}); a['raw_orders_per_row'] = sorted({len(x['orders']) for x in recs})
        else:
            a['raw_rows'] = 0 if rp else None
        a['count_consistent'] = (a['log_done_prompts'] == a['raw_rows']) if a['log_done_prompts'] is not None else (a['raw_rows'] in (0, None))
        arms.append(a)
    chk['arms'] = arms
    mf = re.search(r'(\d+) base prompts x 4 orders', txt); chk['log_first_base_prompt_line'] = mf.group(0) if mf else None
    # exit-status consistency: rc==0 <=> no traceback and every arm reported 'done'; rc!=0 <=> traceback and no raw rows
    if jb['rc'] == 0:
        chk['rc_consistent'] = (not chk['log_has_traceback']) and all(a['log_done_prompts'] is not None for a in arms)
    else:
        chk['rc_consistent'] = chk['log_has_traceback'] and all(not a['raw_rows'] for a in arms)
    good = chk['log_present'] and chk['log_mentions_job_id'] and chk['rc_consistent'] and all(
        a['count_consistent'] and (a['log_idx'] is None and jb['rc'] != 0 or a['idx_matches_expected'] and a.get('budget_matches') and a.get('log_row_equals_csv_row') and a.get('memory_within_budget'))
        for a in arms)
    chk['all_consistent'] = bool(good); ok_all &= bool(good)
    rows.append(chk)
res = dict(n_jobs=len(jobs), n_logs_present=sum(r['log_present'] for r in rows), all_consistent=ok_all, jobs=rows)
json.dump(res, open(f'{R}/job_log_reconciliation.json', 'w'), indent=1)
for r in rows:
    print(r['name'], r['job_id'], 'rc', r['ledger_rc'], 'log', r['log_present'], 'consistent', r['all_consistent'],
          [(a['arm'], a['log_idx'], a.get('archs_csv_who_or_memory'), a['log_done_prompts'], a['raw_rows']) for a in r['arms']], r['log_error_lines'])
print('ALL CONSISTENT:', ok_all)
