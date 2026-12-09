"""E-0062 finalize: raw per-item rows (<raw>/<cfg>.jsonl, <cfg>.j.json) -> <res>/per_unit.jsonl, metrics.json, outputs.jsonl.
per_unit.jsonl (one line per item and config): metric "score" (gs15, E-0022's scorer), group = config, unit = task|cluster,
by = {task, config, budget}; plus metric "score_a100" (E-0022's stored A100 row for the same config x item) and "same_output"
(1 if the gs15 generated text equals the A100 text) for the 42 E-0022 configs.
metrics.json: per config x task accuracy gs15 vs A100 and item agreement; per task (and per task x budget) the config ranking by
accuracy on each stack and Kendall tau-b between them; failure types counted in the outputs; J per config; throughput.
  python3 finalize.py <raw dir> <results dir> [--require_complete] [--run_ids a,b]"""
import collections, json, math, os, sys
E22 = '/SSD/actquant_rloop/work/rloop/experiments/E-0022/results/p1'
TASKS = ['json_kv', 'kilt_nq', 'kilt_triviaqa', 'kilt_hotpotqa', 'icl_banking77', 'icl_clinic150']
CF = json.load(open('/SSD/actquant_rloop/work/rloop/experiments/E-0062/results/inputs/cfgs.json'))
BUD = {c['name']: c['budget'] for c in CF}

def kendall_tau_b(x, y):
    n = len(x); c = d = tx = ty = 0
    for i in range(n):
        for j in range(i + 1, n):
            a = (x[i] > x[j]) - (x[i] < x[j]); b = (y[i] > y[j]) - (y[i] < y[j])
            if a == 0 and b == 0: continue
            if a == 0: tx += 1
            elif b == 0: ty += 1
            elif a == b: c += 1
            else: d += 1
    den = math.sqrt((c + d + tx) * (c + d + ty))
    return (c - d) / den if den else None

def failure_type(r):
    t = r['output'].strip(); p = r.get('parsed_output')
    if r['score'] >= 1: return 'correct'
    if not t: return 'empty'
    if r['hit_max']: return 'hit_max_wrong'
    if r['task'].startswith('icl_'):
        return 'label_wrong' if str(p).strip().isdigit() else 'label_unparsable'
    if r['task'] == 'json_kv':
        return 'other_value' if any(ch.isdigit() for ch in t[:12]) else 'non_value_text'
    return 'wrong_answer' if r['score'] == 0 else 'partial'

def main(raw, res, require_complete=False, run_ids=''):
    os.makedirs(res, exist_ok=True)
    rows = {}
    for f in sorted(os.listdir(raw)):
        if f.endswith('.jsonl') and f != 'timing.jsonl':
            for x in open(f'{raw}/{f}'):
                r = json.loads(x); rows[(r['cfg'], r['task'], r['cluster'])] = r
    cfgs = [c['name'] for c in CF if any(k[0] == c['name'] for k in rows)]
    a100 = {}
    for c in cfgs:
        if os.path.exists(f'{E22}/{c}.jsonl'):
            for x in open(f'{E22}/{c}.jsonl'):
                r = json.loads(x); a100[(c, r['task'], r['cluster'])] = r
    pu = []; outs = []
    for k, r in rows.items():
        c, t, cl = k; by = dict(task=t, config=c, budget=BUD[c]); u = f'{t}|{cl}'
        pu.append(dict(metric='score', group=c, unit=u, value=r['score'], by=by))
        if k in a100:
            pu.append(dict(metric='score_a100', group=c, unit=u, value=a100[k]['score'], by=by))
            pu.append(dict(metric='same_output', group=c, unit=u, value=float(a100[k]['output'] == r['output']), by=by))
        s = r.get('sig', {})
        outs.append(dict(cfg=c, task=t, cluster=cl, score=r['score'], failure=failure_type(r), output=r['output'], parsed_output=r.get('parsed_output'),
                         answer=r['answer'], generated_tokens=r['generated_tokens'], hit_max=r['hit_max'], context_tokens=r['context_tokens'],
                         top5_ids=r['top20_ids'][:5], top5_logits=r['top20_logits'][:5], input_sha256_ok=r.get('input_sha256_ok'),
                         gold_lp=s.get('gold_lp'), gold_margin=s.get('gold_margin'), step0_gold_lp=s.get('step0_gold_lp'),
                         step0_gold_margin=s.get('step0_gold_margin'), gold_content_reason=s.get('content_reason'),
                         decision_token=s.get('decision_token'), decision_margin=s.get('decision_margin'), decision_lp=s.get('decision_lp'),
                         a100_score=a100[k]['score'] if k in a100 else None, a100_output=a100[k]['output'] if k in a100 else None, item_s=r.get('item_s')))
    with open(f'{res}/per_unit.jsonl', 'w') as f:
        for x in pu: f.write(json.dumps(x) + '\n')
    with open(f'{res}/outputs.jsonl', 'w') as f:
        for x in outs: f.write(json.dumps(x, default=str) + '\n')
    M = dict(n_rows=len(rows), configs=cfgs, per_cfg_task={}, per_task={}, failures={}, J={}, throughput={})
    mean = lambda v: sum(v) / len(v) if v else None
    for c in cfgs:
        for t in TASKS:
            ks = [k for k in rows if k[0] == c and k[1] == t]
            if not ks: continue
            ka = [k for k in ks if k in a100]
            M['per_cfg_task'][f'{c}|{t}'] = dict(n=len(ks), acc_gs15=mean([rows[k]['score'] for k in ks]),
                n_a100=len(ka), acc_a100_same_items=mean([a100[k]['score'] for k in ka]), acc_gs15_same_items=mean([rows[k]['score'] for k in ka]),
                score_agree=mean([float(rows[k]['score'] == a100[k]['score']) for k in ka]), text_agree=mean([float(rows[k]['output'] == a100[k]['output']) for k in ka]),
                gen_tokens_gs15=mean([rows[k]['generated_tokens'] for k in ks]), hit_max_gs15=mean([float(rows[k]['hit_max']) for k in ks]),
                hash_ok=mean([float(bool(rows[k].get('input_sha256_ok'))) for k in ks]),
                gold_lp_mean=mean([rows[k]['sig']['gold_lp'] for k in ks if rows[k].get('sig', {}).get('gold_lp') is not None]),
                decision_margin_mean=mean([rows[k]['sig']['decision_margin'] for k in ks if rows[k].get('sig', {}).get('decision_margin') is not None]))
            M['failures'][f'{c}|{t}'] = dict(collections.Counter(failure_type(rows[k]) for k in ks))
    for t in TASKS:
        for bsel in ('all', '5.155', '5.762'):
            cc = [c for c in cfgs if c != 'fp16' and (bsel == 'all' or BUD[c] == bsel) and M['per_cfg_task'].get(f'{c}|{t}', {}).get('n_a100')]
            if len(cc) < 2: continue
            g = [M['per_cfg_task'][f'{c}|{t}']['acc_gs15_same_items'] for c in cc]; h = [M['per_cfg_task'][f'{c}|{t}']['acc_a100_same_items'] for c in cc]
            M['per_task'][f'{t}|{bsel}'] = dict(n_cfgs=len(cc), kendall_tau_b=kendall_tau_b(g, h),
                                                rank_gs15=[c for _, c in sorted(zip(g, cc), key=lambda z: -z[0])], acc_gs15=dict(zip(cc, g)), acc_a100=dict(zip(cc, h)))
    for c in cfgs:
        if os.path.exists(f'{raw}/{c}.j.json'):
            j = json.load(open(f'{raw}/{c}.j.json')); M['J'][c] = {k: j.get(k) for k in ('J_gov', 'J_wiki', 'top1_agree_gov', 'top1_agree_wiki', 'resident_bytes', 'memory_bytes', 'ctype', 'seconds')}
    if os.path.exists(f'{raw}/timing.jsonl'):
        for x in open(f'{raw}/timing.jsonl'):
            r = json.loads(x); M['throughput'].setdefault(r['cfg'], []).append({k: r[k] for k in ('run_id', 't_sample_s', 's_per_item', 'n_new_items', 'j_s', 'gpu')})
    M['complete'] = all(sum(1 for k in rows if k[0] == c['name']) == 600 for c in CF) and all(os.path.exists(f'{raw}/{c["name"]}.j.json') for c in CF)
    json.dump(M, open(f'{res}/metrics.json', 'w'), indent=1)
    print(f'[finalize] rows {len(rows)} cfgs {len(cfgs)} per_unit {len(pu)} complete {M["complete"]}')
    if require_complete:
        if not M['complete']: print('[finalize] INCOMPLETE: no finalize.done'); return 1
        open(f'{res}/finalize.done', 'w').write(json.dumps(dict(run_ids=[x for x in run_ids.split(',') if x], n_rows=len(rows))) + '\n')
    return 0

if __name__ == '__main__':
    av = sys.argv[1:]; rc = av.index('--require_complete') if '--require_complete' in av else None
    rid = av[av.index('--run_ids') + 1] if '--run_ids' in av else ''
    sys.exit(main(av[0], av[1], rc is not None, rid))
