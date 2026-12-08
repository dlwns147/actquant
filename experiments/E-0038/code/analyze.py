"""E-0038 analyze (fix-round copy of t13_dependency_poc.py phase_analyze, stdlib only).
Reads --lock (default results/lock/lock.json), results/panel/panel_items.jsonl and every <arm>_pick.jsonl under --verdict; writes into
--results: per_unit.jsonl (scorer format, "by": {task, cap}; decision rows = per-task components of the registered bootstrap
bounds, mean = bound; item_delta_pp / accuracy_pct = per-item rows), outputs.jsonl (per item and arm: output, tokens, first-token
logits / margin), metrics.json, analysis/bounds.json (registered task-stratified one-sided 95% bounds), analysis/summary.json.
--partial: score only the panel items that have outputs (smoke)."""
import argparse, collections, json, math, os, random

ap = argparse.ArgumentParser()
ap.add_argument('--exp', default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ap.add_argument('--results', required=True); ap.add_argument('--verdict', required=True)
ap.add_argument('--lock', default=None); ap.add_argument('--panel', default=None); ap.add_argument('--panel_from_verdict', action='store_true'); ap.add_argument('--partial', action='store_true'); ap.add_argument('--seed', type=int, default=118); ap.add_argument('--B', type=int, default=10000)
a = ap.parse_args()
TASKS = ['json_kv', 'kilt_nq', 'kilt_triviaqa', 'kilt_hotpotqa', 'icl_banking77', 'icl_clinic150']
CAP = '5.762'
RES = os.path.join(a.exp, 'results')
lock = json.load(open(a.lock or f'{RES}/lock/lock.json'))  # --lock: gs15 tf5 lock (results/lock_tf5/lock.json)
assert not lock.get('hold'), 'lock is HOLD'
if not a.panel_from_verdict:
    panel = [json.loads(x) for x in open(a.panel or f'{RES}/panel/panel_items.jsonl')]
    keys = [(r['task'], r['cluster']) for r in panel]


def load(n):
    d = {}
    for root, _, fs in sorted(os.walk(a.verdict)):
        for f in sorted(fs):
            if f == f'{n}.jsonl':
                for x in open(os.path.join(root, f)):
                    r = json.loads(x); d[(r['task'], r['cluster'])] = r
    return d


D = load('dependency_pick'); M = D if lock['identical_picks'] else load('matched_pick')
if a.panel_from_verdict:  # 12-09: results/panel/ was lost in the /NAS deletion; the item list is the dependency arm's verdict outputs
    keys = sorted(D)
    if not a.partial:
        n_t = collections.Counter(k[0] for k in keys); assert all(n_t[t] == 221 for t in TASKS) and len(keys) == 1326, n_t
miss = [k for k in keys if k not in D or k not in M]
if a.partial: keys = [k for k in keys if k in D and k in M]
else: assert not miss, f'{len(miss)} panel items without output: ' + str(collections.Counter(k[0] for k in miss))
assert keys, 'no items with output'
tasks = [t for t in TASKS if any(k[0] == t for k in keys)]
badpair = [k for k in keys if D[k].get('input_sha256') != M[k].get('input_sha256')]
assert not badpair, f'{len(badpair)} items whose two arms saw different prompts (input_sha256), e.g. {badpair[:2]}'
diff = {t: [100 * (D[k]['score'] - M[k]['score']) for k in keys if k[0] == t] for t in tasks}
mean = lambda x: sum(x) / len(x)
pt = {t: mean(diff[t]) for t in tasks}; macro = mean(list(pt.values()))
q = lambda xs, p: sorted(xs)[int(p * (len(xs) - 1))]
rng = random.Random(a.seed)
# registered bounds: paired, task-stratified cluster bootstrap of the equal-weight task mean of (dependency - matched);
# one-sided 95% -> 5th / 95th percentile of the replicate macro means. comp[p][t] = task t's mean in the replicate that
# sits at percentile p, so mean_t comp[p][t] == that bound exactly (these per-task components are what per_unit carries).
if lock['identical_picks']:
    lo = hi = 0.0; tb = {t: (0.0, 0.0) for t in tasks}; comp = {'lo': {t: 0.0 for t in tasks}, 'hi': {t: 0.0 for t in tasks}}
else:
    BT = {}; tb = {}
    for t in tasks:
        x = diff[t]; BT[t] = [mean([x[rng.randrange(len(x))] for _ in x]) for _ in range(a.B)]; tb[t] = (q(BT[t], .05), q(BT[t], .95))
    boots = [mean([BT[t][b] for t in tasks]) for b in range(a.B)]
    order = sorted(range(a.B), key=lambda b: boots[b])
    b_lo, b_hi = order[int(.05 * (a.B - 1))], order[int(.95 * (a.B - 1))]
    lo, hi = boots[b_lo], boots[b_hi]
    comp = {'lo': {t: BT[t][b_lo] for t in tasks}, 'hi': {t: BT[t][b_hi] for t in tasks}}
assert abs(mean(list(comp['lo'].values())) - lo) < 1e-9 and abs(mean(list(comp['hi'].values())) - hi) < 1e-9


def margin(r):
    lg = r.get('top20_logits') or []
    return lg[0] - lg[1] if len(lg) > 1 else None


def p_top1(r):  # softmax over the recorded top-20 logits (an upper bound on the full-vocabulary probability)
    lg = r.get('top20_logits') or []
    if not lg: return None
    z = sum(math.exp(v - lg[0]) for v in lg); return 1 / z


def ftype(r):
    if not r['output'].strip(): return 'empty'
    if r['score'] >= 1: return 'correct'
    if r['hit_max']: return 'wrong_hit_max'
    if r['score'] > 0: return 'partial'
    return 'wrong'


arms = {'dependency_pick': D, 'matched_pick': M}
os.makedirs(f'{a.results}/analysis', exist_ok=True)
with open(f'{a.results}/per_unit.jsonl', 'w') as f:
    # decision rows (scripts/score.py takes the mean over units): one unit per task = that task's component of the bootstrap
    # replicate at the registered percentile; their mean is the registered bound (lower: 5th, upper: 95th percentile).
    for met, side in (('macro_delta_lower_pp', 'lo'), ('macro_delta_upper_pp', 'hi')):
        for t in tasks:
            f.write(json.dumps(dict(metric=met, group='dependency_vs_matched', unit=f'{side}_replicate|{t}', split='eval',
                                    by={'task': t, 'cap': CAP}, value=comp[side][t])) + '\n')
    for k in keys:
        u = f'{k[0]}|{k[1]}'; by = {'task': k[0], 'cap': CAP}
        f.write(json.dumps(dict(metric='item_delta_pp', group='dependency_vs_matched', unit=u, split='eval', by=by,
                                value=100 * (D[k]['score'] - M[k]['score']))) + '\n')
        for arm, R in arms.items():
            f.write(json.dumps(dict(metric='accuracy_pct', group=arm, unit=u, split='eval', by=by, value=100 * R[k]['score'])) + '\n')
with open(f'{a.results}/outputs.jsonl', 'w') as f:
    for k in keys:
        for arm, R in arms.items():
            r = R[k]
            f.write(json.dumps(dict(task=k[0], cluster=k[1], cap=CAP, arm=arm, cfg=r['cfg'], arch_hash=lock['dependency' if arm == 'dependency_pick' else 'matched']['arch_hash'],
                                    score=r['score'], metric=r['metric'], failure_type=ftype(r), answer=r.get('answer'), output=r['output'], parsed_output=r.get('parsed_output'),
                                    gen_ids=r['gen_ids'], generated_tokens=r['generated_tokens'], hit_max=r['hit_max'], max_new_tokens=r.get('max_new_tokens'),
                                    context_tokens=r.get('context_tokens'), first_token_top20_ids=r.get('top20_ids'), first_token_top20_logits=r.get('top20_logits'),
                                    first_token_margin=margin(r), first_token_p_top1_top20=p_top1(r), input_sha256=r.get('input_sha256'), memory_bytes=r.get('memory_bytes'))) + '\n')
per_task = {}
for t in tasks:
    kk = [k for k in keys if k[0] == t]; row = dict(n=len(kk), delta_pp=pt[t], delta_lower_pp=tb[t][0], delta_upper_pp=tb[t][1])
    for arm, R in arms.items():
        rs = [R[k] for k in kk]; ms = [margin(r) for r in rs if margin(r) is not None]
        row[arm] = dict(acc_pct=100 * mean([r['score'] for r in rs]), gen_tokens_mean=mean([r['generated_tokens'] for r in rs]),
                        hit_max=sum(r['hit_max'] for r in rs), failure_types=dict(collections.Counter(ftype(r) for r in rs)),
                        margin_mean=mean(ms) if ms else None,
                        margin_mean_correct=(lambda x: mean(x) if x else None)([margin(r) for r in rs if r['score'] >= 1 and margin(r) is not None]),
                        margin_mean_wrong=(lambda x: mean(x) if x else None)([margin(r) for r in rs if r['score'] < 1 and margin(r) is not None]))
    row['n_output_differs'] = sum(D[k]['gen_ids'] != M[k]['gen_ids'] for k in kk)
    per_task[t] = row
out = dict(identical_picks=lock['identical_picks'], arch_hash_dependency=lock['dependency']['arch_hash'], arch_hash_matched=lock['matched']['arch_hash'],
           macro_delta_pp=macro, macro_delta_lower_pp=lo, macro_delta_upper_pp=hi, bound_components_per_task=comp, B=a.B, seed=a.seed, win=lo > 2, kill=hi < 2,
           n_items=len(keys), n_missing=len(miss), partial=a.partial, tasks=tasks, per_task=per_task)
json.dump(out, open(f'{a.results}/analysis/bounds.json', 'w'), indent=1)
json.dump({'macro_delta_lower_pp': {'dependency_vs_matched': [lo]}, 'macro_delta_upper_pp': {'dependency_vs_matched': [hi]},
           'macro_delta_pp': {'dependency_vs_matched': [macro]},
           'accuracy_pct': {arm: {t: per_task[t][arm]['acc_pct'] for t in tasks} for arm in arms}}, open(f'{a.results}/metrics.json', 'w'), indent=1)
print('ANALYZE n', len(keys), 'missing', len(miss), 'macro', round(macro, 3), 'bounds', round(lo, 3), round(hi, 3), 'win', lo > 2, 'kill', hi < 2)
for t in tasks: print(t, json.dumps({k: v for k, v in per_task[t].items()}))
