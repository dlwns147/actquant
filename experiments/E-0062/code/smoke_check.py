"""E-0062 smoke check (CPU): the smoke rows of knap7 (gs15) vs E-0022's stored A100 knap7 rows on the same items: prompt hash,
output text, score, first-token top-1 id, first-token logit differences. The prereg's FP16 gold log-prob check cannot be run as
written (E-0022 has no FP16 arm and stores no log-probs: only top-20 raw logits), so the substitute is the knap7 comparison:
(a) gold first token's raw logit (when in both top-20 lists), (b) gold-minus-top-1 logit (a shift-free margin), gs15 vs A100.
  python3 smoke_check.py <smoke raw dir>  -> prints json"""
import json, sys
raw = sys.argv[1]
st = {(r['task'], r['cluster']): r for r in map(json.loads, open('/SSD/actquant_rloop/work/rloop/experiments/E-0022/results/p1/knap7.jsonl'))}
out = []
for r in map(json.loads, open(f'{raw}/knap7.jsonl')):
    a = st[(r['task'], r['cluster'])]; g = (r.get('sig') or {}).get('gold_ids_head', [None])[0]
    lg = dict(zip(r['top20_ids'], r['top20_logits'])); la = dict(zip(a['top20_ids'], a['top20_logits']))
    common = [t for t in r['top20_ids'] if t in la]
    d = dict(task=r['task'], cluster=r['cluster'][:40], hash_eq=r['input_sha256'] == a['input_sha256'], text_eq=r['output'] == a['output'],
             score_gs15=r['score'], score_a100=a['score'], top1_eq=r['top20_ids'][0] == a['top20_ids'][0],
             top1_logit_gs15=r['top20_logits'][0], top1_logit_a100=a['top20_logits'][0],
             max_abs_logit_diff_common_top20=max(abs(lg[t] - la[t]) for t in common) if common else None, n_common_top20=len(common),
             gold_tok=g, gold_logit_diff=(lg[g] - la[g]) if g in lg and g in la else None,
             gold_minus_top1_gs15=(lg[g] - r['top20_logits'][0]) if g in lg else None, gold_minus_top1_a100=(la[g] - a['top20_logits'][0]) if g in la else None,
             gold_lp_gs15=(r.get('sig') or {}).get('step0_gold_lp'), out_gs15=r['output'][:60], out_a100=a['output'][:60])
    out.append(d)
print(json.dumps(out, indent=1))
