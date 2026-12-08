"""E-0023: resolve rows whose first generated token != top20_ids[0]: tie = generated token's first-step logit equals the max logit.
    python3 code/tie_check.py <E-0023 dir>   -> results/analysis/first_token_ties.json"""
import json, sys, os
E = sys.argv[1]; out = []
for c in ['grid344', 'knap7', 'grid89', 'knap13']:
    for l in open(f'{E}/results/runs/{c}/{c}.jsonl'):
        r = json.loads(l)
        if r['gen_ids'] and r['gen_ids'][0] != r['top20_ids'][0]:
            g = r['gen_ids'][0]; v = r['top20_logits'][r['top20_ids'].index(g)] if g in r['top20_ids'] else None
            out.append(dict(cfg=c, task=r['task'], cluster=r['cluster'], gen_first=g, gen_first_logit=v, max_logit=r['top20_logits'][0],
                            exact_tie=v == r['top20_logits'][0], n_tied=sum(x == r['top20_logits'][0] for x in r['top20_logits'])))
res = dict(n_flagged=len(out), n_exact_ties=sum(x['exact_tie'] for x in out), all_resolved_as_ties=all(x['exact_tie'] for x in out), rows=out)
json.dump(res, open(f'{E}/results/analysis/first_token_ties.json', 'w'), indent=1); print({k: v for k, v in res.items() if k != 'rows'})
