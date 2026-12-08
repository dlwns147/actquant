"""E-0053 Recorded line: per discordant item gold, each arm's prediction and class -> results/outputs.jsonl
(join of results/discordant_items.jsonl with the semantic classes in results/class_map.jsonl; smoke label-set
log-probs are in results/smoke/outputs.jsonl and lp_*.jsonl)."""
import json
E = '/SSD/actquant_rloop/work/rloop/experiments/E-0053/results'
cm = {(r['task'], r['h']): r for r in map(json.loads, open(f'{E}/class_map.jsonl'))}
ARM = {'5.155': {'knap': 'finals_7', 's0le': 's0le_3', 'fp16': 'fp16'}, '5.762': {'knap': 'finals_13', 's0le': 's0le_6', 'fp16': 'fp16'}}
n = 0
with open(f'{E}/outputs.jsonl', 'w') as f:
    for r in map(json.loads, open(f'{E}/discordant_items.jsonl')):
        c = cm[(r['task'], r['h'])]
        r['gold_class'] = c['gold_class']
        r['pred_class'] = {k: c[ARM[r['budget']][k]]['pred_class'] for k in r['pred']}
        f.write(json.dumps(r) + '\n'); n += 1
print(n, 'rows')
