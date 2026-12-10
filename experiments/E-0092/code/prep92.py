"""E-0092 inputs (any python with transformers; run once).
- prefixes.json (gate 2, engine controls): 50 forced FP histories = E-0085 fp16 MATH traces (its first 50 item ids, the
  E-0085 prompt template). Prefix i: prompt ids + the first D_i generated tokens of the fp16 trace; D = 100 for i < 25
  (prompt 45-110 + 100: one K flush, V pops under way), D = 1000 for i >= 25 (>= 7 K flushes). Scored positions: the last
  16 forced tokens (k = D-16 .. D-1); the logits that predict trace[k] given prompt + trace[:k].
- greedy.json (reported, not gated): 20 prompts (E-0085 items 50-69) for 512-token greedy continuations.
- math.json: the E-0085 100 MATH items with prompt ids (gate 3 / 4).
python code/prep92.py <out dir>"""
import json, os, sys
from transformers import AutoTokenizer
E85 = '/SSD/actquant_rloop/work/rloop/experiments/E-0085/results/items/math.json'
RAW = '/SSD/actquant_rloop/E-0085/raw/fp16_math.jsonl'
SUF = '\nPlease reason step by step, and put your final answer within \\boxed{}.'
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
tok = AutoTokenizer.from_pretrained('/SSD/huggingface/Qwen/Qwen3-8B')
items = json.load(open(E85))
ids = lambda x: tok(tok.apply_chat_template([{'role': 'user', 'content': x['problem'] + SUF}], tokenize=False, add_generation_prompt=True,
                                            enable_thinking=True), add_special_tokens=False).input_ids
fp = {json.loads(l)['id']: json.loads(l) for l in open(RAW)}
pre = []
for i, x in enumerate(items[:50]):
    D = 100 if i < 25 else 1000; g = fp[x['id']]['gen_ids']; assert len(g) > D and fp[x['id']]['prompt_len'] == len(ids(x))
    pre.append(dict(pid=i, id=x['id'], prompt_ids=ids(x), force=g[:D], D=D, score_from=D - 16, total=len(ids(x)) + D))
json.dump(pre, open(f'{out}/prefixes.json', 'w'))
json.dump([dict(id=x['id'], idx=x['idx'], prompt_ids=ids(x)) for x in items[50:70]], open(f'{out}/greedy.json', 'w'))
json.dump([dict(x, prompt_ids=ids(x)) for x in items], open(f'{out}/math.json', 'w'))
print('prefix totals', sorted(p['total'] for p in pre)[:3], '...', sorted(p['total'] for p in pre)[-3:], 'K flushes (min) short/long:',
      min(p['total'] // 128 for p in pre[:25]), min(p['total'] // 128 for p in pre[25:]))
