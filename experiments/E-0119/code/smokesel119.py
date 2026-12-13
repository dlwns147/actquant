"""E-0119 smoke-only prefix (plumbing; not a pilot unit): first E-0115 PK_pt MATH-train trace with n_gen >= 8705, sel119 cut rule."""
import json, sys
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16')
items = {x['id']: x for x in json.load(open('/SSD/actquant_rloop/E-0115/items/calib113.json'))}
for l in open('/SSD/actquant_rloop/E-0115/rows/PK_pt.jsonl'):
    r = json.loads(l)
    if r['id'] in items and r['n_gen'] >= 8705: break
x = items[r['id']]
ids = tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
g = r['gen_ids']; n = 8192
for m in range(8192, 7679, -1):
    if '\n' in tok.decode([g[m - 1]]): n = m; break
json.dump(dict(info={}, prefixes=[dict(key=f"SMOKE{r['id']}#k{r['k']}#n{n}", id=r['id'], n=n, P=len(ids), t=len(ids) + n, n_gen=r['n_gen'], prompt_ids=ids, gen_ids=g[:n + 513])]), open(sys.argv[1], 'w'))
print(r['id'], n, len(ids))
