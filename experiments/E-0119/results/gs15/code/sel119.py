"""E-0119 eligibility count + pilot prefixes (rule fixed before any probe).
Traces: gen/A0_s*_pm.jsonl (run111b copy, arm A0 = W4 + bf16 KV + fp32 state, no codec; seeds 119000 + idx, k 0, cap 16,384; held119 items).
Eligible prefix = one per item: A0 trace with n_gen >= 8192 + LAG + 1 (8K history + LAG identical continuation tokens + 1).
Also counted: n_gen > 8192 (the literal '> 8K'), capped vs finished, by level.
Cut n: the last n in [7680, 8192] whose token gen[n - 1] decodes to text containing a newline; none -> n = 8192.
Pilot = the first 32 eligible items in sha256(id) order.
usage: python sel119.py <gen dir> <out json> [LAG=512] [NPILOT=32]"""
import collections, glob, hashlib, json, sys
from transformers import AutoTokenizer
gd, out = sys.argv[1:3]; LAG = int(sys.argv[3]) if len(sys.argv) > 3 else 512; NP = int(sys.argv[4]) if len(sys.argv) > 4 else 32
tok = AutoTokenizer.from_pretrained('/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16')
items = {x['id']: x for x in json.load(open('/SSD/actquant_rloop/E-0119/items/held119.json'))}
rows = {}
for fn in sorted(glob.glob(f'{gd}/A0_*_pm.jsonl')):
    for l in open(fn):
        r = json.loads(l); rows.setdefault(r['id'], r)
el = [r for r in rows.values() if r['n_gen'] >= 8192 + LAG + 1]
cnt = lambda L, f: dict(sorted(collections.Counter(f(x) for x in L).items()))
info = dict(rule=__doc__.split('usage:')[0], items=len(items), traces=len(rows), missing=len(set(items) - set(rows)),
            gt8192=sum(r['n_gen'] > 8192 for r in rows.values()), eligible=len(el), eligible_capped=sum(r['hit_cap'] for r in el),
            eligible_by_level=cnt(el, lambda r: r['level']), traces_by_level=cnt(rows.values(), lambda r: r['level']),
            gt8192_by_level=cnt([r for r in rows.values() if r['n_gen'] > 8192], lambda r: r['level']),
            hit_cap=sum(r['hit_cap'] for r in rows.values()), mean_n_gen=sum(r['n_gen'] for r in rows.values()) / max(len(rows), 1))
el.sort(key=lambda r: hashlib.sha256(r['id'].encode()).hexdigest())
pre = []
for r in el[:NP]:
    x = items[r['id']]
    ids = tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True),
              add_special_tokens=False).input_ids
    assert len(ids) == r['prompt_len'], (len(ids), r['prompt_len'])
    g = r['gen_ids']; n = 8192
    for m in range(8192, 7679, -1):
        if '\n' in tok.decode([g[m - 1]]): n = m; break
    pre.append(dict(key=f"{r['id']}#k{r['k']}#n{n}", id=r['id'], level=r['level'], n=n, P=len(ids), t=len(ids) + n, n_gen=r['n_gen'], hit_cap=r['hit_cap'],
                    prompt_ids=ids, gen_ids=g[:n + LAG + 1]))
json.dump(dict(info=info, prefixes=pre), open(out, 'w'))
print(json.dumps({k: v for k, v in info.items() if k != 'rule'}), len(pre), 'pilot prefixes')
