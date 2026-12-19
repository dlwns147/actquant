"""E-0168 p2 known-answer test of the scorers: zebra (gold-built answer scores exact 1, a swapped cell scores 0, empty 0), ruler (common106.gold_text scores 1, '' scores 0), math (a row whose gen_ids carry the gold in \\boxed after </think> scores 1, a wrong one 0).
Runs on CPU in the engine env (E-0098 env.sh + E-0128 code125)."""
import json, sys
X = '/SSD/actquant_rloop/work/rloop/experiments'
sys.path.insert(0, X + '/E-0099/code'); import tasks99
z = json.load(open('/SSD/actquant_rloop/E-0168/items/smoke_zebra.json'))[0]; g = z['gold']; head = g['header']
sol = {f'House {i + 1}': {c: v for c, v in zip(head[1:], row[1:])} for i, row in enumerate(g['rows'])}
good = '</think>\n```json\n' + json.dumps(dict(reasoning='x', solution=sol)) + '\n```'
bad = json.loads(json.dumps(sol)); k0 = list(bad['House 1'])[0]; k1 = list(bad['House 2'])[0]; bad['House 1'][k0], bad['House 2'][k1] = bad['House 2'][k1], bad['House 1'][k0]
badt = '</think>\n```json\n' + json.dumps(dict(reasoning='x', solution=bad)) + '\n```'
out = dict(zebra_gold=tasks99.zebra_score(good.split('</think>')[-1], g), zebra_swapped=tasks99.zebra_score(badt.split('</think>')[-1], g), zebra_empty=tasks99.zebra_score('', g))
sys.path.insert(0, X + '/E-0106/code'); import common106 as C
for cell in ('ru_vt@8k', 'ru_mk3@8k'):
    xs = json.load(open(C.item_file(cell))); x = xs[0]
    out['ruler_' + cell] = dict(gold=C.score(cell, x, C.gold_text(cell, x)), empty=C.score(cell, x, ''))
sys.path[:0] = [X + '/E-0087/code', X + '/E-0074/code', X + '/E-0068/code']
import finalize87 as F
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16')
m = json.load(open('/SSD/actquant_rloop/E-0168/items/smoke_math.json'))[0]
mk = lambda ans: dict(model='hybrid', bench='math', gold=m['gold'], hit_cap=False, gen_ids=tok('think about it</think>\n\nThe answer is \\boxed{' + ans + '}<|im_end|>', add_special_tokens=False).input_ids)
out['math_gold_gold'] = m['gold']; out['math_right'] = F.score(mk(str(m['gold'])), 16384, tok)['correct']; out['math_wrong'] = F.score(mk('987654'), 16384, tok)['correct']
print(json.dumps(out, default=str, indent=1))
