"""Sanity 1: every official scorer on gold outputs (20 items per task), plus a negative (empty-answer) and a truncation read (gold cut to its first half)."""
import json, sys
import tasks99 as T
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('/SSD/huggingface/Qwen/Qwen3-8B'); out = {}
import mathscore as M
def gold_text(t, x):
    g = x['gold']
    if t == 'math': return '<think>\nok\n</think>\n\n\\boxed{' + g + '}'
    if t == 'zebra': return '</think>\n' + json.dumps(dict(reasoning='x', solution={f'House {i + 1}': {c: r[j] for j, c in enumerate(g['header']) if j} for i, r in enumerate(g['rows'])}))
    if t == 'html_2k': return '```tsv\n' + g + '\n```'
    if t == 'path_2k': return g if '<Route>' in g else '<Route>\n' + g + '\n</Route>'
    if t in T.LP_TASKS: return g
    if t == 'lbv2': return f'The correct answer is ({g})'
    return ' ' + (g[0] if t == 'ru_qa2' else ' '.join(g))
for t in [x for x in T.TASKS if x != 'lcb']:
    its = T.load(t, '/SSD/huggingface/Qwen/Qwen3-8B', n_ruler=20)[:20]; res = {'gold': [], 'empty': [], 'half': []}
    for x in its:
        g = gold_text(t, x)
        for k, s in (('gold', g), ('empty', ''), ('half', g[:len(g) // 2])):
            if t == 'math':
                ids = tok(s, add_special_tokens=False).input_ids + ([tok.convert_tokens_to_ids('<|im_end|>')] if k == 'gold' else [])
                M.THINK_END, M.IM_END, M.EOT = 151668, 151645, 151643
                res[k].append(T.score(t, x, s, tok, ids or [0], 32768)['value'])
            else: res[k].append(T.score(t, x, s)['value'])
    out[t] = dict(n=len(its), **{k: sum(v) / len(v) for k, v in res.items()}, gold_below_1=[x['id'] for x, v in zip(its, res['gold']) if v < 1][:5])
    print(t, out[t], flush=True)
json.dump(out, open(f'{T.X}/E-0099/results/probes/gold_tests.json', 'w'), indent=1)
