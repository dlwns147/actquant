"""E-0184 non-benchmark confirmation (p0 branch on fresh prompts, no history): E-0182 batch-a prompts (DeepScaleR math, benchmark-excluded,
plus programmatic JSON-answer struct prompts). Rows per prompt, all free full-cap (n_end 16384), t_b = 1 (actions right after the first sampled token),
one common seed per prompt (common random numbers across arms):
 Q side: R0 (deployed DB7), RJ = stopq@J, Rall = stopq on all GDN layers     F side: H0 (exact), HJ = reencode@J, Hall = reencode all
usage (in the container): mknb184.py MATH.json STRUCT.json OUTDIR --J 11,12,14 [--rows 250] [--tag nb]"""
import json, argparse, os, hashlib
from transformers import AutoTokenizer
p = argparse.ArgumentParser(); p.add_argument('math'); p.add_argument('struct'); p.add_argument('outdir'); p.add_argument('--J', required=True)
p.add_argument('--rows', type=int, default=250); p.add_argument('--tag', default='nb'); p.add_argument('--NL', type=int, default=24)
a = p.parse_args(); os.makedirs(a.outdir, exist_ok=True)
tok = AutoTokenizer.from_pretrained('/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16')
items = json.load(open(a.math)) + json.load(open(a.struct)); J = a.J; ALL = ','.join(map(str, range(a.NL)))
arms = [('R0', 'Q', []), ('RJ', 'Q', [f'stopq@{J}']), ('Rall', 'Q', [f'stopq@{ALL}']), ('H0', 'F', []), ('HJ', 'F', [f'reencode@{J}']), ('Hall', 'F', [f'reencode@{ALL}'])]
groups = []
for i, x in enumerate(items):
    ids = tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
    g = f"n{i:03d}"; meta = dict(hid=g, item=x['id'], kind=x['kind'] if 'kind' in x else 'struct', point=0)
    groups.append([dict(rid=f'{g}_{an}s0', group=g, prompt_ids=ids, hist=[], kind=k, t_b=1, actions=acts, after='free', seed=184900 + i, n_end=16384, klref=None,
                        meta=dict(meta, arm=an, row='free', k=0, full=True, stratum='FH' if k == 'F' else 'NB', task=meta['kind'])) for an, k, acts in arms])
jobs, cur = [], []
for gr in groups:
    if sum(map(len, cur)) + len(gr) > a.rows: jobs.append(cur); cur = []
    cur.append(gr)
if cur: jobs.append(cur)
man = []
for i, job in enumerate(jobs):
    rows = [r for gr in job for r in gr]; fn = f'{a.outdir}/{a.tag}_{i:02d}.json'; json.dump(dict(rows=rows), open(fn, 'w'))
    man.append(dict(job=f'{a.tag}_{i:02d}', rows=len(rows), groups=len(job), sha256=hashlib.sha256(open(fn, 'rb').read()).hexdigest()))
json.dump(dict(J=J, items=len(items), jobs=man), open(f'{a.outdir}/{a.tag}_manifest.json', 'w'), indent=1); print(man)
