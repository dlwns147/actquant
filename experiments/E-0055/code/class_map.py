"""E-0053 item (2) in SEMANTIC class space + item (4) check (CPU only).
HELMET ICL maps the true class ids to a per-item random permutation of label integers (data.py load_icl:
random.seed(local_seed); random.shuffle(range(num_labels)), local_seed = (sha256(question)+42) % 2**31). So a label STRING
is a different class in every item; pile-up of a prior shift must be counted in class space. This script rebuilds the 200
HELMET-200 items per task (as pred_helmet), inverts each item's permutation, and maps every stored prediction (R17 map0,
fp16 / finals_7 / finals_13 / s0le_3 / s0le_6) to its semantic class. It also checks item (4): every demo comes from the
train split and no verdict question text appears in its own or any demo context.
    cd /SSD/actquant_rloop/work/search_tf5 && python3 -u <this>"""
import collections, hashlib, json, os, random, sys
from types import SimpleNamespace
sys.path.insert(0, os.getcwd())
import utils.helmet as UH
UH.HELMET_DIR = '/SSD/actquant_rloop/E-0053/HELMET'
import datasets
from transformers import AutoTokenizer
E = '/SSD/actquant_rloop/work/rloop/experiments/E-0053'; D = '/SSD/actquant_rloop/E-0053'
tok = AutoTokenizer.from_pretrained('/SSD/huggingface/Qwen/Qwen3-8B', use_fast=True)
L = 16384; TASKS = ['icl_trec_coarse', 'icl_trec_fine', 'icl_banking77', 'icl_clinic150']
NUM = {'icl_trec_coarse': 6, 'icl_trec_fine': 50, 'icl_banking77': 77, 'icl_clinic150': 151}
ARMS = ['fp16', 'finals_7', 'finals_13', 's0le_3', 's0le_6']
r17 = {}
for a in ARMS:
    for l in open(f'{D}/rename/Qwen3-8B_{a}.jsonl'):
        r = json.loads(l)
        for q in r['recs']:
            m0 = [x for x in q['maps'] if x['k'] == 0][0]; r17[(a, r['task'], q['h'])] = m0
hdata, mm = UH.load_helmet(UH.HELMET_DIR); lk = UH.LENGTH_KEY[L]
out = {}; rows = []
for task in TASKS:
    cat, shots, stop_nl, n_default, metric = UH.TASKS[task]; c = mm[task][lk]; name = task + c.get('name_postfix', ''); gen = int(c['generation_max_length'])
    args = SimpleNamespace(max_test_samples=200, shots=shots, seed=42)
    tf = os.path.join(UH.HELMET_DIR, c['test_files']) if c.get('test_files') else None; df = os.path.join(UH.HELMET_DIR, c['demo_files']) if c.get('demo_files') else None
    random.seed(42); _map = datasets.Dataset.map
    datasets.Dataset.map = lambda self, *x, **kw: _map(self, *x, **{k: v for k, v in kw.items() if k != 'num_proc'})
    try: data = hdata.load_data(args, name, tf, df)
    finally: datasets.Dataset.map = _map
    items = data['data']
    if len(items) > 200:
        b = len(items) // 200; s_ = [j * b + j % b for j in range(200)]; items = items.select(s_) if hasattr(items, 'select') else [items[j] for j in s_]
    items = list(items)
    qs = {it['question'].strip() for it in items}
    leak_own = leak_any = 0; seen = set(); n_ok = 0
    for i, it in enumerate(items):
        enc = UH._tokenize(it, data, tok, L, gen); h = hashlib.sha256(enc.input_ids.cpu().numpy().tobytes()).hexdigest()
        if h in seen: continue
        seen.add(h)
        ls = (int(hashlib.sha256(it['question'].encode('utf-8')).hexdigest(), 16) + 42) % 2**31
        perm = list(range(NUM[task])); random.seed(ls); random.shuffle(perm)       # perm[class] = label int
        inv = {str(v): k for k, v in enumerate(perm)}
        ctx = it['context']
        leak_own += int(it['question'].strip() in ctx)
        lines = {x.split('\nlabel:')[0].strip() for x in ctx.split('\n\n')}
        leak_any += len(lines & qs) > 0
        rec = dict(task=task, i=i, h=h, gold_label=it['answer'], gold_class=inv.get(it['answer']))
        for a in ARMS:
            m0 = r17.get((a, task, h))
            if m0 is None: continue
            rec[a] = dict(pred_label=m0['pred'], pred_class=inv.get(m0['pred']), ok=m0['ok'], gold_check=(m0['gold'] == it['answer']))
        n_ok += all(rec[a]['gold_check'] for a in ARMS if a in rec)
        rows.append(rec)
    out[task] = dict(n_unique=len(seen), gold_label_matches_r17=n_ok, question_in_own_demos=leak_own, any_verdict_question_in_demos=leak_any)
    print(task, out[task], flush=True)
with open(f'{E}/results/class_map.jsonl', 'w') as f:
    for r in rows: f.write(json.dumps(r) + '\n')
# ---- class-space pile-up of discordant predictions
BUD = {'5.155': ('finals_7', 's0le_3'), '5.762': ('finals_13', 's0le_6')}
def pile(xs):
    c = collections.Counter(xs); n = sum(c.values()); t = c.most_common()
    return dict(n=n, n_classes=len(c), top1=t[0][1] / n if n else None, top2=sum(v for _, v in t[:2]) / n if n else None, top=t[:4])
res = {'items': out, 'cells': {}}
for task in TASKS:
    R = [r for r in rows if r['task'] == task and all(a in r for a in ARMS)]
    res['cells'][f'{task}|all'] = {'gold_class': pile([r['gold_class'] for r in R]),
                                   **{f'pred_class_{a}': pile([r[a]['pred_class'] for r in R]) for a in ARMS},
                                   **{f'wrong_pred_class_{a}': pile([r[a]['pred_class'] for r in R if r[a]['ok'] < 1]) for a in ARMS}}
    for bud, (k, s) in BUD.items():
        for x, y in ((k, 'fp16'), (k, s), (s, 'fp16')):
            xo = [r for r in R if r[x]['ok'] == 1 and r[y]['ok'] < 1]; yo = [r for r in R if r[y]['ok'] == 1 and r[x]['ok'] < 1]
            res['cells'][f'{task}|{bud}|{x}-{y}'] = dict(
                x_only=len(xo), y_only=len(yo),
                y_wrong_class_on_x_only=pile([r[y]['pred_class'] for r in xo]), x_wrong_class_on_y_only=pile([r[x]['pred_class'] for r in yo]),
                gold_class_on_x_only=pile([r['gold_class'] for r in xo]))
json.dump(res, open(f'{E}/results/class_space.json', 'w'), indent=1)
print('done')
