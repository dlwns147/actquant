"""E-0172 p1: draw 512 teacher-trace prompts from DeepScaleR-Preview (non-benchmark). System python3 (pyarrow), run in aqrl_main.
Exclusions: 8-gram overlap > 20 % (or exact normalized match) with MATH train+test, MATH-500, AIME-2024, every `user` text in E-0132/items, E-0162..E-0168 item files, cal76 / c24 (E-0155) prompts."""
import json, glob, re, random, hashlib, sys, os
import pyarrow as pa, pyarrow.ipc as ipc
OUT = '/SSD/actquant_rloop/E-0172/p1cal'; os.makedirs(OUT, exist_ok=True)
norm = lambda s: re.sub(r'\s+', ' ', re.sub(r'[^a-z0-9]+', ' ', s.lower())).strip()
def grams(s, n=8):
    w = norm(s).split(); return {' '.join(w[i:i + n]) for i in range(max(0, len(w) - n + 1))}
def arrow(f):
    try: return ipc.open_stream(open(f, 'rb')).read_all()
    except Exception: return ipc.open_file(open(f, 'rb')).read_all()
bench = []
for f in glob.glob('/SSD/huggingface/datasets/EleutherAI___hendrycks_math/*/0.0.0/*/hendrycks_math-*.arrow') + glob.glob('/SSD/huggingface/datasets/HuggingFaceH4___math-500/default/0.0.0/*/*.arrow') + glob.glob('/SSD/huggingface/datasets/HuggingFaceH4___aime_2024/default/0.0.0/*/*.arrow'):
    t = arrow(f); col = 'problem' if 'problem' in t.column_names else t.column_names[0]
    bench += t.column(col).to_pylist()
nb0 = len(bench); srcs = {}
for f in glob.glob('/SSD/actquant_rloop/E-0132/items/*.json') + glob.glob('/SSD/actquant_rloop/E-0168/items/*.json') + glob.glob('/SSD/actquant_rloop/E-0155/data/*items*.json') + glob.glob('/SSD/actquant_rloop/E-0128/p76/*items*.json') + glob.glob('/SSD/actquant_rloop/E-016*/items/*.json') + glob.glob('/SSD/actquant_rloop/E-0162/*.json') + ['/SSD/actquant_rloop/E-0169/p2/prompts512.json', '/SSD/actquant_rloop/E-0169/p3/items_final/MATH_MANIFEST169.json', '/SSD/actquant_rloop/E-0169/p3/items_final/ZEBRA_MANIFEST169.json', '/SSD/actquant_rloop/E-0172/lock/MATH_MANIFEST172.json', '/SSD/actquant_rloop/E-0172/zebra/ZEBRA_MANIFEST172.json'] + glob.glob('/SSD/actquant_rloop/E-0163/smoke/*.json') + glob.glob('/SSD/actquant_rloop/E-017*/items/*.json'):
    try: d = json.load(open(f))
    except Exception: continue
    if isinstance(d, dict): d = d.get('items') or list(d.values())
    n = 0
    for x in d if isinstance(d, list) else []:
        if isinstance(x, dict) and isinstance(x.get('user'), str): bench.append(x['user']); n += 1
    srcs[f] = n
G = set(); N = set()
for b in bench: G |= grams(b); N.add(norm(b))
d = json.load(open('/SSD/huggingface/datasets/agentica-org___DeepScaleR-Preview-Dataset/deepscaler.json'))
keep, drop = [], dict(overlap=0, exact=0, long=0, short=0)
for i, x in enumerate(d):
    p = x['problem']; g = grams(p)
    if norm(p) in N or any(norm(p) in n or n in norm(p) for n in ()): drop['exact'] += 1; continue
    if g and len(g & G) / len(g) > 0.2: drop['overlap'] += 1; continue
    if len(p) > 3000: drop['long'] += 1; continue
    if len(p) < 20: drop['short'] += 1; continue
    keep.append(i)
print('deepscaler', len(d), 'bench texts', len(bench), '(files)', nb0, 'item sources', len(srcs), 'kept', len(keep), drop)
prev = {x['src_row'] for x in json.load(open('/SSD/actquant_rloop/E-0169/p2/prompts512.json'))}; keep = [i for i in keep if i not in prev]; print('removed E-0169 prompts512 rows', len(prev))
random.Random(172).shuffle(keep)
pick = keep[:512]
items = [dict(id=f'ds172|{i}', idx=k, user=d[i]['problem'], src_row=i) for k, i in enumerate(pick)]
s = json.dumps(items, indent=0); open(f'{OUT}/prompts512_172.json', 'w').write(s)
print('prompts512 sha256', hashlib.sha256(s.encode()).hexdigest())
json.dump(dict(item_sources=srcs, n_bench_texts=len(bench), kept=len(keep), dropped=drop), open(f'{OUT}/pool_audit172.json', 'w'), indent=1)
