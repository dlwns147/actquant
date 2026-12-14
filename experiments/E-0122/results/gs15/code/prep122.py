"""E-0122 p1: prompt pool from DeepScaleR-Preview-Dataset (a math TRAIN-set mix, no test split), minus any problem whose normalised text equals a MATH
(train or test) problem, so the MATH-train dev items of E-0118 and the MATH test never appear.  Locked order = sha256(problem) ; idx = 400000 + position.
user = problem + the same boxed instruction as the E-0118 MATH prompts.  Runs inside aqrl_main (pyarrow).
  python prep122.py <deepscaler.json> <hendrycks_math dir> <out.json> <n>"""
import glob, hashlib, json, re, sys
import pyarrow as pa
src, hm, out, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
norm = lambda s: re.sub(r'\s+', ' ', s).strip().lower()
bad = set()
for fn in glob.glob(hm + '/*/*/*/*.arrow'):
    try: t = pa.ipc.open_stream(open(fn, 'rb')).read_all()
    except Exception: t = pa.ipc.open_file(open(fn, 'rb')).read_all()
    bad |= {norm(x) for x in t.column('problem').to_pylist()}
D = json.load(open(src)); seen = set(); R = []
for x in D:
    k = norm(x['problem'])
    if k in bad or k in seen or not x['answer']: continue
    seen.add(k); R.append(x)
R.sort(key=lambda x: hashlib.sha256(x['problem'].encode()).hexdigest())
items = [dict(id=f'dsr|{i}', bench='math', idx=400000 + i, user=x['problem'] + '\n\nPlease reason step by step, and put your final answer within \\boxed{}.', gold=x['answer'], level='dsr', subject='dsr') for i, x in enumerate(R[:n])]
json.dump(items, open(out, 'w'))
print(json.dumps(dict(source=len(D), unique_after_filter=len(R), math_problems=len(bad), written=len(items))))
