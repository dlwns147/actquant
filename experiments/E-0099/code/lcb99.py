"""LiveCodeBench pass@1 with the official testing_util.run_test, one subprocess per program (CPU sandbox job: no network, only code/ and data mounted).
  python3 lcb99.py gold <n> <out.json>   |   python3 lcb99.py score <rows.jsonl: {id, text}> <out.json>"""
import base64, io, json, os, pickle, subprocess, sys, zlib
D = os.environ.get('LCB_D', '/data'); U = f'{D}/livecodebench_code_data/lcb_runner/evaluation'
class NoGlobals(pickle.Unpickler):
    def find_class(self, m, n): raise pickle.UnpicklingError(f'global {m}.{n} refused')
def tests(r):
    pub = json.loads(r['public_test_cases']); pt = r['private_test_cases']
    try: priv = json.loads(pt)
    except Exception: priv = json.loads(NoGlobals(io.BytesIO(zlib.decompress(base64.b64decode(pt)))).load())
    meta = json.loads(r['metadata']) if r['metadata'] else {}
    cases = pub + priv
    return dict(inputs=[c['input'] for c in cases], outputs=[c['output'] for c in cases], **({'fn_name': meta['func_name']} if meta.get('func_name') else {}))
RUN = f"""import sys, json; sys.path.insert(0, {U!r}); import testing_util as T
d = json.load(sys.stdin); out = sys.__stdout__
res = T.run_test(dict(input_output=d['io']), test=d['code'], timeout=6)
res = res[0] if isinstance(res, tuple) else res
out.write('\\n@@RES ' + json.dumps([r is True or str(r) == 'True' for r in res]) + ' ' + str(len(res)) + '\\n'); out.flush()"""
def run(code, io_):
    try: p = subprocess.run([sys.executable, '-c', RUN], input=json.dumps(dict(io=json.dumps(io_), code=code)), capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired: return dict(value=0.0, why='timeout')
    for l in p.stdout.splitlines():
        if l.startswith('@@RES '):
            res = json.loads(l[6:l.rindex(' ')]); ok = len(res) == len(io_['inputs']) and all(res)
            return dict(value=float(ok), n_tests=len(io_['inputs']), n_pass=sum(res))
    return dict(value=0.0, why=(p.stderr or p.stdout)[-300:])
def extract(text):
    """official extraction (last fenced block); thinking text before </think> is dropped first."""
    lines = text.split('</think>')[-1].split('\n'); k = [i for i, l in enumerate(lines) if '```' in l]
    return '\n'.join(lines[k[-2] + 1:k[-1]]) if len(k) >= 2 else ''
def gold_program(r, io_):
    """No reference solutions ship with the dataset: a lookup program that returns each test's expected output (tests harness + comparator only)."""
    if 'fn_name' in io_:
        tab = {json.dumps([json.loads(a) for a in i.split('\n')]): json.loads(o) for i, o in zip(io_['inputs'], io_['outputs'])}
        return f"import json\nclass Solution:\n    def {io_['fn_name']}(self, *a):\n        return json.loads({json.dumps(json.dumps(tab))})[json.dumps(list(a))]\n"
    tab = {i.strip(): o for i, o in zip(io_['inputs'], io_['outputs'])}
    return f"import sys, json\nsys.stdout.write(json.loads({json.dumps(json.dumps(tab))})[sys.stdin.read().strip()])\n"
if __name__ == '__main__':
    vs = [int(v) for v in os.environ.get('LCB_V', '6,5').split(',')]
    rows = {r['question_id']: r for v in vs for r in map(json.loads, open(f'{D}/livecodebench_data/test{v}.jsonl'))}
    mode, arg, outf = sys.argv[1:4]; res = []
    if mode == 'gold':
        kinds = {}
        for q in sorted(rows): kinds.setdefault(bool(json.loads(rows[q]['metadata'] or '{}').get('func_name')), []).append(q)
        for q in [q for v in kinds.values() for q in v[:int(arg) // len(kinds)]]:
            io_ = tests(rows[q]); code = gold_program(rows[q], io_)
            res.append(dict(id=f'lcb|{q}', kind='fn' if 'fn_name' in io_ else 'stdin', **run(code, io_), neg=run('def f(): pass\n', io_)['value']))
    else:
        for x in map(json.loads, open(arg)):
            res.append(dict(id=x['id'], **run(extract(x['text']), tests(rows[x['id'].split('|', 1)[1]]))))
    json.dump(res, open(outf, 'w'), indent=1); print('n', len(res), 'mean', sum(r['value'] for r in res) / len(res))
