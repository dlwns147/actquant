"""E-0099 exec_1: items, official prompts and official per-item scorers for the 10 screen tasks. Container paths: data = /SSD/actquant_rloop/E-0099/data,
RULER = search_tf5/utils/ruler_utils, MATH scorer = E-0074 mathscore (as E-0087). value = the official per-item score in [0,1]; a truncated output is passed to the
official code unchanged (nothing is zeroed here except where the official code itself returns nothing)."""
import base64, contextlib, hashlib, io, json, os, pickle, random, re, sys, zlib
D = '/SSD/actquant_rloop/E-0099/data'; X = '/SSD/actquant_rloop/work/rloop/experiments'; RU = '/SSD/actquant_rloop/work/search_tf5/utils/ruler_utils'
SEED = 99099
sys.path[:0] = [f'{D}/longproc_data/repo', RU, f'{X}/E-0074/code']
SUF = '\nPlease reason step by step, and put your final answer within \\boxed{}.'
LCB_SYS = 'You are an expert Python programmer. You will be given a question (problem specification) and will generate a correct Python program that matches the specification and passes all tests.'
LP_TASKS = {'html_2k': ('html_to_tsv_2k', 3072), 'countdown_8k': ('countdown_8k', 9216), 'travel_8k': ('travel_planning_8k', 9216), 'path_2k': ('path_traversal_2k', 3072)}
RULER_TASKS = {'ru_mk3': ('niah_utils', 'niah_multikey_3', 'niah_multikey_3'), 'ru_vt': ('vt_utils', 'get_vt_dataset', 'vt'), 'ru_cwe': ('cwe_utils', 'get_cw_dataset', 'cwe'), 'ru_qa2': ('qa_utils', 'get_hotpotqa', 'qa_hotpot')}
LONG_OUT = ['math', 'lcb', 'zebra', 'countdown_8k', 'travel_8k', 'path_2k']; LONG_IN = ['html_2k', 'lbv2', *RULER_TASKS]
TASKS = LONG_OUT + LONG_IN
h = lambda s: hashlib.sha256(s.encode()).hexdigest()[:16]
def msg(u, think, system=None, prefix=''):
    return dict(messages=([dict(role='system', content=system)] if system else []) + [dict(role='user', content=u)], think=think, prefix=prefix)
def template(tok, x):
    return tok.apply_chat_template(x['messages'], tokenize=False, add_generation_prompt=True, enable_thinking=x['think']) + x['prefix']


def ruler_cap(y):
    import yaml
    class L(yaml.SafeLoader): pass
    L.add_constructor('!function', lambda l, n: n.value)
    d = yaml.load(open(f'{RU}/{y}.yaml'), L)
    while 'generation_kwargs' not in d: d = yaml.load(open(f'{RU}/{d["include"]}'), L)
    return int(d['generation_kwargs']['max_gen_toks'])


def load(task, model_path=None, n_ruler=300):
    """-> list of items: id, doc (source-document id), messages/think/prefix, gold, cap (None = thinking, set by the manifest), meta."""
    out = []
    if task == 'math':
        import pyarrow.parquet as pq, mathitems as I, mathscore as M
        i = 0
        for s in I.SUBJ:
            for r in pq.read_table(f'{D}/math_data/{s}/test-00000-of-00001.parquet').to_pylist():
                g = M.last_boxed(r['solution'])
                if r['level'] in ('Level 3', 'Level 4', 'Level 5') and g is not None:
                    out.append(dict(id=f'math|{i}', doc=f'math|{i}', gold=g, problem=r['problem'], meta=dict(level=r['level'], subject=s), **msg(r['problem'] + SUF, True)))
                i += 1
    elif task == 'lcb':
        for l in (l for v in (6, 5) for l in open(f'{D}/livecodebench_data/test{v}.jsonl')):
            r = json.loads(l)
            q = f"### Question:\n{r['question_content']}\n\n"
            if r['starter_code']:
                q += f"### Format: You will use the following starter code to write the solution to the problem and enclose your code within delimiters.\n```python\n{r['starter_code']}\n```\n\n"
            else:
                q += ('### Format: Read the inputs from stdin solve the problem and write the answer to stdout (do not directly test on the sample inputs). Enclose your code within delimiters as follows. '
                      'Ensure that when the python program runs, it reads the inputs, runs the algorithm and writes output to STDOUT.\n```python\n# YOUR CODE HERE\n```\n\n')
            q += '### Answer: (use the provided format with backticks)\n\n'
            out.append(dict(id=f'lcb|{r["question_id"]}', doc=f'lcb|{r.get("contest_id")}', gold=r['question_id'], meta=dict(difficulty=r.get('difficulty'), platform=r.get('platform'), date=r.get('contest_date')), **msg(q, True, LCB_SYS)))
    elif task == 'zebra':
        import pyarrow.parquet as pq
        tpl = open(f'{D}/zeroeval_code_data/src/templates/ZEBRA_GRID.py').read().split('ZEBRA_GRID = """', 1)[1].rsplit('"""', 1)[0]
        for r in pq.read_table(f'{D}/zebralogic_wildeval_data/grid_mode/test-00000-of-00001.parquet').to_pylist():
            n, m = map(int, r['size'].split('*'))
            if n not in (4, 5, 6) or m not in (4, 5, 6): continue
            head = r['solution']['header']; rows = r['solution']['rows']
            jt = json.dumps(dict(reasoning='___', solution={f'House {i + 1}': {c: '___' for c in head[1:]} for i in range(n)}), indent=4)
            out.append(dict(id=f'zebra|{r["id"]}', doc=f'zebra|{r["id"]}', gold=dict(header=head, rows=rows), meta=dict(size=r['size']), **msg(tpl.replace('{puzzle}', r['puzzle']).replace('{json_template}', jt), True)))
    elif task in LP_TASKS:
        from longproc.longproc_data import load_longproc_data
        name, cap = LP_TASKS[task]
        with contextlib.redirect_stdout(io.StringIO()): data, _ = load_longproc_data(name, f'{D}/longproc_data/repo/data')
        for j, d in enumerate(data):
            it = d['item']; tid = it.get('task_id', j)
            doc = f'html|{it["website_id"]}' if task == 'html_2k' else f'{task}|{h(d["input_prompt"])}'
            keep = {k: it[k] for k in ('nums', 'target', 'ground_truth_cities', 'ground_truth_durations', 'constraints') if k in it}
            out.append(dict(id=f'{task}|{tid}', doc=doc, gold=d['reference_output'], item=json.loads(json.dumps(it, default=str)) if task == 'travel_8k' else keep, src_index=j, cap=cap, meta={}, **msg(d['input_prompt'], False)))
    elif task == 'lbv2':
        tpl = open(f'{D}/longbench_v2_code_data/prompts/0shot_cot.txt', encoding='utf-8').read()
        for r in json.load(open(f'{D}/longbench_v2_data/data.json')):
            out.append(dict(id=f'lbv2|{r["_id"]}', doc=f'lbv2|{h(r["context"])}', gold=r['answer'], q={k: r[k].strip() for k in ('question', 'choice_A', 'choice_B', 'choice_C', 'choice_D')}, cap=1024,
                            meta=dict(domain=r['domain'], difficulty=r['difficulty'], length=r['length']), chars=len(r['context']), **msg(lb_fill(tpl, r).replace('$DOC$', r['context'].strip()), False)))
    else:
        import importlib
        ruler_common(); mod, fn, y = RULER_TASKS[task]; M = importlib.import_module(mod)
        if mod == 'qa_utils': M.CACHE_DIR = RU
        random.seed(SEED)
        import numpy as np; np.random.seed(SEED)
        if mod == 'cwe_utils': M.RNG.seed(SEED)
        ds = getattr(M, fn)(model=model_path, max_seq_lengths=[32768], num_samples=n_ruler)['test']
        for j, d in enumerate(ds):
            out.append(dict(id=f'{task}|32k|s{SEED}|{j}', doc=f'{task}|{h(d["input"])}', gold=list(d['outputs']), cap=ruler_cap(y), meta=dict(max_length=d['max_length']), **msg(d['input'], False, prefix=d['gen_prefix'])))
    return out


def ruler_common():
    """RULER's common_utils does `from data import get_tokenizer`; the HELMET repo's data.py (same module name, loaded by helmet99) shadowed it (exec_2: ImportError, 96 rows).
    Import common_utils once with search_tf5/utils/data.py bound to `data`, then restore whatever `data` was."""
    if 'common_utils' in sys.modules and hasattr(sys.modules['common_utils'], 'get_tokenizer'): return sys.modules['common_utils']
    import importlib.util
    spec = importlib.util.spec_from_file_location('data', os.path.dirname(RU) + '/data.py'); mod = importlib.util.module_from_spec(spec)
    saved = sys.modules.get('data'); sys.modules['data'] = mod
    try:
        spec.loader.exec_module(mod); import common_utils
    finally:
        if saved is not None: sys.modules['data'] = saved
        else: sys.modules.pop('data', None)
    return common_utils


def lb_fill(tpl, r):
    for a, b in (('$Q$', 'question'), ('$C_A$', 'choice_A'), ('$C_B$', 'choice_B'), ('$C_C$', 'choice_C'), ('$C_D$', 'choice_D')): tpl = tpl.replace(a, r[b].strip())
    return tpl


def lb_answer_prompt(x, cot):
    """official second call (document omitted by the template)."""
    return dict(msg(lb_fill(open(f'{D}/longbench_v2_code_data/prompts/0shot_cot_ans.txt', encoding='utf-8').read(), x['q']).replace('$COT$', cot.strip()), False), cap=128)


def lb_extract(r):
    r = r.replace('*', '')
    m = re.search(r'The correct answer is \(([A-D])\)', r) or re.search(r'The correct answer is ([A-D])', r)
    return m.group(1) if m else None


def last_json(s):
    stack, start, last = [], None, None
    for i, c in enumerate(s):
        if c == '{':
            stack.append(i); start = i if start is None else start
        elif c == '}' and stack:
            stack.pop()
            if not stack: last, start = s[start:i + 1], None
    if last:
        try: return json.loads(last.replace('\n', ''))
        except json.JSONDecodeError: return None
    return None


def zebra_score(text, gold):
    head, rows = gold['header'], gold['rows']; p = last_json(text); p = p.get('solution') if isinstance(p, dict) else None
    tot = len(rows) * (len(head) - 1); ok = 0
    for i, r in enumerate(rows):
        row = (p or {}).get(f'House {i + 1}') if isinstance(p, dict) else None
        for j in range(1, len(head)):
            v = row.get(head[j]) if isinstance(row, dict) else None
            ok += v is not None and str(v).lower().strip() == r[j].lower().strip()
    return dict(value=float(ok == tot), cell_acc=ok / tot, parsed=p is not None)


def score(task, x, text, tok=None, ids=None, cap=None):
    """text = generated text (LongBench v2: the ANSWER call's text; thinking tasks: full text incl. </think>). lcb is scored by lcb99.py."""
    tail = text.split('</think>')[-1]
    if task == 'math':
        import mathscore as M
        s = M.score_ids(ids, x['gold'], cap, lambda t: tok.decode(t, skip_special_tokens=False))
        return dict(value=float(s['correct']), ftype=s['ftype'])
    if task == 'zebra': return zebra_score(tail, x['gold'])
    if task in LP_TASKS:
        import longproc.longproc_data as L
        fn = dict(html_2k=L.eval_html_to_tsv, countdown_8k=L.eval_countdown, travel_8k=L.eval_travel_planning, path_2k=L.eval_path_traversal)[task]
        with contextlib.redirect_stdout(io.StringIO()): m, info = fn(text, dict(reference_output=x['gold'], item=dict(x['item'], reference_output=x['gold'])))
        return dict(value=float(m['f1' if task == 'html_2k' else 'accuracy']), **{k: float(v) for k, v in m.items()})
    if task == 'lbv2':
        a = lb_extract(text); return dict(value=float(a == x['gold']), pred=a)
    C = ruler_common()
    f = C.process_results_part if task == 'ru_qa2' else C.process_results
    doc = dict(outputs=x['gold'], max_length=x['meta']['max_length'])
    return dict(value=float(f(doc, [text])[str(doc['max_length'])]))
