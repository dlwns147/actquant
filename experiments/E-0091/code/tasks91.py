"""E-0091 items and official scorers.
short tier : vt (RULER variable tracking, E-0085 tasks85.vt verbatim, via import), mk3 (RULER multi-key NIAH, E-0083 tasks83.mk3
             copied verbatim below: tasks83 imports common59 / wonderwords at module level), BABILong qa1-qa3 (official
             RMT-team/babilong 16k / 32k files, official prompts.py DEFAULT_TEMPLATE + instruction / examples / post_prompt,
             chat template, official max_new_tokens 20, official metrics.compare_answers).
LongProc   : html_to_tsv (official GitHub release loader + eval_html_to_tsv = row-level F1; HELMET longproc_addon generation
             caps 1024 / 3072 / 10240 for 0.5k / 2k / 8k). Position read: recall of the first / second half of the gold rows,
             with the official TSV parser and normalisation.
Every prompt: chat template, enable_thinking=False; RULER tasks add E-0083's assistant prefix."""
import random, sys
sys.path.insert(0, '/SSD/actquant_rloop/work/rloop/experiments/E-0085/code')
import tasks85 as T85
LP = '/SSD/huggingface/datasets/E-0091/LongProc_repo'; BL = '/SSD/huggingface/datasets/E-0091'
sys.path.insert(0, LP); sys.path.insert(0, BL + '/babilong_repo')
SEED = 91091
CAPS = dict(vt=60, mk3=100, qa1=20, qa2=20, qa3=20, **{'html_0.5k': 1024, 'html_2k': 3072, 'html_8k': 10240})
TIER = dict(vt='short', mk3='short', qa1='short', qa2='short', qa3='short', **{'html_0.5k': 'medium', 'html_2k': 'long', 'html_8k': 'xlong'})
ntok, uid, fit = T85.ntok, T85.uid, T85.fit


def mk3(r, n):                                         # E-0083 tasks83.mk3, verbatim
    nd = "One of the special magic uuids for {k} is: {v}."
    s = [nd.format(k=uid(r), v=uid(r)) for _ in range(n)]
    k, v = uid(r), uid(r)
    s.insert(r.randrange(n), nd.format(k=k, v=v))
    u = ("A special magic uuid is hidden within the following text. Make sure to memorize it. I will quiz you about the uuid afterwards.\n"
         + "\n".join(s) + f"\nWhat is the special magic uuid for {k} mentioned in the provided text?")
    return u, f"The special magic uuid for {k} mentioned in the provided text is", [v], "\nWhat is the special magic"


def chat(tok, u, prefix=''):
    return tok.apply_chat_template([{'role': 'user', 'content': u}], tokenize=False, add_generation_prompt=True, enable_thinking=False) + prefix


def ruler(task, L, n, tok, seed):
    """E-0085 tasks85.build rule (fit to L incl. the cap reserve, shrink 0.5% until it fits), item i seeded Random(seed*1000+i)."""
    mk = dict(vt=T85.vt, mk3=mk3)[task]; size = fit(tok, mk, L, CAPS[task], max(60, L // 60)); its = []
    for i in range(n):
        r = random.Random(seed * 1000 + i); s = size
        while True:
            st = r.getstate(); a = mk(r, s)
            if ntok(tok, a[0]) + CAPS[task] <= L: break
            r.setstate(st); s = int(s * 0.995)
        its.append(dict(id=f'{task}|{L}|s{seed}|{i}', task=task, L=L, prompt=chat(tok, a[0], a[1]), gold=a[2]))
    return its


def babilong(task, L, n, tok, seed, pick=None):
    import json
    from babilong.prompts import DEFAULT_PROMPTS, DEFAULT_TEMPLATE, get_formatted_input
    d = json.load(open(f'{BL}/babilong/data/{task}/{L // 1024}k.json')); P = DEFAULT_PROMPTS[task]
    idx = pick if pick is not None else sorted(random.Random(seed).sample(range(len(d)), n))
    return [dict(id=f'{task}|{L // 1024}k|{j}', task=task, L=L, src_index=j, question=d[j]['question'], gold=[d[j]['target']],
                 prompt=chat(tok, get_formatted_input(d[j]['input'], d[j]['question'], P['examples'], P['instruction'], P['post_prompt'], template=DEFAULT_TEMPLATE)))
            for j in idx]


def longproc(tier):
    from longproc.longproc_data import load_longproc_data
    return load_longproc_data(f'html_to_tsv_{tier}', LP + '/data')


def html_halves(pred, ref):
    """Recall of the first / second half of the gold rows (official parser + normalisation; same row match as the recall)."""
    import contextlib, io
    from longproc.html_to_tsv_evaluator import _string_to_pd
    with contextlib.redirect_stdout(io.StringIO()):
        g = _string_to_pd(ref.strip().split('\n')); p = _string_to_pd(pred.strip().split('\n')) if pred else None
    n = len(g.index); h = (n + 1) // 2
    hit = [bool(p is not None and len(p.index) and p.shape[1] == g.shape[1] and (p.eq(g.iloc[i].values)).all(axis=1).any()) for i in range(n)]
    return dict(first=sum(hit[:h]) / max(h, 1), second=sum(hit[h:]) / max(n - h, 1) if n > h else None, n_rows=n)


def score(it, text, capped):
    """-> dict(value=<official metric in [0,1]>, extra signals). Capped runs score 0 (prereg)."""
    t = it['task']
    if t in ('vt', 'mk3'):
        v = sum(a.lower() in text.lower() for a in it['gold']) / len(it['gold']); ex = {}
    elif t.startswith('qa'):
        from babilong.metrics import compare_answers, TASK_LABELS
        v = float(compare_answers(it['gold'][0], text, it['question'], TASK_LABELS[t])); ex = {}
    else:
        import contextlib, io
        from longproc.longproc_data import eval_html_to_tsv
        with contextlib.redirect_stdout(io.StringIO()):
            m, info = eval_html_to_tsv(text, dict(reference_output=it['gold'][0]))
        v = float(m['f1']); ex = dict(precision=float(m['precision']), recall=float(m['recall']), extraction=m['extraction_rate'],
                                       halves=html_halves(info.get('parsed_output'), it['gold'][0]))
    raw = v
    if capped: v = 0.0
    return dict(value=v, raw=raw, **ex)
