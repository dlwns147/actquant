"""E-0029 (rloop iter 88, S7): archive census of json_kv wrong-record splices and early-correct cap hits (CPU only).
Prereg: rloop/experiments/E-0029/prereg.md (hash-locked). Reads only stored E-0022 artifacts; no model is loaded.
Run from the search dir inside the actquant image (cpu_job.sh):
    python3 -u tests/rloop/e0029_census.py --mode sanity --out <E-0029/results>   # known-answer test (5+5 synthetic, 5 controls)
    python3 -u tests/rloop/e0029_census.py --mode census --out <E-0029/results>   # full census over the 42 P1 files
Frozen definitions (fixed before outputs are read):
  prompt reconstruction = utils/helmet._tokenize with the HELMET templates (as e0013_score2.py), Qwen3-8B tokenizer;
     tokenization_verified = sha256(prompt ids) == panel prompt manifest == row input_sha256 AND decode(gen_ids) == stored output.
  truncated = the prompt was cut by _tokenize (context shortened); reported separately.
  visible records = full `"key": "value"` pairs in the rendered (possibly cut) context + `Key: k\\nCorresponding value: v` demos.
  target marker = answer[:8]; must occur exactly once in the rendered prompt, inside the target record (else ambiguous).
  predicted value p = first whitespace token of the HELMET-parsed output (parse_output(.., 'corresponding value:')), quotes/punct stripped.
  target_marker_found = p starts with the marker.
  terminal suffix = longest suffix s of p with 8 <= len(s) <= len(p)-8 that occurs in the rendered prompt; foreign_suffix_record_id
     = that record's id if s occurs exactly once and inside a non-target visible record; null otherwise (count>1 -> ambiguous).
  verified splice = tokenization_verified, not truncated, not ambiguous, marker found, foreign id not null.
  cap-hit cohort = rows with hit_max and score == 0; genuine cap = len(gen_ids) == max_new_tokens and last id not a stop id
     (eos 151645/151643, plus newline ids when the task stops on newline).
  boundaries (on the generated text): first newline = text before the first '\\n'; first sentence end = text through the first
     [.!?] followed by whitespace or end; first 32 tokens = decode(gen_ids[:32]) (n/a if <= 32 tokens were generated).
  correct_at_boundary = HELMET post_process(system_template + prefix) primary metric > 0; scorer_replay_matches = full-output
     replay equals the stored score and all stored metrics (|d| < 1e-6).
  verified early-correct = tokenization_verified, genuine cap, replay matches, correct at >= 1 boundary."""
import argparse, collections, copy, glob, hashlib, json, os, random, re, sys, time
from types import SimpleNamespace
sys.path.insert(0, os.getcwd())
ap = argparse.ArgumentParser(); ap.add_argument('--mode', choices=['sanity', 'census'], required=True); ap.add_argument('--out', required=True)
ap.add_argument('--tok', default='/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0029/configs/qwen3_8b_tokenizer')
ap.add_argument('--no_sweep', action='store_true')
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
E22 = '/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0022/results'
PANEL = E22 + '/panel/panel_items.jsonl'; MANIFEST = E22 + '/panel/prompt_sha256.json'; P1 = E22 + '/p1'
L = 16384; t0 = time.time()
import datasets, numpy as np
from transformers import AutoTokenizer
import utils.helmet as UH
tok = AutoTokenizer.from_pretrained(a.tok, use_fast=True)
hdata, mm = UH.load_helmet(UH.HELMET_DIR); lk = UH.LENGTH_KEY[L]
HU = hdata.calculate_metrics.__globals__          # HELMET utils namespace (normalize_answer, parse_output, ...)
TASKS = ['json_kv', 'kilt_nq', 'kilt_triviaqa', 'kilt_hotpotqa', 'icl_banking77', 'icl_clinic150']

def load(task, S):                                 # verbatim from e0013_score2.py
    cat, shots, stop_nl, n_default, metric = UH.TASKS[task]; c = mm[task][lk]; name = task + c.get('name_postfix', '')
    args = SimpleNamespace(max_test_samples=S, shots=shots, seed=42)
    tf = os.path.join(UH.HELMET_DIR, c['test_files']) if c.get('test_files') else None
    df = os.path.join(UH.HELMET_DIR, c['demo_files']) if c.get('demo_files') else None
    random.seed(42); _map = datasets.Dataset.map
    datasets.Dataset.map = lambda self, *x, **kw: _map(self, *x, **{k: v for k, v in kw.items() if k != 'num_proc'})
    try: data = hdata.load_data(args, name, tf, df)
    finally: datasets.Dataset.map = _map
    return data, name, int(c['generation_max_length']), stop_nl, metric
DATA = {t: load(t, 1) for t in TASKS}
EOS = [151645, 151643]
NL = sorted({tok.convert_tokens_to_ids(t) for t in ('\n', 'Ċ', 'ĊĊ', '<0x0A>')} - {None, tok.unk_token_id})
def stop_ids(task): return set(EOS + (NL if DATA[task][3] else []))
print(f'[e0029] setup {time.time() - t0:.0f}s; newline ids {NL}', flush=True)

# ------------------------------------------------------------------ prompts
def render(item, task):
    """utils/helmet._tokenize logic, also returning the (possibly cut) sample so the visible text is known."""
    data, name, gen, stop_nl, metric = DATA[task]
    def fmt(s): return tok([data['prompt_template'].format(**s)], return_tensors='pt')
    s = dict(item); enc = fmt(s); cut = False
    if enc.input_ids.size(1) > L - gen:
        n = enc.input_ids.size(1) - (L - gen); ctx = tok([s['context']], return_offsets_mapping=True)
        s['context'] = s['context'][:ctx['offset_mapping'][0][-n][0]]; enc = fmt(s); cut = True
    enc2 = UH._tokenize(dict(item), data, tok, L, gen)        # the frozen function itself, must agree
    assert enc2.input_ids.tolist() == enc.input_ids.tolist()
    return hashlib.sha256(enc.input_ids.numpy().tobytes()).hexdigest(), cut, data['prompt_template'].format(**s), s

REC_CTX = re.compile(r'"([^"\n]+)": "([^"\n]+)"'); REC_DEMO = re.compile(r'Key: (\S+)\nCorresponding value: (\S+)')
def records(prompt, s):
    """visible records with character spans in the rendered prompt; target = the context record whose key is the question."""
    out = []; base = prompt.find(s['context']); assert base >= 0
    for i, m in enumerate(REC_CTX.finditer(s['context'])):
        out.append(dict(id=f'ctx:{i}', key=m.group(1), value=m.group(2), span=(base + m.start(), base + m.end())))
    if s.get('demos'):
        bd = prompt.find(s['demos']); assert bd >= 0
        for j, m in enumerate(REC_DEMO.finditer(s['demos'])):
            out.append(dict(id=f'demo:{j}', key=m.group(1), value=m.group(2), span=(bd + m.start(), bd + m.end())))
    return out

def occ(hay, s):
    r, i = [], hay.find(s)
    while i >= 0: r.append(i); i = hay.find(s, i + 1)
    return r

def ident_match(recs, o, n):
    """audit fix (round 0): deduplicate occurrences by record identity (key, value). Returns (unique, rec, outside):
    unique = all occurrences lie in records of one identity (or there is a single occurrence); rec = a representative record
    (context record preferred) or None; outside = the single occurrence lies outside every visible record."""
    hits = []
    for i in o:
        h = [q for q in recs if q['span'][0] <= i and i + n <= q['span'][1]]
        hits.append(h[0] if h else None)
    if len(o) == 1: return True, hits[0], hits[0] is None
    if any(h is None for h in hits): return False, None, False
    ids = {(h['key'], h['value']) for h in hits}
    if len(ids) != 1: return False, None, False
    return True, sorted(hits, key=lambda h: (not h['id'].startswith('ctx:'), h['id']))[0], False

PANEL_ITEMS = {}
for x in open(PANEL):
    r = json.loads(x); PANEL_ITEMS[(r['task'], r['cluster'])] = r['item']
MAN = json.load(open(MANIFEST))
PINFO = {}
def pinfo(task, cl):
    k = (task, cl)
    if k not in PINFO:
        it = PANEL_ITEMS.get(k)
        if it is None: PINFO[k] = None
        else:
            h, cut, prompt, s = render(it, task)
            d = dict(sha=h, manifest_match=MAN.get(f'{task}|{cl}') == h, cut=cut, prompt=prompt, s=s, item=it)
            if task == 'json_kv':
                rec = records(prompt, s); tgt = [q for q in rec if q['id'].startswith('ctx:') and q['key'] == it['question']]
                d['records'] = rec; d['target'] = tgt[0]['id'] if len(tgt) == 1 else None
                mk = it['answer'][:8]; o = occ(prompt, mk); d['marker'] = mk
                tq = [q for q in rec if q['id'] == d['target']][0] if d['target'] is not None else None
                d['target_ident'] = (tq['key'], tq['value']) if tq else None
                u, h, _ = ident_match(rec, o, len(mk)) if o else (False, None, False)
                d['marker_unique'] = bool(u and h is not None and tq is not None and (h['key'], h['value']) == d['target_ident'])
                d['marker_occurrences'] = len(o)
            PINFO[k] = d
    return PINFO[k]

# ------------------------------------------------------------------ scorer
def score_text(task, item, text):
    data = DATA[task][0]; mets, others = data['post_process']({'output': data['system_template'].format(**item) + text}, item)
    return mets, others

def splice_row(r):
    pi = pinfo(r['task'], r['cluster']); out = dict(cfg=r['cfg'], task=r['task'], cluster=r['cluster'], score=r['score'])
    if pi is None:
        out.update(status='unreconstructable', tokenization_verified=False, target_marker_found=None, foreign_suffix_record_id=None); return out
    dec_ok = tok.decode(r['gen_ids'], skip_special_tokens=True) == r['output']
    tv = bool(pi['manifest_match'] and pi['sha'] == r['input_sha256'] and dec_ok)
    item = pi['item']; parsed = HU['parse_output'](DATA['json_kv'][0]['system_template'] + r['output'], 'corresponding value:') or ''
    toks = parsed.split(); p = toks[0].strip('"\',.;:{}[]()') if toks else ''
    mk = pi['marker']; found = p.startswith(mk)
    fid, amb_suffix, suffix, where, n_occ = None, False, None, None, 0
    for Ls in range(len(p) - 8, 7, -1):
        sfx = p[-Ls:]; o = occ(pi['prompt'], sfx)
        if not o: continue
        suffix = sfx; n_occ = len(o)
        u, h, outside = ident_match(pi['records'], o, len(sfx))
        if not u: amb_suffix = True; break
        if h is not None:
            where = h['id']
            if (h['key'], h['value']) != pi['target_ident']: fid = h['id']
        else: where = 'outside_records'
        break
    status = ('unreconstructable' if not tv else 'truncated' if pi['cut'] else
              'ambiguous' if (not pi['marker_unique'] or amb_suffix) else 'eligible')
    out.update(status=status, tokenization_verified=tv, prompt_sha_match=pi['sha'] == r['input_sha256'], manifest_match=pi['manifest_match'],
               output_decode_matches=dec_ok, truncated=pi['cut'], marker=mk, marker_unique=pi['marker_unique'], pred_value=p, answer=item['answer'],
               target_record_id=pi['target'], target_marker_found=found, terminal_suffix=suffix, suffix_location=where,
               suffix_ambiguous=amb_suffix, suffix_occurrences=n_occ, foreign_suffix_record_id=fid,
               verified_splice=bool(status == 'eligible' and found and fid is not None))
    return out

SENT = re.compile(r'[.!?](?=\s|$)')
def boundaries(r):
    t = r['output']; b = {}
    i = t.find('\n'); b['first_newline'] = t[:i] if i >= 0 else None
    m = SENT.search(t); b['first_sentence_end'] = t[:m.end()] if m else None
    b['first_32_tokens'] = tok.decode(r['gen_ids'][:32], skip_special_tokens=True) if len(r['gen_ids']) > 32 else None
    return b

def cap_row(r):
    pi = pinfo(r['task'], r['cluster']); out = dict(cfg=r['cfg'], task=r['task'], cluster=r['cluster'], score=r['score'], metric=r['metric'])
    if pi is None:
        out.update(status='unreconstructable', verified_early_correct=False); return out
    dec_ok = tok.decode(r['gen_ids'], skip_special_tokens=True) == r['output']
    tv = bool(pi['manifest_match'] and pi['sha'] == r['input_sha256'] and dec_ok)
    genuine = len(r['gen_ids']) == r['max_new_tokens'] and r['gen_ids'][-1] not in stop_ids(r['task'])
    mets, _ = score_text(r['task'], pi['item'], r['output'])
    rep = abs(float(mets[r['metric']]) - r['score']) < 1e-6 and all(abs(float(mets[k]) - v) < 1e-6 for k, v in r['metrics'].items())
    bd = {}
    for name, pre in boundaries(r).items():
        if pre is None: bd[name] = dict(boundary=name, applicable=False, correct_at_boundary=None); continue
        m2, o2 = score_text(r['task'], pi['item'], pre)
        bd[name] = dict(boundary=name, applicable=True, prefix=pre, correct_at_boundary=bool(float(m2[r['metric']]) > 0), parsed=o2.get('parsed_output'))
    anyc = any(v['correct_at_boundary'] for v in bd.values() if v['applicable'])
    status = 'unreconstructable' if not tv else 'stop_token_at_cap' if not genuine else 'replay_mismatch' if not rep else 'eligible'
    out.update(status=status, tokenization_verified=tv, genuine_cap=genuine, last_id=r['gen_ids'][-1], scorer_replay_matches=rep,
               replay_score=float(mets[r['metric']]), boundaries=list(bd.values()), any_boundary_correct=anyc,
               verified_early_correct=bool(status == 'eligible' and anyc))
    return out

def group_of(cfg): return 'knapsack' if cfg.startswith('knap') else 'draws'
def budget_of(cfg): return {'knap7': '5.155', 'knap13': '5.762'}.get(cfg) or cfg.split('_')[1]

def census(files):
    rows = []
    for f in files: rows += [json.loads(x) for x in open(f)]
    sp = [splice_row(r) for r in rows if r['task'] == 'json_kv' and r['score'] == 0]
    cp = [cap_row(r) for r in rows if r['hit_max'] and r['score'] == 0]
    return rows, sp, cp

# ------------------------------------------------------------------ monotonicity
def light_patch():
    """primary-metric-only calculate_metrics (same HELMET normalize/EM/sub-EM functions) for the all-prefix sweep."""
    full = hdata.calculate_metrics
    def light(prediction, answers):
        return {'exact_match': HU['drqa_metric_max_over_ground_truths'](HU['drqa_exact_match_score'], prediction, answers),
                'substring_exact_match': HU['drqa_metric_max_over_ground_truths'](HU['substring_exact_match_score'], prediction, answers)}
    return full, light

def monotonicity(cap_rows_raw):
    res = {}
    # constructed probes through the real post_process of each task
    probes = []
    for task in TASKS:
        data = DATA[task][0]
        if task == 'json_kv': item = dict(answer='5 th'); full, pre = ' 5 the end', ' 5 th'
        elif task.startswith('kilt'): item = dict(answers=['5 th'], answer=['5 th']); full, pre = ' 5 the end', ' 5 th'
        else: item = dict(answer='46'); full, pre = ' 46. this is a banking intent', ' 46.'
        item.setdefault('question', 'q'); item.setdefault('context', '')
        try:
            sf = float(score_text(task, item, full)[0][DATA[task][4]]); sp_ = float(score_text(task, item, pre)[0][DATA[task][4]])
        except Exception as e: sf, sp_ = None, repr(e)
        probes.append(dict(task=task, metric=DATA[task][4], answer=item['answer'], full=full, prefix=pre, score_full=sf, score_prefix=sp_,
                           zero_to_one=(sf == 0 and sp_ == 1)))
    res['constructed_probes'] = probes
    if a.no_sweep: return res
    full, light = light_patch(); hdata.calculate_metrics = light; flips = []; n_pref = 0; agree = 0; n_rows = 0
    try:
        for r in cap_rows_raw:
            pi = pinfo(r['task'], r['cluster'])
            if pi is None: continue
            n_rows += 1; sfull = float(score_text(r['task'], pi['item'], r['output'])[0][r['metric']]); agree += sfull == r['score']
            for k in range(1, len(r['gen_ids'])):
                n_pref += 1
                if float(score_text(r['task'], pi['item'], tok.decode(r['gen_ids'][:k], skip_special_tokens=True))[0][r['metric']]) > sfull:
                    flips.append(dict(cfg=r['cfg'], task=r['task'], cluster=r['cluster'], k=k)); break
    finally: hdata.calculate_metrics = full
    res['archive_sweep'] = dict(rows=n_rows, prefixes_scored=n_pref, light_full_agree=agree, rows_with_zero_to_one_prefix=len(flips),
                                by_task=dict(collections.Counter(f['task'] for f in flips)), examples=flips[:20])
    return res

# ------------------------------------------------------------------ known-answer test
def pad_to(task, text, n):
    ids = tok.encode(text, add_special_tokens=False)
    filler = tok.encode(' and then the model kept talking about other things without stopping at all', add_special_tokens=False)
    while len(ids) < n: ids += filler
    ids = ids[:n]; st = stop_ids(task)
    assert not any(i in st for i in ids)
    return ids, tok.decode(ids, skip_special_tokens=True)

def mk_row(base, task, item, cl, ids, text, cap):
    r = copy.deepcopy(base); mets, others = score_text(task, item, text)
    r.update(cfg='knap7', task=task, cluster=cl, output=text, gen_ids=ids, generated_tokens=len(ids), max_new_tokens=cap, hit_max=len(ids) >= cap,
             metric=DATA[task][4], score=float(mets[DATA[task][4]]), metrics={k: float(v) for k, v in mets.items()},
             parsed_output=others.get('parsed_output'), answer=item.get('answer'), input_sha256=pinfo(task, cl)['sha'])
    return r

def sanity():
    base_rows = [json.loads(x) for x in open(P1 + '/knap7.jsonl')]; base = base_rows[0]
    kv = [cl for (t, cl) in PANEL_ITEMS if t == 'json_kv'][:8]; icl = [(t, cl) for (t, cl) in PANEL_ITEMS if t.startswith('icl_')][:7]
    syn, expect = [], []
    rng = random.Random(0)
    for j, cl in enumerate(kv[:5]):                                       # 5 synthetic splices
        pi = pinfo('json_kv', cl); ans = pi['item']['answer']
        cand = [q for q in pi['records'] if q['id'] != pi['target'] and len(occ(pi['prompt'], q['value'][-12:])) == 1 and q['id'].startswith('ctx:')]
        q = cand[7 * j % len(cand)]; v = ans[:24] + q['value'][-12:]
        ids, text = pad_to('json_kv', ' ' + v + '\n\nKey: ', 100); syn.append(mk_row(base, 'json_kv', pi['item'], cl, ids, text, 100))
        expect.append(dict(kind='splice', cluster=cl, foreign=q['id']))
    rep_case = None                                                       # regression (audit round 0): repeated foreign record
    for cl in [c for (t, c) in PANEL_ITEMS if t == 'json_kv' and c not in kv]:
        pi = pinfo('json_kv', cl)
        if pi['cut'] or not pi['marker_unique']: continue
        cnt = collections.Counter((q['key'], q['value']) for q in pi['records'])
        for q in pi['records']:
            if (q['key'], q['value']) == pi['target_ident'] or cnt[(q['key'], q['value'])] < 2 or not q['id'].startswith('ctx:'): continue
            if len(occ(pi['prompt'], q['value'][-12:])) != cnt[(q['key'], q['value'])]: continue
            rep_case = (cl, pi, q); break
        if rep_case: break
    if rep_case:
        cl, pi, q = rep_case; v = pi['item']['answer'][:24] + q['value'][-12:]
        ids, text = pad_to('json_kv', ' ' + v + '\n\nKey: ', 100); syn.append(mk_row(base, 'json_kv', pi['item'], cl, ids, text, 100))
        expect.append(dict(kind='splice_repeated_record', cluster=cl, foreign=q['id'], copies=cnt[(q['key'], q['value'])]))
    for j, (t, cl) in enumerate(icl[:5]):                                 # 5 synthetic early-correct cap hits
        it = pinfo(t, cl)['item']; ids, text = pad_to(t, f' {it["answer"]}. ', 20); syn.append(mk_row(base, t, it, cl, ids, text, 20))
        expect.append(dict(kind='early', cluster=cl))
    for j, cl in enumerate(kv[5:8]):                                      # 3 json_kv controls: random tail, other record's value, target-key tail
        pi = pinfo('json_kv', cl); ans = pi['item']['answer']
        while True:
            tail = ''.join(rng.choice('0123456789abcdef') for _ in range(12))
            if not occ(pi['prompt'], tail[-8:]): break
        other = [q for q in pi['records'] if q['id'] != pi['target'] and q['id'].startswith('ctx:')][3]['value']
        tk = [q for q in pi['records'] if q['id'] == pi['target']][0]['key']
        v = [ans[:24] + tail, other, ans[:24] + tk[-12:]][j]
        ids, text = pad_to('json_kv', ' ' + v + '\n\nKey: ', 100); syn.append(mk_row(base, 'json_kv', pi['item'], cl, ids, text, 100))
        expect.append(dict(kind='control', cluster=cl))
    for j, (t, cl) in enumerate(icl[5:7]):                                # 2 cap-hit controls: wrong label, no early answer
        it = pinfo(t, cl)['item']; wrong = str((int(it['answer']) + 1) % 77)
        ids, text = pad_to(t, f' {wrong}. ', 20); syn.append(mk_row(base, t, it, cl, ids, text, 20)); expect.append(dict(kind='control', cluster=cl))
    # copy of the archive file with the 15 synthetic rows substituted for the rows of the same items
    keys = {(r['task'], r['cluster']) for r in syn}
    cp = [r for r in base_rows if (r['task'], r['cluster']) not in keys] + syn
    d = os.path.join(a.out, 'sanity'); os.makedirs(d, exist_ok=True); f = os.path.join(d, 'knap7_synthetic.jsonl')
    with open(f, 'w') as fh:
        for r in cp: fh.write(json.dumps(r) + '\n')
    _, sp, cpr = census([f])
    spl = {x['cluster'] for x in sp if x.get('verified_splice')}; early = {x['cluster'] for x in cpr if x.get('verified_early_correct')}
    det = []
    for e in expect:
        if e['kind'] in ('splice', 'splice_repeated_record'):
            row = [x for x in sp if x['cluster'] == e['cluster']][0]; ok = e['cluster'] in spl and row['foreign_suffix_record_id'] == e['foreign']
        elif e['kind'] == 'early': ok = e['cluster'] in early
        else: ok = e['cluster'] not in spl and e['cluster'] not in early
        det.append(dict(e, passed=bool(ok)))
    # real rows of the copy that are not synthetic must not change: count of their detections reported for information
    other_spl = len([x for x in sp if x.get('verified_splice') and x['cluster'] not in {e['cluster'] for e in expect}])
    res = dict(passed=all(x['passed'] for x in det) and rep_case is not None, repeated_record_case_found=rep_case is not None,
               repeated_record_case_passed=any(x['passed'] for x in det if x['kind'] == 'splice_repeated_record'), cases=det, n_splice_detected=sum(x['passed'] for x in det if x['kind'] == 'splice'),
               n_early_detected=sum(x['passed'] for x in det if x['kind'] == 'early'), n_controls_clean=sum(x['passed'] for x in det if x['kind'] == 'control'),
               real_rows_in_copy_flagged_as_splice=other_spl)
    with open(os.path.join(d, 'sanity_splice_rows.jsonl'), 'w') as fh:
        for x in sp: fh.write(json.dumps(x) + '\n')
    with open(os.path.join(d, 'sanity_cap_rows.jsonl'), 'w') as fh:
        for x in cpr: fh.write(json.dumps(x) + '\n')
    json.dump(res, open(os.path.join(d, 'sanity_result.json'), 'w'), indent=1)
    print('[e0029] SANITY', 'PASS' if res['passed'] else 'FAIL', json.dumps({k: v for k, v in res.items() if k != 'cases'}), flush=True)
    return res['passed']

# ------------------------------------------------------------------ main
if a.mode == 'sanity':
    sys.exit(0 if sanity() else 1)

files = sorted(f for f in glob.glob(P1 + '/*.jsonl'))
assert len(files) == 42, len(files)
rows, sp, cp = census(files)
print(f'[e0029] {len(rows)} rows, {len(sp)} json_kv failures, {len(cp)} wrong cap hits; {time.time() - t0:.0f}s', flush=True)
# knapsack cap status per (budget, task, cluster) for the draw-only flag
KCAP = {(budget_of(r['cfg']), r['task'], r['cluster']): r['hit_max'] for r in rows if r['cfg'].startswith('knap')}
for x in cp: x['knapsack_also_cap_hit'] = None if x['cfg'].startswith('knap') else KCAP.get((budget_of(x['cfg']), x['task'], x['cluster']))
for nm, L_ in (('splice_rows.jsonl', sp), ('cap_rows.jsonl', cp)):
    with open(os.path.join(a.out, nm), 'w') as fh:
        for x in L_: fh.write(json.dumps(x) + '\n')
# prompt reconstruction table (one line per panel item seen)
with open(os.path.join(a.out, 'prompt_check.jsonl'), 'w') as fh:
    for (t, cl), d in PINFO.items():
        fh.write(json.dumps(dict(task=t, cluster=cl, reconstructed=d is not None, sha=d and d['sha'], manifest_match=d and d['manifest_match'],
                                 truncated=d and d['cut'], marker_unique=d and d.get('marker_unique'))) + '\n')
# summaries
S = collections.defaultdict(lambda: collections.Counter())
for x in sp:
    k = (group_of(x['cfg']), budget_of(x['cfg']), 'json_kv'); S[('splice',) + k]['failures'] += 1; S[('splice',) + k][x['status']] += 1
    if x['status'] == 'eligible':
        S[('splice',) + k]['marker_found'] += bool(x['target_marker_found']); S[('splice',) + k]['verified_splice'] += x['verified_splice']
        if x['target_marker_found'] and x['foreign_suffix_record_id'] is None: S[('splice',) + k]['marker_found_no_foreign_suffix'] += 1
        if x['foreign_suffix_record_id'] and x['foreign_suffix_record_id'].startswith('demo:'): S[('splice',) + k]['foreign_is_demo'] += x['verified_splice']
for x in cp:
    k = (group_of(x['cfg']), budget_of(x['cfg']), x['task']); S[('cap',) + k]['wrong_cap_hits'] += 1; S[('cap',) + k][x['status']] += 1
    if x['status'] == 'eligible':
        S[('cap',) + k]['verified_early_correct'] += x['verified_early_correct']
        if x['knapsack_also_cap_hit'] is False: S[('cap',) + k]['draw_only_eligible'] += 1; S[('cap',) + k]['draw_only_early_correct'] += x['verified_early_correct']
        for b in x['boundaries']:
            if b['applicable']: S[('cap',) + k][f'applicable_{b["boundary"]}'] += 1; S[('cap',) + k][f'correct_{b["boundary"]}'] += bool(b['correct_at_boundary'])
summ = [dict(kind=k[0], group=k[1], budget=k[2], task=k[3], **dict(v)) for k, v in sorted(S.items())]
mono = monotonicity([r for r in rows if r['hit_max'] and r['score'] == 0 and len(r['gen_ids']) == r['max_new_tokens'] and r['gen_ids'][-1] not in stop_ids(r['task'])])
json.dump(dict(summary=summ, monotonicity=mono, n_rows=len(rows), files=[os.path.basename(f) for f in files],
               input_sha256={os.path.basename(p): hashlib.sha256(open(p, 'rb').read()).hexdigest() for p in [PANEL, MANIFEST, __file__]},
               t_total_s=time.time() - t0, slurm_job_id=os.environ.get('SLURM_JOB_ID'), host=os.uname().nodename),
          open(os.path.join(a.out, 'census_summary.json'), 'w'), indent=1)
# metrics.json / per_unit.jsonl
M = {'verified_splice_count': {}, 'verified_early_correct_count': {}}; PU = []
for g in ('draws', 'knapsack'):
    M['verified_splice_count'][g] = [int(sum(x['verified_splice'] for x in sp if x['status'] == 'eligible' and group_of(x['cfg']) == g))]
    M['verified_early_correct_count'][g] = [int(sum(x['verified_early_correct'] for x in cp if x['status'] == 'eligible' and group_of(x['cfg']) == g))]
for x in sp:
    if x['status'] == 'eligible': PU.append(dict(metric='verified_splice_count', group=group_of(x['cfg']), unit=f'{x["cfg"]}|{x["cluster"]}', value=int(x['verified_splice'])))
for x in cp:
    if x['status'] == 'eligible': PU.append(dict(metric='verified_early_correct_count', group=group_of(x['cfg']), unit=f'{x["cfg"]}|{x["task"]}|{x["cluster"]}', value=int(x['verified_early_correct'])))
json.dump(M, open(os.path.join(a.out, 'metrics.json'), 'w'), indent=1)
with open(os.path.join(a.out, 'per_unit.jsonl'), 'w') as fh:
    for p in PU: fh.write(json.dumps(p) + '\n')
print('[e0029] metrics', json.dumps(M), f'total {time.time() - t0:.0f}s', flush=True)
