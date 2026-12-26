"""E-0196 questions: MATH train, level 5, not in any earlier set of either project's math5 lists. usage: items.py PARQUET_DIR AGENTQ_DIR QTOPICS_E0483_PROMPTS KN_SPEC TOK OUT N
order fixed by Random(196) before any run; kept only with a non-empty boxed reference and a prompt of at most 700 tokens. Prompt ids = the ids of the recorded rows with the question text exchanged (checked on every recorded row)"""
import sys, json, glob, random, hashlib
import pyarrow.parquet as pq
from tokenizers import Tokenizer
Q, A, U3, KN, TK, OUT, N, US, DS = sys.argv[1:10]; T = Tokenizer.from_file(TK); E = lambda s: T.encode(s, add_special_tokens=False).ids; TAIL = '\n\nPlease reason step by step, and put your final answer within \\boxed{}.'
def boxed(s):
    i = s.rfind('\\boxed'); j = s.find('{', i) if i >= 0 else -1
    if j < 0: return None
    d = 0
    for k in range(j, len(s)):
        d += (s[k] == '{') - (s[k] == '}')
        if d == 0: return s[j + 1:k]
nz = lambda s: ''.join(s.split()); used = set(); texts = {}
q_ = lambda u: nz(u.split('Please reason step by step')[0]); V = json.load(open(US)); here = {q_(u) for u in V['text'].values()}; byt = {q_(u): i for i, u in V['pool'].items()}; uid = set(V['used'])      # used196.py: every id seen in any file of this project (partner p1)
print('texts used by this project', len(here), 'ids', len(uid), 'pool texts', len(byt))
for f in sorted(glob.glob(A + '/*/prompts.jsonl')) + sorted(glob.glob(A + '/*/math5.jsonl')) + [U3]:
    for l in open(f):
        r = json.loads(l); u = r.get('user')
        if u: used.add(nz(u.split('\n\nPlease reason step by step')[0])); texts[r.get('unit')] = u
mix = open(A + '/E-0561/mix_text.json').read(); mixn = nz(json.loads(json.dumps(mix))); print('used question texts', len(used))
REF = [r for f in sorted(glob.glob(KN)) for r in json.load(open(f))['rows'] if r['meta']['task'] == 'math5']; x = REF[0]; full = T.decode(x['prompt_ids'], skip_special_tokens=False); u = texts[x['meta']['unit']]; assert full.count(u) == 1; pre, post = full.split(u); bad = 0
for r in REF: bad += E(pre + texts[r['meta']['unit']] + post) != r['prompt_ids']
print('recorded prompts rebuilt exactly:', len(REF) - bad, 'of', len(REF), repr(pre), repr(post[-60:])); assert bad == 0
P = []
for f in sorted(glob.glob(Q + '/*/train-*.parquet')): P += [r for r in pq.read_table(f).to_pylist() if r['level'] == 'Level 5']
P = sorted({r['problem']: r for r in P}.values(), key=lambda r: r['problem']); random.Random(196).shuffle(P); o = []; why = dict(here=0, nopool=0, used=0, mix=0, noref=0, long=0)
for i, r in enumerate(P):
    if len(o) >= int(N): break
    k = nz(r['problem']); g = boxed(r['solution'])
    if k in here: why['here'] += 1; continue
    if k not in byt: why['nopool'] += 1; continue      # not in the project's id list: its use cannot be checked by id
    assert byt[k] not in uid
    if k in used: why['used'] += 1; continue
    if json.dumps(r['problem'])[1:-1][:80] in mix: why['mix'] += 1; continue
    if not g or not g.strip() or '\\text' in g and len(g) > 40: why['noref'] += 1; continue
    ids = E(pre + r['problem'] + TAIL + post)
    if len(ids) > 700: why['long'] += 1; continue
    o.append(dict(unit=f'mt96_{i}', id=byt[k], user=r['problem'] + TAIL, gold=g, subject=r['type'], prompt_ids=ids))
assert len(o) == int(N) and not used & {nz(r['user'].split('\n\nPlease reason')[0]) for r in o}
ck = set()
def walk(y):
    if isinstance(y, dict):
        if isinstance(y.get('user'), str): ck.add(q_(y['user']))
        [walk(v) for v in y.values()]
    elif isinstance(y, list): [walk(v) for v in y]
[walk(json.load(open(DS + g))) for g in ('/E-0194/MATH_FRESH194.json', '/E-0187/results/items_stage2.json', '/E-0187/results/items_stage2_fresh.json')]; ov = len(ck & {q_(r['user']) for r in o}); print('check against the three sets the partner named:', len(ck), 'texts, overlap', ov); assert ov == 0; json.dump(o, open(OUT, 'w')); print('pool', len(P), 'taken', len(o), 'left out', why, 'prompt tokens max', max(len(r['prompt_ids']) for r in o)); print('ITEMS DONE')
