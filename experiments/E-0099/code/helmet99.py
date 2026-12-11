"""E-0099 exec_2: HELMET judge-free tasks at 32K (official *_short.yaml 32768 entries), built with HELMET's own data.py; per-model items + gold test; LiveCodeBench v5 fetch.
CPU job, cwd = E-0099. Items -> /SSD/actquant_rloop/E-0099/items/<model>/he_<task>.json; facts -> results/probes/helmet.json."""
import collections, hashlib, json, os, random, shutil, subprocess, sys, types, urllib.request
os.environ.pop("HF_TOKEN", None)
A = '/SSD/actquant_rloop/E-0099'; D = f'{A}/data/helmet_data'; LIB = f'{D}/pylib'; TMP = f'{A}/tmp_hf'; REPO = f'{D}/repo'; OUT = os.getcwd() + '/results/probes'
HREV = 'dddb209d03e38f1f0faf76d6d05ef4ccf96240ee'; TAR_SHA = '9d693981aa3c065b8b2ff82ddf946141cdc4ece4524f18bff6f3fbd2a86982d9'
RAG = dict(nq=('kilt_nq', 'nq-dev-multikilt_1000_k220_dep6', 'nq-train-multikilt_1000_k3_dep6'), triviaqa=('kilt_triviaqa', 'triviaqa-dev-multikilt_1000_k220_dep6', 'triviaqa-train-multikilt_1000_k3_dep6'),
           hotpotqa=('kilt_hotpotqa', 'hotpotqa-dev-multikilt_1000_k220_dep3', 'hotpotqa-train-multikilt_1000_k3_dep3'), popqa=('kilt_popqa_3', 'popqa_test_1000_k220_dep6', 'popqa_test_1000_k3_dep6'))
FILES = [f'data/kilt/{f}.jsonl' for v in RAG.values() for f in v[1:]] + [f'data/msmarco/test_reranking_data_{k}_dep3.jsonl' for k in ('k285', 'k10')]
if not os.path.isdir(LIB):
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--target', LIB + '.tmp', 'datasets==3.6.0', 'rouge_score', 'pytrec_eval-terrier'], check=True)
    # keep only what the image lacks
    for d in os.listdir(LIB + '.tmp'):
        if d.split('-')[0].lower() in ('numpy', 'torch', 'transformers', 'huggingface_hub', 'tokenizers'): shutil.rmtree(f'{LIB}.tmp/{d}')
    os.rename(LIB + '.tmp', LIB)
rec = dict(hf_data='princeton-nlp/HELMET', revision=HREV, code='github:princeton-nlp/HELMET@aeadacc6593e', tar='data.tar.gz', files={})
def sha(fn):
    h = hashlib.sha256()
    with open(fn, 'rb') as f:
        while b := f.read(1 << 20): h.update(b)
    return h.hexdigest()
if not all(os.path.exists(f'{D}/{f}') for f in FILES):   # stream the 11 GB tarball once; only the 10 files used are written
    import tarfile
    class H:
        def __init__(s, r): s.r, s.h = r, hashlib.sha256()
        def read(s, n=-1):
            b = s.r.read(n); s.h.update(b); return b
    r = H(urllib.request.urlopen(urllib.request.Request(f'https://huggingface.co/datasets/princeton-nlp/HELMET/resolve/{HREV}/data.tar.gz', headers={'User-Agent': 'fetch'}), timeout=300))
    got = set()
    with tarfile.open(fileobj=r, mode='r|gz') as t:
        for m in t:
            n = m.name.lstrip('./')
            if n in FILES:
                os.makedirs(os.path.dirname(f'{D}/{n}'), exist_ok=True)
                with t.extractfile(m) as s, open(f'{D}/{n}', 'wb') as o: shutil.copyfileobj(s, o)
                got.add(n); print('extracted', n, flush=True)
    while r.read(1 << 20): pass
    assert got == set(FILES), set(FILES) - got
    rec['tar_sha256'] = r.h.hexdigest(); assert rec['tar_sha256'] == TAR_SHA
rec.setdefault('tar_sha256', TAR_SHA)
for f in FILES: rec['files'][f] = dict(sha256=sha(f'{D}/{f}'), bytes=os.path.getsize(f'{D}/{f}'))
# --- LiveCodeBench v5
L5 = f'{A}/data/livecodebench_data/test5.jsonl'
if not os.path.exists(L5):
    rev = '0fe84c3912ea'
    urllib.request.urlretrieve(f'https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/{rev}/test5.jsonl', L5 + '.part'); os.rename(L5 + '.part', L5)
rec['lcb_test5'] = dict(sha256=sha(L5), bytes=os.path.getsize(L5))
print('fetched', flush=True)
# --- HELMET loaders
os.environ.update(HF_HOME=TMP, HF_HUB_CACHE=TMP + '/hub', HUGGINGFACE_HUB_CACHE=TMP + '/hub', HF_DATASETS_CACHE=TMP + '/ds', HF_MODULES_CACHE=TMP + '/mod', HF_DATASETS_TRUST_REMOTE_CODE='1', HF_HUB_OFFLINE='0', HF_DATASETS_OFFLINE='0', TRANSFORMERS_OFFLINE='0')
sys.path[:0] = [LIB, REPO]
import datasets, transformers
datasets.disable_caching()
_map = datasets.Dataset.map
datasets.Dataset.map = lambda s, *a, **k: _map(s, *a, **{x: v for x, v in k.items() if x != 'num_proc'})
_tokfp = transformers.AutoTokenizer.from_pretrained
class Memo:   # same tokenizer, results cached by text (NarrativeQA repeats each document per question)
    def __init__(s, t): s.t, s.c = t, {}
    def __call__(s, x, **k):
        key = (hashlib.sha256(x.encode()).digest(), tuple(sorted(k.items())))
        if key not in s.c: s.c[key] = s.t(x, **k)
        return s.c[key]
    def __getattr__(s, n): return getattr(s.t, n)
llama = Memo(_tokfp('NousResearch/Llama-2-7b-hf'))   # meta-llama/Llama-2-7b-hf is gated; same tokenizer files
class AT:
    @staticmethod
    def from_pretrained(p, *a, **k): return llama if 'Llama-2' in p else _tokfp(p, *a, **k)
import data as HD, utils as HU
HD.AutoTokenizer = AT
class Rows(list):   # ICL: balance_labels iterates the train split once per test item; a list gives the same items and order, faster
    def __init__(s, ds): super().__init__(ds); s.features = ds.features
_ld = HD.load_dataset
class Split:
    def __init__(s, ds): s.ds = ds; s.features = ds.features
    def train_test_split(s, **k):
        d = s.ds.train_test_split(**k); return dict(train=Rows(d['train']), test=d['test'])
def ld(name, *a, **k):
    d = _ld(name, *a, **k)
    if 'nlu' in str(name): return dict(train=Split(d['train']))
    if any(x in str(name) for x in ('trec', 'banking', 'clinc')):
        out = {x: d[x] for x in d}; out['train'] = Rows(d['train']); return out
    return d
HD.load_dataset = ld
N = 600   # ICL / LongQA items; RAG and re-rank: 200 questions by HELMET's sampler, every gold-depth variant kept
TASKS = {}
for t, (name, f, demo) in RAG.items(): TASKS[t] = dict(name=name, path=f'{D}/data/kilt/{f}.jsonl', demo=f'{D}/data/kilt/{demo}.jsonl', shots=2, gen=20, nl=True, chat=False, metric='substring_exact_match', group='rag')
TASKS['msmarco'] = dict(name='msmarco_rerank_psg', path=f'{D}/data/msmarco/test_reranking_data_k285_dep3.jsonl', demo=f'{D}/data/msmarco/test_reranking_data_k10_dep3.jsonl', shots=2, gen=200, nl=True, chat=False, metric='NDCG@10', group='rerank')
for t, n in dict(trec_coarse=1600, trec_fine=1600, banking77=1450, clinic150=1750, nlu=2040).items(): TASKS[t] = dict(name=f'icl_{t}_{n}shot_balance', shots=0, gen=20, nl=True, chat=False, metric='exact_match', group='icl')
for t, name, gen, met in (('narrativeqa', 'narrativeqa_32468', 100, 'rougeL_f1'), ('infbench_qa', 'infbench_qa_eng_32558', 10, 'rougeL_f1'), ('infbench_mc', 'infbench_choice_eng_32558', 10, 'exact_match')):
    TASKS[t] = dict(name=name, shots=2, gen=gen, nl=False, chat=True, metric=met, group='longqa')
MODELS = dict(dense='/SSD/huggingface/Qwen/Qwen3-8B', hybrid='/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B')
toks = {m: _tokfp(p) for m, p in MODELS.items()}
H = lambda s: hashlib.sha256(s.encode()).hexdigest()[:16]
def build(tok, ex, d, c):
    """HELMET model_utils.get_hf_tokenized_input (system message None for chat); enable_thinking=False."""
    def fmt(smp):
        if c['chat']:
            p = tok.apply_chat_template([dict(role='user', content=d['user_template'].format(**smp)), dict(role='assistant', content=d['system_template'].format(**smp))], tokenize=False, continue_final_message=True, enable_thinking=False)
        else: p = d['prompt_template'].format(**smp)
        return p, tok(p, add_special_tokens=False).input_ids
    p, ids = fmt(ex); cut = 0
    if len(ids) > 32768 - c['gen']:
        cut = len(ids) - (32768 - c['gen'])
        off = tok([ex['context']], return_offsets_mapping=True, add_special_tokens=False)['offset_mapping'][0]
        smp = dict(ex, context=ex['context'][:off[-cut][0]]); p, ids = fmt(smp)
    return p, len(ids), cut
summary = {}
os.makedirs(OUT, exist_ok=True)
for t, c in TASKS.items():
    try:
        random.seed(42)
        args = types.SimpleNamespace(max_test_samples=200 if c['group'] in ('rag', 'rerank') else N, shots=c['shots'], seed=42)
        d = HD.load_data(args, c['name'], c.get('path'), c.get('demo'))
        ds = d['data']
        if len(ds) > N and c['group'] not in ('rag', 'rerank'): ds = ds.select(random.Random(99099).sample(range(len(ds)), N))
        rows = list(ds)
        for m, tok in toks.items():
            out, seen = [], collections.Counter()
            for ex in rows:
                p, n, cut = build(tok, ex, d, c)
                if c['group'] == 'longqa': doc = 'story|' + H(ex['context'][:2000])
                elif c['group'] == 'rerank': doc = f'msmarco|{ex["qid"]}'
                else: doc = ('trec|' if t.startswith('trec') else t + '|') + H(str(ex['question']))
                k = H(doc + '|' + str(ex['question'])); seen[k] += 1
                out.append(dict(id=f'he_{t}|{k}|{seen[k]}', doc=doc, prompt=p, n_in=n, cut=cut, cap=c['gen'], think=False, gold=ex['answer'], qid=ex.get('qid'), qrel=ex.get('qrel'), meta=dict(helmet=c['name'], group=c['group'])))
            os.makedirs(f'{A}/items/{m}', exist_ok=True); json.dump(out, open(f'{A}/items/{m}/he_{t}.json', 'w'))
            ns = sorted(x['n_in'] for x in out)
            summary[f'{m}|he_{t}'] = dict(config=c['name'], metric=c['metric'], n=len(out), docs=len({x['doc'] for x in out}), truncated=sum(x['cut'] > 0 for x in out), in_min=ns[0], in_med=ns[len(ns) // 2], in_max=ns[-1])
            print(m, t, summary[f'{m}|he_{t}'], flush=True)
        # gold test through HELMET's own post_process
        post = d.get('post_process') or HD.default_post_process; g = {}
        for kind in ('gold', 'empty', 'half'):
            vals = []
            for ex in rows[:20]:
                a = ex['answer']; a = a if isinstance(a, str) else a[0]
                while isinstance(a, list): a = a[0]
                if t == 'infbench_mc': a = ex['answer'][1]
                txt = '' if kind == 'empty' else a if kind == 'gold' else a[:len(a) // 2]
                if t == 'msmarco' and kind != 'empty': txt = ' ' + txt
                mets = post(dict(output=txt), ex)[0]; vals.append(float(mets[c['metric']]))
            g[kind] = sum(vals) / len(vals)
        for m in MODELS: summary[f'{m}|he_{t}']['gold_empty_half'] = g
        print('GOLD', t, g, flush=True)
    except Exception as e:
        import traceback; traceback.print_exc(); summary[f'error|{t}'] = repr(e)
    json.dump(dict(source=rec, tasks=TASKS, cells=summary), open(f'{OUT}/helmet.json', 'w'), indent=1)
shutil.rmtree(TMP, ignore_errors=True)
print('DONE', [k for k in summary if k.startswith('error')])
sys.exit(1 if any(k.startswith('error') for k in summary) else 0)
