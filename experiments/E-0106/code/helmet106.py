"""E-0106: HELMET judge-free items at 16K / 32K / 64K for the hybrid model = E-0099 helmet99.py (same loaders, same HELMET data.py, same
prompt build with enable_thinking=False) with the official per-length files / dataset names of HELMET's *_short.yaml and the truncation
limit L instead of 32768. CPU job with network (the 16K / 64K data files are not in E-0099's offline copy): the HELMET tarball at the pinned
revision is streamed once and only the files used are written, under E-0106/results/raw/helmet_data (gitignored); ICL / InfBench come from
the HF hub into a temporary cache that is deleted at the end. Items: the E-0099 32K screen ids (first 100 per task, same question ids at every
length); a task whose ids do not all reappear is topped up with items whose source document is not in E-0099's judge split (counts recorded)."""
import collections, hashlib, json, os, random, shutil, sys, types, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common106 as C
os.environ.pop('HF_TOKEN', None)
SRC = C.HEL; LIB = f'{SRC}/pylib'; REPO = f'{SRC}/repo'; D = f'{C.RAW}/helmet_data'; TMP = f'{C.RAW}/tmp_hf'
HREV = 'dddb209d03e38f1f0faf76d6d05ef4ccf96240ee'
RAGK = {16384: 105, 32768: 220, 65536: 440, 131072: 1000}; MSK = {16384: 130, 32768: 285, 65536: 600, 131072: 1000}   # 131072: HELMET rag.yaml / rerank.yaml (E-0108 exec_4)
ICL = dict(trec_coarse={16384: 800, 32768: 1600, 65536: 3300, 131072: 6600}, trec_fine={16384: 800, 32768: 1600, 65536: 3200, 131072: 6400},
           banking77={16384: 720, 32768: 1450, 65536: 2900, 131072: 5900}, clinic150={16384: 880, 32768: 1750, 65536: 3525, 131072: 7050})
INF = {16384: 16174, 32768: 32558, 65536: 65326, 131072: 130862}
RAG = dict(nq=('kilt_nq', 'nq-dev-multikilt_1000_k{k}_dep6', 'nq-train-multikilt_1000_k3_dep6'), triviaqa=('kilt_triviaqa', 'triviaqa-dev-multikilt_1000_k{k}_dep6', 'triviaqa-train-multikilt_1000_k3_dep6'),
           hotpotqa=('kilt_hotpotqa', 'hotpotqa-dev-multikilt_1000_k{k}_dep3', 'hotpotqa-train-multikilt_1000_k3_dep3'), popqa=('kilt_popqa_3', 'popqa_test_1000_k{k}_dep6', 'popqa_test_1000_k3_dep6'))
N = 600


def path(rel):
    """data file: E-0099's offline copy if present, else the E-0106 copy."""
    a = f'{SRC}/{rel}'
    return a if os.path.exists(a) else f'{D}/{rel}'


def tasks_at(L):
    T = {}
    for t, (name, f, demo) in RAG.items():
        T[t] = dict(name=name, path=f'data/kilt/{f.format(k=RAGK[L])}.jsonl', demo=f'data/kilt/{demo}.jsonl', shots=2, gen=20, nl=True, chat=False, group='rag')
    T['msmarco'] = dict(name='msmarco_rerank_psg', path=f'data/msmarco/test_reranking_data_k{MSK[L]}_dep3.jsonl', demo='data/msmarco/test_reranking_data_k10_dep3.jsonl', shots=2, gen=200, nl=True, chat=False, group='rerank')
    for t, n in ICL.items(): T[t] = dict(name=f'icl_{t}_{n[L]}shot_balance', shots=0, gen=20, nl=True, chat=False, group='icl')
    T['infbench_qa'] = dict(name=f'infbench_qa_eng_{INF[L]}', shots=2, gen=10, nl=False, chat=True, group='longqa')
    T['infbench_mc'] = dict(name=f'infbench_choice_eng_{INF[L]}', shots=2, gen=10, nl=False, chat=True, group='longqa')
    return T


def fetch(files):
    need = [f for f in files if not os.path.exists(path(f))]
    if not need: return
    import tarfile
    print('streaming HELMET tarball for', need, flush=True)
    r = urllib.request.urlopen(urllib.request.Request(f'https://huggingface.co/datasets/princeton-nlp/HELMET/resolve/{HREV}/data.tar.gz', headers={'User-Agent': 'fetch'}), timeout=600)
    got = set()
    with tarfile.open(fileobj=r, mode='r|gz') as t:
        for m in t:
            n = m.name.lstrip('./')
            if n in need:
                os.makedirs(os.path.dirname(f'{D}/{n}'), exist_ok=True)
                with t.extractfile(m) as s, open(f'{D}/{n}.part', 'wb') as o: shutil.copyfileobj(s, o)
                os.replace(f'{D}/{n}.part', f'{D}/{n}'); got.add(n); print('extracted', n, flush=True)
                if got == set(need): break
    assert got == set(need), set(need) - got


def main(Ls):
    files = sorted({f for L in Ls for c in tasks_at(L).values() for f in (c.get('path'), c.get('demo')) if f})
    fetch(files)
    os.environ.update(HF_HOME=TMP, HF_HUB_CACHE=TMP + '/hub', HUGGINGFACE_HUB_CACHE=TMP + '/hub', HF_DATASETS_CACHE=TMP + '/ds', HF_MODULES_CACHE=TMP + '/mod',
                      HF_DATASETS_TRUST_REMOTE_CODE='1', HF_HUB_OFFLINE='0', HF_DATASETS_OFFLINE='0', TRANSFORMERS_OFFLINE='0')
    sys.path[:0] = [LIB, REPO]
    import datasets, transformers
    datasets.disable_caching()
    _map = datasets.Dataset.map
    datasets.Dataset.map = lambda s, *a, **k: _map(s, *a, **{x: v for x, v in k.items() if x != 'num_proc'})
    _tokfp = transformers.AutoTokenizer.from_pretrained

    class Memo:
        def __init__(s, t): s.t, s.c = t, {}
        def __call__(s, x, **k):
            key = (hashlib.sha256(x.encode()).digest(), tuple(sorted(k.items())))
            if key not in s.c: s.c[key] = s.t(x, **k)
            return s.c[key]
        def __getattr__(s, n): return getattr(s.t, n)
    llama = Memo(_tokfp('NousResearch/Llama-2-7b-hf'))

    class AT:
        @staticmethod
        def from_pretrained(p, *a, **k): return llama if 'Llama-2' in p else _tokfp(p, *a, **k)
    import data as HD
    HD.AutoTokenizer = AT

    class Rows(list):
        def __init__(s, ds): super().__init__(ds); s.features = ds.features
    _ld = HD.load_dataset

    def ld(name, *a, **k):
        d = _ld(name, *a, **k)
        if any(x in str(name) for x in ('trec', 'banking', 'clinc')):
            out = {x: d[x] for x in d}; out['train'] = Rows(d['train']); return out
        return d
    HD.load_dataset = ld
    tok = _tokfp(MODEL := '/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B')
    H = lambda s: hashlib.sha256(s.encode()).hexdigest()[:16]

    def build(ex, d, c, L):
        def fmt(smp):
            if c['chat']:
                p = tok.apply_chat_template([dict(role='user', content=d['user_template'].format(**smp)), dict(role='assistant', content=d['system_template'].format(**smp))], tokenize=False, continue_final_message=True, enable_thinking=False)
            else: p = d['prompt_template'].format(**smp)
            return p, tok(p, add_special_tokens=False).input_ids
        p, ids = fmt(ex); cut = 0
        if len(ids) > L - c['gen']:
            cut = len(ids) - (L - c['gen'])
            off = tok([ex['context']], return_offsets_mapping=True, add_special_tokens=False)['offset_mapping'][0]
            smp = dict(ex, context=ex['context'][:off[-cut][0]]); p, ids = fmt(smp)
        return p, len(ids), cut
    info = json.load(open(f'{C.ITEMS}/helmet_info.json')) if os.path.exists(f'{C.ITEMS}/helmet_info.json') else {}
    for L in Ls:
        for t, c in tasks_at(L).items():
            cell = f'he_{t}@{C.k(L)}'
            try:
                e99 = json.load(open(f'{C.E99I}/he_{t}.json'))
                want = [x['id'] for x in sorted([x for x in e99 if x['split'] == 'screen'], key=lambda x: x['order'])][:C.N_MAX]
                judge_docs = {x['doc'] for x in e99 if x['split'] == 'judge'}
                random.seed(42)
                args = types.SimpleNamespace(max_test_samples=200 if c['group'] in ('rag', 'rerank') else N, shots=c['shots'], seed=42)
                d = HD.load_data(args, c['name'], path(c['path']) if c.get('path') else None, path(c['demo']) if c.get('demo') else None)
                ds = d['data']
                if len(ds) > N and c['group'] not in ('rag', 'rerank'): ds = ds.select(random.Random(99099).sample(range(len(ds)), N))
                out, seen = {}, collections.Counter(); extra = []
                for ex in ds:
                    if c['group'] == 'longqa': doc = 'story|' + H(ex['context'][:2000])
                    elif c['group'] == 'rerank': doc = f'msmarco|{ex["qid"]}'
                    else: doc = ('trec|' if t.startswith('trec') else t + '|') + H(str(ex['question']))
                    kk = H(doc + '|' + str(ex['question'])); seen[kk] += 1; iid = f'he_{t}|{kk}|{seen[kk]}'
                    if iid not in want and (doc in judge_docs or len(extra) >= C.N_MAX): continue
                    p, n, cut = build(ex, d, c, L)
                    x = dict(id=iid, doc=doc, prompt=p, n_in=n, cut=cut, cap=c['gen'], think=False, gold=ex['answer'], qid=ex.get('qid'), qrel=ex.get('qrel'),
                             meta=dict(helmet=c['name'], group=c['group'], L=L))
                    if iid in want: out[iid] = x
                    else: extra.append(x)
                items = [out[i] for i in want if i in out]
                topup = [x for x in extra if x['id'] not in out][:max(0, len(want) - len(items))]
                items += topup
                from importlib import import_module
                os.makedirs(os.path.dirname(C.item_file(cell)), exist_ok=True)
                json.dump(items, open(C.item_file(cell), 'w')); json.dump(items[:2], open(C.item_file(cell, True), 'w'))
                ns = sorted(x['n_in'] for x in items)
                info[cell] = dict(config=c['name'], n=len(items), same_ids_as_32k=len(items) - len(topup), topup=len(topup), docs=len({x['doc'] for x in items}),
                                  truncated=sum(x['cut'] > 0 for x in items), in_min=ns[0], in_med=ns[len(ns) // 2], in_max=ns[-1])
            except Exception as e:
                import traceback; traceback.print_exc(); info[cell] = dict(error=repr(e)[:300])
            print(cell, info[cell], flush=True)
            json.dump(info, open(f'{C.ITEMS}/helmet_info.json', 'w'), indent=1)
    shutil.rmtree(TMP, ignore_errors=True)
    bad = [c for c, v in info.items() if 'error' in v]
    print('DONE errors', bad); sys.exit(1 if bad else 0)
