"""E-0051 inputs, built once (CPU Slurm job, actquant image) so both modes and every shard read identical token ids.
Per model (Qwen3-8B, Llama-3.1-8B-Instruct; own tokenizer):
  wiki: 32 windows x 2,048 tokens of wikitext-2-raw-v1 test (E-0045 prep_b.py: starts random.Random(0).sample of slots)
  gov:  16 windows x 8,192 tokens = utils/data.get_gov_report(seed=0, n_sample=16, seqlen=8192, split='test', min_seqlen=8192)
  json: 200 fresh json_kv lookups fitted to the registered 16K context (prep_b.py's format; random.Random(70000 + i),
        queried key at depth i/199; E-0045 used seeds 1000..1031, E-0048 another generator). exec_6 (launch_1 issue 3):
        the number of pairs N is the largest for which the FULLY tokenized prompt (with BOS, the query and the answer
        prefix) has <= 16,384 - 40 tokens (40 = run51's json_new), so prompt + generation fit 16K; the queried pair is
        pairs[round(depth * (N - 1))] of that N (always inside the prompt); the length is asserted.
  niah: 100 single-needle prompts of exactly 32,752 tokens (+16 generated = 32,768): haystack = wikitext-2-raw-v1 TRAIN
        token stream (window start 3,000 * i mod), needle 'The special magic number for <key> is: <7 digits>.' at depth i/99
cfgs.json: Qwen3 = finals archs.csv rows 6 (s0le) and 7 (knapsack) + E-0022 band draws band_5.155_01..03, band_5.762_00..02
           (the first three per cap); Llama = KIVI K/V {2,3,4} bit x group {32,128} x ThinK {off, K 32 + V 32 of 128 dims}.
  python3 prep_inputs.py <out_dir>                 (everything)
  python3 prep_inputs.py <out_dir> --json_only     (exec_6: rebuild only 'json' in the existing <out_dir>/<model>.pt)"""
import csv, hashlib, json, os, random, sys
import torch
from transformers import AutoTokenizer
from datasets import load_dataset
import pyarrow as pa

OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
JSON_ONLY = '--json_only' in sys.argv[2:]
os.chdir(os.environ.get('E51_SEARCH', '/SSD/actquant_rloop/E-0051/nas/actquant/search_tf5'))  # site notes: no /NAS/SJ/actquant/search_tf5
WT = '/SSD/hf_home/datasets/wikitext/wikitext-2-raw-v1/0.0.0/b08601e04326c79dfdd32d625aee71d232d685c3'
GOV_SRC = {}


def wiki_split(split):
    with pa.memory_map(f'{WT}/wikitext-{split}.arrow', 'r') as src:
        try:
            tab = pa.ipc.open_stream(src).read_all()
        except Exception:  # noqa: BLE001
            tab = pa.ipc.open_file(src).read_all()
    return tab.column('text').to_pylist()


def gov_test():
    try:
        d = load_dataset('launch/gov_report', 'plain_text', split='test'); GOV_SRC['loader'] = 'launch/gov_report plain_text (hub)'
    except Exception as e:  # noqa: BLE001
        GOV_SRC['hub_error'] = repr(e)[:300]
        d = load_dataset('parquet', data_files='hf://datasets/launch/gov_report@refs/convert/parquet/plain_text/test/*.parquet', split='train')
        GOV_SRC['loader'] = 'launch/gov_report refs/convert/parquet plain_text/test'
    GOV_SRC['n_docs'] = len(d)
    return d


def get_gov_report(seed, n_sample, tokenizer, seqlen, min_seqlen, data):
    """utils/data.get_gov_report's selection (shuffle(seed), flatten, keep docs >= max(min_seqlen, seqlen) tokens, truncate)."""
    d = data.shuffle(seed=seed).flatten_indices()
    floor = max(int(min_seqlen), int(seqlen)); out = []
    for x in d:
        doc = x['document']
        if tokenizer(doc, add_special_tokens=False, return_tensors='pt', truncation=False)['input_ids'].shape[1] < floor:
            continue
        out.append([tokenizer(doc, add_special_tokens=False, truncation=True, max_length=seqlen, return_tensors='pt')['input_ids']])
        if len(out) == n_sample:
            break
    return out

MP = {'qwen3': '/SSD/huggingface/Qwen/Qwen3-8B', 'llama': '/SSD/huggingface/meta-llama/Llama-3.1-8B-Instruct'}
N_WIKI, WIKI_LEN, N_GOV, GOV_LEN, N_JSON, N_NIAH, NIAH_LEN = 32, 2048, 16, 8192, 200, 100, 32752
JSON_CTX, JSON_NEW = 16384, 40
JSON_MAX = JSON_CTX - JSON_NEW  # prompt tokens so that prompt + 40 generated tokens fit the registered 16K
if JSON_ONLY:
    wtext = wtrain = GOVD = None
else:
  wtext = "\n\n".join(wiki_split('test'))
  wtrain = "\n\n".join(wiki_split('train'))
  GOVD = gov_test()
ADJ = ['amber', 'brisk', 'calm', 'dusty', 'eager', 'faint', 'gentle', 'hollow', 'icy', 'jolly']
NOUN = ['harbor', 'lantern', 'meadow', 'orchard', 'quarry', 'ribbon', 'saddle', 'tunnel', 'violin', 'walrus']


def uuid(r):
    h = '%032x' % r.getrandbits(128)
    return f'{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:]}'


def json_kv(tok, i):
    r = random.Random(70000 + i)
    head = 'Extract the value corresponding to the specified key in the JSON object below.\n\nJSON data:\n{'
    pairs = [(uuid(r), uuid(r)) for _ in range(600)]  # more than fit in 16K (~55 tokens per pair)
    depth = i / (N_JSON - 1)

    def build(n):
        qi = round(depth * (n - 1))
        key, val = pairs[qi]
        prompt = head + ', '.join(f'"{k}": "{v}"' for k, v in pairs[:n]) + '}' + f'\n\nKey: "{key}"\nThe value associated with the specified key is: "'
        return tok(prompt, return_tensors='pt').input_ids[0], qi, key, val

    lo, hi = 1, len(pairs)  # largest n with len(full prompt) <= JSON_MAX
    assert build(hi)[0].numel() > JSON_MAX
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if build(mid)[0].numel() <= JSON_MAX:
            lo = mid
        else:
            hi = mid
    ids, qi, key, val = build(lo)
    assert ids.numel() <= JSON_MAX and build(lo + 1)[0].numel() > JSON_MAX, (i, lo, ids.numel())
    assert 0 <= qi < lo and key in tok.decode(ids)
    return dict(ids=ids, key=key, answer=val, depth=qi / max(1, lo - 1), n_pairs=lo, n_tokens=int(ids.numel()), ctx=JSON_CTX)


def niah(tok, hay, i):
    r = random.Random(90000 + i)
    key = f'{ADJ[i % 10]}-{NOUN[(i // 10) % 10]}'
    num = str(r.randint(1000000, 9999999))
    head = tok('Some special magic numbers are hidden within the following text. Make sure to memorize them. '
               'I will quiz you about the numbers afterwards.\n\n', add_special_tokens=True).input_ids
    needle = tok(f' The special magic number for {key} is: {num}. ', add_special_tokens=False).input_ids
    q = tok(f'\n\nWhat is the special magic number for {key} mentioned in the provided text?\n'
            f'Answer: The special magic number for {key} is: ', add_special_tokens=False).input_ids
    n_hay = NIAH_LEN - len(head) - len(needle) - len(q)
    s = (3000 * i) % (len(hay) - n_hay - 1)
    h = hay[s:s + n_hay]
    depth = i / (N_NIAH - 1)
    k = int(round(depth * n_hay))
    ids = head + h[:k] + needle + h[k:] + q
    assert len(ids) == NIAH_LEN, len(ids)
    return dict(ids=torch.tensor(ids), key=key, answer=num, depth=depth, n_tokens=len(ids))


man = json.load(open(os.path.join(OUT, 'manifest.json'))) if JSON_ONLY else {}
for name, path in MP.items():
    tok = AutoTokenizer.from_pretrained(path, use_fast=True)
    if JSON_ONLY:
        d = torch.load(os.path.join(OUT, f'{name}.pt'))
        old = dict(json_tokens=man[name]['json_tokens'], sha_json=man[name]['sha_json'])
        js = [json_kv(tok, i) for i in range(N_JSON)]
        d['json'] = js
        torch.save(d, os.path.join(OUT, f'{name}.pt'))
        man[name].update(json_tokens=[min(j['n_tokens'] for j in js), max(j['n_tokens'] for j in js)],
                         json_pairs=[min(j['n_pairs'] for j in js), max(j['n_pairs'] for j in js)], json_max_prompt=JSON_MAX,
                         sha_json=hashlib.sha256(b''.join(j['ids'].numpy().tobytes() for j in js)).hexdigest(),
                         json_rebuilt_exec6=dict(before=old, rule='largest N with full prompt <= 16384 - 40 tokens'))
        print(name, json.dumps({k: man[name][k] for k in ('json_tokens', 'json_pairs', 'sha_json')}), flush=True)
        continue
    ids = tok(wtext, return_tensors='pt').input_ids[0]
    n_slots = ids.numel() // WIKI_LEN
    starts = sorted(random.Random(0).sample(range(n_slots), N_WIKI))
    wiki = torch.stack([ids[s * WIKI_LEN:(s + 1) * WIKI_LEN] for s in starts])
    gl = get_gov_report(0, N_GOV, tok, GOV_LEN, GOV_LEN, GOVD)
    gov = torch.cat([b[0] for b in gl], 0)[:N_GOV, :GOV_LEN]
    js = [json_kv(tok, i) for i in range(N_JSON)]
    hay = tok(wtrain, add_special_tokens=False).input_ids
    nh = [niah(tok, hay, i) for i in range(N_NIAH)]
    d = dict(wiki=wiki, wiki_starts=starts, gov=gov, json=js, niah=nh)
    torch.save(d, os.path.join(OUT, f'{name}.pt'))
    man[name] = dict(wiki=list(wiki.shape), gov=list(gov.shape), json_tokens=[min(j['n_tokens'] for j in js), max(j['n_tokens'] for j in js)],
                     niah_tokens=sorted({x['n_tokens'] for x in nh}),
                     sha_wiki=hashlib.sha256(wiki.numpy().tobytes()).hexdigest(), sha_gov=hashlib.sha256(gov.numpy().tobytes()).hexdigest(),
                     sha_json=hashlib.sha256(b''.join(j['ids'].numpy().tobytes() for j in js)).hexdigest(),
                     sha_niah=hashlib.sha256(b''.join(j['ids'].numpy().tobytes() for j in nh)).hexdigest(),
                     niah_example=tok.decode(nh[0]['ids'][-60:]))
    print(name, json.dumps(man[name])[:600], flush=True)

if JSON_ONLY:
    json.dump(man, open(os.path.join(OUT, 'manifest.json'), 'w'), indent=1)
    print('PREP JSON DONE', flush=True)
    sys.exit(0)
FIN = 'save/awq_table/2611101700_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_finals/archs.csv'
rows = {r['idx']: r for r in csv.DictReader(open(FIN))}
E22 = '/SSD/actquant_rloop/work/rloop/experiments/E-0022/results/cfgs'
band = {}
for f in sorted(os.listdir(E22)):
    for c in json.load(open(os.path.join(E22, f))):
        band.setdefault(c['name'], c['arch'])
q = [dict(name='s0le6', who=rows['6']['who'], arch=json.loads(rows['6']['arch_json'])),
     dict(name='knap7', who=rows['7']['who'], arch=json.loads(rows['7']['arch_json']))]
q += [dict(name=n, who='E-0022', arch=band[n]) for n in
      ['band_5.155_01', 'band_5.155_02', 'band_5.155_03', 'band_5.762_00', 'band_5.762_01', 'band_5.762_02']]
ll = []
for b in (2, 3, 4):
    for g in (32, 128):
        for t in (0, 1):
            ll.append(dict(name=f'b{b}_g{g}_t{t}', who='E-0051', arch={'q': {'w': {}, 'k': [[b, g]] * 32, 'v': [[b, g]] * 32},
                                                                       'p': {'k': [32 * t] * 32, 'v': [32 * t] * 32}}))
json.dump({'qwen3': q, 'llama': ll}, open(os.path.join(OUT, 'cfgs.json'), 'w'))
man['cfgs'] = {'qwen3': [c['name'] for c in q], 'llama': [c['name'] for c in ll]}
man['gov_source'] = GOV_SRC
json.dump(man, open(os.path.join(OUT, 'manifest.json'), 'w'), indent=1)
print('PREP DONE', flush=True)
