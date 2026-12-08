"""E-0045 (B) inputs, built ONCE (CPU job, old image) so both stacks read identical token ids.
Per model (Qwen3-8B, Llama-3.1-8B-Instruct; own tokenizer each):
  wiki: 32 windows x 2,048 tokens of the wikitext-2-raw-v1 TEST stream ("\n\n".join, as utils/data.get_wikitext2), window
        starts drawn without overlap by random.Random(0);
  gov:  16 windows x 8,192 tokens = utils/data.get_gov_report(seed=0, n_sample=16, seqlen=8192, split='test', min_seqlen=8192)
        (the pipeline's gov_report loader); the last 512 tokens are scored;
  json: 32 synthetic json_kv lookups of ~16K tokens (random 36-char UUID keys / values, random.Random(1000+i); the queried key
        sits at depth i/31 of the object), prompt ends with 'The value associated with the specified key is: "'.
cfgs.json: the 4 Qwen3 configurations (finals archs.csv rows 6 = 5.155:ours (s0le), 7 = 5.155:knap; E-0022 band_5.155_01,
band_5.762_00) and the Llama KIVI 2-bit / ThinK-64 config."""
import csv, hashlib, json, os, random, sys
import torch
from transformers import AutoTokenizer
from datasets import load_dataset

OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, '/NAS/SJ/actquant/search_tf5'); os.chdir('/NAS/SJ/actquant/search_tf5')
from utils.data import get_gov_report

MP = {'qwen3': '/SSD/huggingface/Qwen/Qwen3-8B', 'llama': '/SSD/huggingface/meta-llama/Llama-3.1-8B-Instruct'}
N_WIKI, WIKI_LEN, N_GOV, GOV_LEN, N_JSON, JSON_TOK = 32, 2048, 16, 8192, 32, 16000
man = {}
wtext = "\n\n".join(load_dataset('wikitext', 'wikitext-2-raw-v1', split='test')['text'])


def uuid(r):
    h = '%032x' % r.getrandbits(128)
    return f'{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:]}'


def json_kv(tok, i):
    r = random.Random(1000 + i)
    pairs = []
    head = 'Extract the value corresponding to the specified key in the JSON object below.\n\nJSON data:\n{'
    while True:
        pairs.append((uuid(r), uuid(r)))
        if len(pairs) % 50 == 0 and len(tok(head + ', '.join(f'"{k}": "{v}"' for k, v in pairs) + '}', add_special_tokens=False).input_ids) > JSON_TOK - 200:
            break
    qi = round(i / (N_JSON - 1) * (len(pairs) - 1))
    key, val = pairs[qi]
    body = head + ', '.join(f'"{k}": "{v}"' for k, v in pairs) + '}'
    prompt = body + f'\n\nKey: "{key}"\nThe value associated with the specified key is: "'
    ids = tok(prompt, return_tensors='pt').input_ids[0]
    return dict(ids=ids, key=key, answer=val, depth=qi / max(1, len(pairs) - 1), n_pairs=len(pairs), n_tokens=int(ids.numel()))


for name, path in MP.items():
    tok = AutoTokenizer.from_pretrained(path, use_fast=True)
    ids = tok(wtext, return_tensors='pt').input_ids[0]
    n_slots = ids.numel() // WIKI_LEN
    starts = sorted(random.Random(0).sample(range(n_slots), N_WIKI))
    wiki = torch.stack([ids[s * WIKI_LEN:(s + 1) * WIKI_LEN] for s in starts])
    gl = get_gov_report(seed=0, n_sample=N_GOV, tokenizer=tok, seqlen=GOV_LEN, split='test', min_seqlen=GOV_LEN)
    gov = torch.cat([b[0] for b in gl], 0)[:N_GOV, :GOV_LEN]
    js = [json_kv(tok, i) for i in range(N_JSON)]
    d = dict(wiki=wiki, wiki_starts=starts, gov=gov, json=js)
    torch.save(d, os.path.join(OUT, f'{name}.pt'))
    man[name] = dict(wiki=list(wiki.shape), gov=list(gov.shape), json_tokens=[j['n_tokens'] for j in js],
                     sha_wiki=hashlib.sha256(wiki.numpy().tobytes()).hexdigest(), sha_gov=hashlib.sha256(gov.numpy().tobytes()).hexdigest(),
                     sha_json=hashlib.sha256(b''.join(j['ids'].numpy().tobytes() for j in js)).hexdigest())
    print(name, json.dumps(man[name])[:400], flush=True)

# configurations
FIN = 'save/awq_table/2611101700_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_finals/archs.csv'
rows = {r['idx']: r for r in csv.DictReader(open(FIN))}
E22 = '/NAS/SJ/actquant/rloop/experiments/E-0022/results/cfgs'
band = {}
for f in os.listdir(E22):
    for c in json.load(open(os.path.join(E22, f))):
        band.setdefault(c['name'], c['arch'])
cfgs = {'qwen3': [dict(name='s0le6', who=rows['6']['who'], arch=json.loads(rows['6']['arch_json'])),
                  dict(name='knap7', who=rows['7']['who'], arch=json.loads(rows['7']['arch_json'])),
                  dict(name='band_5.155_01', who='E-0022', arch=band['band_5.155_01']),
                  dict(name='band_5.762_00', who='E-0022', arch=band['band_5.762_00'])],
        'llama': [dict(name='kivi2_think64', who='E-0045', arch={'q': {'w': {}, 'k': [[2, 128]] * 32, 'v': [[2, 128]] * 32},
                                                                  'p': {'k': [64] * 32, 'v': [0] * 32}})]}
json.dump(cfgs, open(os.path.join(OUT, 'cfgs.json'), 'w'))
man['cfgs'] = {m: [c['name'] for c in v] for m, v in cfgs.items()}
json.dump(man, open(os.path.join(OUT, 'manifest.json'), 'w'), indent=1)
print('PREP DONE', flush=True)
