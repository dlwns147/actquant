"""E-0012 (rloop, C-0042): answer agreement under answer-preserving shuffles. Benchmark-free synthetic prompts only.
Two families with single-token answers:
  cls : in-context classification. 8 semantic categories, each mapped to a random single-letter label per prompt; 8 demos per
        category (64 demos); the query word is a held-out member of one category. Shuffle = demo order.
  kv  : document retrieval. 240 records "Record NNNN: the code word is W."; the query asks one record. Shuffle = record order.
Orders per base prompt: o0 generator order, o1 its reverse (counterbalanced), o2/o3 seeded random permutations; o0 is decoded twice
(identical-order repeatability). Answer = argmax next token after the prompt, computed through the real cache path (prefill all
but the last prompt token, then the last token attends to the arm's quantized / pruned cache), greedy.
    python tests/rloop/e0012_shuffle.py --arm knap:4.548 --out X.jsonl [--n_per_seed 67] [--smoke]
    python tests/rloop/e0012_shuffle.py --manifest_only --out manifest.json   (no GPU; generator + gold invariance check)"""
import argparse, csv, hashlib, json, os, random, sys, time
ap = argparse.ArgumentParser(); ap.add_argument('--arm'); ap.add_argument('--out', required=True)
ap.add_argument('--seeds', default='0,1,2'); ap.add_argument('--n_per_seed', type=int, default=67); ap.add_argument('--smoke', action='store_true')
ap.add_argument('--manifest_only', action='store_true'); a = ap.parse_args()

CATS = {
 'animal': 'dog cat horse cow sheep goat tiger lion bear wolf fox rabbit deer monkey zebra camel donkey mouse elephant giraffe'.split(),
 'fruit': 'apple banana orange grape lemon cherry peach pear plum mango melon kiwi lime apricot papaya coconut fig guava berry date'.split(),
 'color': 'red blue green yellow purple orange pink brown black white gray violet indigo maroon teal navy beige crimson cyan magenta'.split(),
 'tool': 'hammer wrench saw drill chisel pliers screwdriver shovel rake axe file clamp level ladder knife scissors spanner trowel hoe mallet'.split(),
 'country': 'France Germany Spain Italy Japan China India Brazil Canada Mexico Egypt Kenya Norway Sweden Peru Chile Greece Turkey Poland Ireland'.split(),
 'body': 'arm leg hand foot head neck knee elbow shoulder finger toe ankle wrist chin nose ear eye lip tongue thumb'.split(),
 'vehicle': 'car bus truck train bicycle motorcycle boat ship plane tram van taxi scooter subway helicopter tractor yacht canoe jeep wagon'.split(),
 'instrument': 'piano guitar violin drum flute trumpet cello harp saxophone clarinet banjo tuba oboe organ accordion ukulele trombone harmonica xylophone bagpipe'.split(),
}
CATS['color'] = [w for w in CATS['color'] if w != 'orange']                     # 'orange' is also a fruit: keep categories disjoint
LETTERS = list('ABCDEFGHJKLMNPQRSTUVWXYZ')
VALUES = ('apple river stone cloud tiger candle mirror garden silver forest window rocket violin pepper castle ocean ladder pencil '
          'bridge planet copper falcon harbor jacket lemon marble needle orbit pillow quartz rabbit saddle tunnel velvet wagon anchor '
          'basket cactus dragon engine feather glacier hammer island jungle kettle lantern meadow nickel oyster parrot rubber shadow '
          'spider thunder tomato wallet button carpet desert eagle fabric guitar helmet iron jewel kitchen lizard magnet napkin '
          'onion palace puzzle radar salmon ticket umbrella valley walnut yogurt zebra').split()

# answers must be single tokens after a space under the Qwen3 tokenizer: filter the vocabularies before any prompt is generated
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('/SSD/huggingface/Qwen/Qwen3-8B', use_fast=True)
_one = lambda s: len(tok(' ' + s, add_special_tokens=False)['input_ids']) == 1
LETTERS = [x for x in LETTERS if _one(x)]; VALUES = [x for x in VALUES if _one(x)]
assert len(LETTERS) >= 8 and len(VALUES) >= 40, (len(LETTERS), len(VALUES))
print(f'[e0012] single-token vocab: {len(LETTERS)} letters, {len(VALUES)} code words', flush=True)

def gen_prompt(seed, j):
    """deterministic base prompt (family, items, gold); items is the list that shuffles permute."""
    r = random.Random(f'e0012|{seed}|{j}'); fam = 'cls' if j % 2 == 0 else 'kv'
    if fam == 'cls':
        cats = sorted(CATS); labs = r.sample(LETTERS, len(cats)); cmap = dict(zip(cats, labs))
        qcat = r.choice(cats); items = []; held = None
        for c in cats:
            ws = r.sample(CATS[c], 9 if c == qcat else 8)
            if c == qcat: held, ws = ws[0], ws[1:]
            items += [f'Word: {w}\nLabel: {cmap[c]}' for w in ws]
        r.shuffle(items)
        return dict(fam='cls', items=items, query=f'Word: {held}\nLabel:', gold=cmap[qcat], meta=dict(cmap=cmap, qcat=qcat, held=held))
    ids = r.sample(range(1000, 10000), 240); vals = [r.choice(VALUES) for _ in ids]; t = r.randrange(240)
    items = [f'Record {i}: the code word is {v}.' for i, v in zip(ids, vals)]
    return dict(fam='kv', items=items, query=f'Question: What is the code word in Record {ids[t]}?\nAnswer:', gold=vals[t], meta=dict(key=ids[t]))

HEAD = {'cls': 'Each word below is labelled with the letter of its category. Label the last word the same way.\n\n',
        'kv': 'Below is a list of records. Answer the question with the code word only.\n\n'}
def render(p, order): return HEAD[p['fam']] + '\n\n'.join(p['items'][k] for k in order) + '\n\n' + p['query']
def orders(p, seed, j):
    n = len(p['items']); r = random.Random(f'ord|{seed}|{j}'); o0 = list(range(n)); o2 = o0[:]; r.shuffle(o2); o3 = o0[:]; r.shuffle(o3)
    return [o0, o0[::-1], o2, o3]
def gold_from_text(p, txt):
    """recompute the gold from the rendered (permuted) prompt alone: answer invariance check."""
    if p['fam'] == 'cls':
        held = txt.rsplit('Word: ', 1)[1].split('\n')[0]; qcat = next(c for c in CATS if held in CATS[c])
        lab = {}
        for blk in txt.split('\n\n'):
            if blk.startswith('Word: ') and '\nLabel: ' in blk:
                w, l = blk[6:].split('\nLabel: '); lab.setdefault(next(c for c in CATS if w in CATS[c]), set()).add(l)
        assert len(lab[qcat]) == 1; return lab[qcat].pop()
    key = txt.rsplit('in Record ', 1)[1].split('?')[0]; hits = [b for b in txt.split('\n\n') if b.startswith(f'Record {key}:')]
    assert len(hits) == 1; return hits[0].split('code word is ')[1].rstrip('.')

SEEDS = [int(s) for s in a.seeds.split(',')]
BASE = []
for s in SEEDS:
    for j in range(a.n_per_seed):
        p = gen_prompt(s, j); O = orders(p, s, j); txts = [render(p, o) for o in O]
        for t in txts: assert gold_from_text(p, t) == p['gold'], ('gold not invariant', s, j)
        assert len({hashlib.sha256(t.encode()).hexdigest() for t in txts}) == 4, ('orders not distinct', s, j)
        BASE.append(dict(seed=s, j=j, fam=p['fam'], gold=p['gold'], txts=txts, sha=[hashlib.sha256(t.encode()).hexdigest()[:16] for t in txts]))
# interleave seeds so that any prefix (e.g. the 32-prompt pilot) spans all three seeds
BASE.sort(key=lambda b: (b['j'], b['seed']))
if a.smoke: BASE = BASE[:2]
print(f'[e0012] {len(BASE)} base prompts x 4 orders; gold invariance verified on all rendered orders', flush=True)
if a.manifest_only:
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(dict(letters=LETTERS, values=VALUES, prompts=[{k: v for k, v in b.items() if k != 'txts'} | dict(text_o0=b['txts'][0]) for b in BASE]), open(a.out, 'w')); sys.exit(0)

import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from accelerate import Accelerator
from evaluator import LlamaEvaluator
from model.kv_rotation import enable_kv_rotation, self_test
from utils.func import process_dtype
m = 'Qwen3-8B'; pth = '/SSD/huggingface/Qwen'; T_ = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'
config = json.load(open('config/qwen3.json'))[m]; self_test(); enable_kv_rotation(parts='kv'); acc = Accelerator()
ev = LlamaEvaluator(config, accelerator=acc, device_map={'': 0}, model_id=f'{pth}/{m}', method={'w': ['awq_table'], 'kv': ['kivi', 'think']}, seqlen=4096, min_seqlen=8192, n_sample=128,
                    datasets=['chat:gov_report'], dtype=process_dtype('bfloat16'), bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
                    group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]}, residual_length=128, attn_sink=8,
                    k_quant_scheme='channel', v_quant_scheme='token', loss_func='jsd', last_tokens=512, awq_table=f'save/awq_table/{m}_w234_g128_pileval128x512_asym_bf16')
ARMS = {'knap': (f'save/awq_table/2611101700_{m}_{T_}_finals', {'4.548': '1', '5.155': '7', '5.357': '9', '5.762': '13'}),
        's0le': (f'save/awq_table/2611231600_{m}_{T_}_s0le', {'4.548': '0', '5.155': '3', '5.357': '4', '5.762': '6'})}
w, b = a.arm.split(':'); d, idx = ARMS[w][0], ARMS[w][1][b]
row = next(r for r in csv.DictReader(open(d + '/archs.csv')) if r['idx'] == idx); assert row['budget'] == b, row['budget']
print(f'[e0012] arm {a.arm}: {d} idx {idx} {({k: v for k, v in row.items() if k != "arch_json"})}', flush=True)
def tid1(s):
    g = tok(' ' + s, add_special_tokens=False)['input_ids']; assert len(g) == 1, ('answer not single-token', s, g); return g[0]
for L_ in LETTERS: tid1(L_)
for v in VALUES: tid1(v)
mod = ev.sample(json.loads(row['arch_json'])); mod.eval()
@torch.no_grad()
def answer(ids):
    x = torch.tensor([ids], device='cuda')
    try: pkv = mod(x[:, :-1], use_cache=True, logits_to_keep=1).past_key_values
    except TypeError: pkv = mod(x[:, :-1], use_cache=True, num_logits_to_keep=1).past_key_values
    lg = mod(x[:, -1:], past_key_values=pkv, use_cache=True).logits[0, -1].float(); del pkv
    lp = torch.log_softmax(lg, -1); top = torch.topk(lp, 2)
    return int(top.indices[0]), float(top.values[0] - top.values[1]), lp
done = {(json.loads(l)['seed'], json.loads(l)['j']) for l in open(a.out)} if os.path.exists(a.out) else set()
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
t0 = time.time(); n = 0
with open(a.out, 'a') as fo, torch.no_grad():
    for bp in BASE:
        if (bp['seed'], bp['j']) in done: continue
        g = tid1(bp['gold']); rec = dict(arm=a.arm, seed=bp['seed'], j=bp['j'], fam=bp['fam'], gold=bp['gold'], gold_id=g, sha=bp['sha'], orders=[])
        for k, txt in enumerate(bp['txts'] + [bp['txts'][0]]):           # index 4 = identical repeat of order 0
            ids = tok(txt, add_special_tokens=False)['input_ids']; p, mg, lp = answer(ids)
            rec['orders'].append(dict(k=k, n_tok=len(ids), pred_id=p, pred=tok.decode([p]), ok=int(p == g), margin=mg, gold_lp=float(lp[g])))
        fo.write(json.dumps(rec) + '\n'); fo.flush(); n += 1; torch.cuda.empty_cache()
        if n % 20 == 0 or a.smoke: print(f'[e0012] {a.arm} {n} prompts, {time.time() - t0:.0f} s; last {[(o["pred"], o["ok"]) for o in rec["orders"]]}', flush=True)
print(f'[e0012] {a.arm} done {n} prompts in {time.time() - t0:.0f} s', flush=True)
