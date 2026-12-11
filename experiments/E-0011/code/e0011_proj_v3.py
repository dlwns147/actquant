"""E-0011 (rloop, C-0039): answer-direction vs orthogonal error of the final post-norm hidden state at the decision position.
Same frozen benchmark-free manifest as E-0012 (generator copied verbatim below, checked against E-0012's manifest.json hashes):
201 base prompts (3 generator seeds x 67, interleaved so the first 32 are the pilot) x 4 orders (o0, reverse, 2 seeded perms).
Per arm: run the real cache path (prefill all but the last token, decode the last token), capture the output of the final RMSNorm
at that position (= input of lm_head) and save it (float32). The FP16 job additionally saves gold id, FP16's top-5 non-gold
competitor ids and the lm_head rows of gold+competitors, plus a repeat of order 0 (FP16-vs-itself known answer).
    python tests/rloop/e0011_proj.py --arm fp16 --out DIR [--smoke]
    python tests/rloop/e0011_proj.py --arm knap:5.155 --out DIR [--smoke]"""
import argparse, csv, hashlib, json, os, random, sys, time
ap = argparse.ArgumentParser(); ap.add_argument('--arm', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--smoke', action='store_true'); ap.add_argument('--manifest', default='/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0012/results/manifest.json')
a = ap.parse_args()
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

MAN = json.load(open(a.manifest)); LETTERS = MAN['letters']; VALUES = MAN['values']   # E-0012's frozen single-token vocabulary
BASE = []
for s in (0, 1, 2):
    for j in range(67):
        p = gen_prompt(s, j); O = orders(p, s, j); txts = [render(p, o) for o in O]
        for t in txts: assert gold_from_text(p, t) == p['gold']
        BASE.append(dict(seed=s, j=j, fam=p['fam'], gold=p['gold'], txts=txts, sha=[hashlib.sha256(t.encode()).hexdigest()[:16] for t in txts]))
BASE.sort(key=lambda b: (b['j'], b['seed']))
MP = MAN['prompts']; assert len(MP) == len(BASE)
for m_, b_ in zip(MP, BASE): assert (int(m_['seed']), int(m_['j']), m_['sha']) == (b_['seed'], b_['j'], b_['sha']), 'manifest mismatch with E-0012'
print(f'[e0011] {len(BASE)} base prompts x 4 orders, identical to E-0012 manifest', flush=True)
if a.smoke: BASE = BASE[:1]

import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from accelerate import Accelerator
from evaluator import LlamaEvaluator
from model.kv_rotation import enable_kv_rotation, self_test
from utils.func import process_dtype
from transformers import AutoTokenizer
m = 'Qwen3-8B'; pth = '/SSD/huggingface/Qwen'; T_ = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'
config = json.load(open('config/qwen3.json'))[m]; self_test(); enable_kv_rotation(parts='kv'); acc = Accelerator()
ev = LlamaEvaluator(config, accelerator=acc, device_map={'': 0}, model_id=f'{pth}/{m}', method={'w': ['awq_table'], 'kv': ['kivi', 'think']}, seqlen=4096, min_seqlen=8192, n_sample=128,
                    datasets=['chat:gov_report'], dtype=process_dtype('bfloat16'), bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
                    group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]}, residual_length=128, attn_sink=8,
                    k_quant_scheme='channel', v_quant_scheme='token', loss_func='jsd', last_tokens=512, awq_table=f'save/awq_table/{m}_w234_g128_pileval128x512_asym_bf16')
tok = AutoTokenizer.from_pretrained(f'{pth}/{m}', use_fast=True)
ARMS = {'knap': (f'save/awq_table/2611101700_{m}_{T_}_finals', {'4.548': '1', '5.155': '7', '5.357': '9', '5.762': '13'}),
        's0le': (f'save/awq_table/2611231600_{m}_{T_}_s0le', {'4.548': '0', '5.155': '3', '5.357': '4', '5.762': '6'})}
if a.arm == 'fp16':
    arch = json.loads(next(r for r in csv.DictReader(open('save/awq_table/2611050500_Qwen3-8B_axis_impact/archs.csv')) if r['axis'] == 'fp16')['arch_json'])
else:
    w, b = a.arm.split(':'); d, idx = ARMS[w][0], ARMS[w][1][b]
    row = next(r for r in csv.DictReader(open(d + '/archs.csv')) if r['idx'] == idx); assert row['budget'] == b, row['budget']
    print(f'[e0011] arm {a.arm}: {d} idx {idx} budget {row["budget"]}', flush=True); arch = json.loads(row['arch_json'])
def tid1(s):
    g = tok(' ' + s, add_special_tokens=False)['input_ids']; assert len(g) == 1, ('answer not single-token', s, g); return g[0]
BAD = [i for i, b in enumerate(BASE) if len(tok(' ' + b['gold'], add_special_tokens=False)['input_ids']) != 1]
print(f'[e0011] excluding {len(BAD)} base prompts whose gold is not a single token: {[(BASE[i]["seed"], BASE[i]["j"], BASE[i]["gold"]) for i in BAD]}', flush=True)
BASE = [b for i, b in enumerate(BASE) if i not in BAD]
mod = ev.sample(arch); mod.eval()
norm = [mm for n, mm in mod.named_modules() if n.endswith('model.norm')]; assert len(norm) == 1
head = mod.get_output_embeddings(); CAP = {}
norm[0].register_forward_hook(lambda mo, i, o: CAP.__setitem__('h', o[0, -1].detach().float().clone()))
@torch.no_grad()
def run(ids):
    x = torch.tensor([ids], device='cuda')
    try: pkv = mod(x[:, :-1], use_cache=True, logits_to_keep=1).past_key_values
    except TypeError: pkv = mod(x[:, :-1], use_cache=True, num_logits_to_keep=1).past_key_values
    lg = mod(x[:, -1:], past_key_values=pkv, use_cache=True).logits[0, -1].float(); del pkv
    h = CAP['h']; rel = float((head.weight.float() @ h - lg).norm() / lg.norm())   # hook = lm_head input check
    return h, lg, rel
os.makedirs(a.out, exist_ok=True); tag = a.arm.replace(':', '_'); N = len(BASE)
H = np.zeros((N, 4, 4096), np.float32); PRED = np.zeros((N, 4), np.int64); REL = np.zeros((N, 4)); NTOK = np.zeros((N, 4), np.int64)
if a.arm == 'fp16': GOLD = np.zeros(N, np.int64); COMP = np.zeros((N, 4, 5), np.int64); WROWS = np.zeros((N, 4, 6, 4096), np.float32); REP = np.zeros((N, 4096), np.float32)
t0 = time.time()
with torch.no_grad():
    for n, bp in enumerate(BASE):
        g = tid1(bp['gold'])
        for k, txt in enumerate(bp['txts']):
            ids = tok(txt, add_special_tokens=False)['input_ids']; h, lg, rel = run(ids)
            H[n, k] = h.cpu().numpy(); PRED[n, k] = int(lg.argmax()); REL[n, k] = rel; NTOK[n, k] = len(ids)
            if a.arm == 'fp16':
                lg2 = lg.clone(); lg2[g] = -float('inf'); c = torch.topk(lg2, 5).indices
                COMP[n, k] = c.cpu().numpy(); WROWS[n, k] = head.weight[torch.cat([torch.tensor([g], device=c.device), c])].float().cpu().numpy()
        if a.arm == 'fp16':
            GOLD[n] = g; REP[n] = run(tok(bp['txts'][0], add_special_tokens=False)['input_ids'])[0].cpu().numpy()
        torch.cuda.empty_cache()
        if n % 20 == 0 or a.smoke: print(f'[e0011] {a.arm} {n + 1}/{N} {time.time() - t0:.0f}s ntok {NTOK[n].tolist()} rel {REL[n].max():.2e} acc {(PRED[n] == g).mean()}', flush=True)
extra = dict(GOLD=GOLD, COMP=COMP, WROWS=WROWS, REP=REP) if a.arm == 'fp16' else {}
np.savez(f'{a.out}/{tag}.npz', H=H, PRED=PRED, REL=REL, NTOK=NTOK, seed=np.array([b['seed'] for b in BASE]), j=np.array([b['j'] for b in BASE]),
         fam=np.array([b['fam'] for b in BASE]), sha=np.array([b['sha'] for b in BASE]), **extra)
print(f'[e0011] {a.arm} done {N} prompts in {time.time() - t0:.0f}s; max hook rel err {REL.max():.2e}', flush=True)
