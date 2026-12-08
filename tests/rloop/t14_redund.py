"""T14 / E-0026 (rloop): does a second gold copy reverse a cache-lean vs weight-lean ranking at 5.155 GiB?
UUID key-value records (~16K tokens). Conditions per base item: S_early (gold in early slot, distractor in late slot), S_late (reverse),
R (gold in both slots). Prompts differ only inside the two slots; the distractor record has the same token length as the gold record.
Greedy decode <= 48 tokens through the real cache path + teacher-forced gold-span log-probability (value tokens).
    python tests/rloop/t14_redund.py --arm fp16|W_lean|KVq_lean|all --n 400 --out X.jsonl [--smoke] [--check-inputs]"""
import argparse, hashlib, json, os, random, re, sys, time, uuid
ap = argparse.ArgumentParser(); ap.add_argument('--arm', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--n', type=int, default=400); ap.add_argument('--smoke', action='store_true'); ap.add_argument('--check-inputs', action='store_true')
ap.add_argument('--rung', default='A', choices=['A', 'B']); ap.add_argument('--plan-only', action='store_true'); ap.add_argument('--plan-out', default=None)
a = ap.parse_args()
MP = '/SSD/huggingface/Qwen/Qwen3-8B'; AWQ = 'save/awq_table/Qwen3-8B_w234_g128_pileval128x512_asym_bf16'
RUNGS = {'A': (5.155, 2, 3), 'B': (5.762, 3, 4)}   # rung -> (cap GiB, low weight bits, high weight bits)
CAP_GIB, WLO, WHI = RUNGS[a.rung]; MAXNEW = 48; MAXTOK = 16384; TARGET = 16200
if a.check_inputs:
    for p in [MP, AWQ, 'config/qwen3.json', 'tests/rloop/e0012_shuffle.py', 'tests/rloop/e0013_frame.py',
              '/NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl', '/NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl']:
        assert os.path.exists(p), ('missing input', p)
    print('[t14] inputs ok', flush=True)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import e0013_frame as F
N = 1 if a.smoke else a.n
ITEMS = [(s, j) for j in range(100) for s in range(4)][:N]
cfg = F.load_cfg()
def memory_of(nw, kvb, lo, hi):
    idx = {round(i * 36 / nw + 36 / (2 * nw) - 0.5) for i in range(nw)} if nw else set()
    assert len(idx) == nw, (nw, idx)
    w = {lin: [hi if l in idx else lo for l in range(36)] for lin in cfg['linear']}
    arch = {'p': {'k': [0] * 36, 'v': [0] * 36}, 'q': {'k': [[kvb, 128]] * 36, 'v': [[kvb, 128]] * 36, 'w': w}}
    return arch, F.memory(cfg, arch), sorted(idx)
def build_arm(name, rung):
    capg, lo, hi = RUNGS[rung]; kvb = 4 if name == 'W_lean' else 2; cap = F.budget_bytes(capg); best = None
    for nw in range(37):
        try: arch, m, idx = memory_of(nw, kvb, lo, hi)
        except AssertionError: continue
        if m <= cap: best = (arch, m, nw, idx)
    assert best is not None, 'all-low-bit base exceeds cap'
    arch, m, nw, idx = best; assert cap - int(0.05 * 2 ** 30) <= m <= cap, ('outside band', name, rung, m, cap)   # sanity (c)
    return arch, m, nw, idx
PLAN = {}
for rg in RUNGS:
    for nm in ('W_lean', 'KVq_lean'):
        arch, m, nw, idx = build_arm(nm, rg); capb = F.budget_bytes(RUNGS[rg][0])
        PLAN.setdefault(rg, {})[nm] = dict(k_bits=arch['q']['k'][0][0], v_bits=arch['q']['v'][0][0], group=128, weight_low=RUNGS[rg][1], weight_high=RUNGS[rg][2], n_raised=nw, raised_layers=idx,
            arch_mem_bytes=m, gib=m / 2 ** 30, cap_bytes=capb, cap_gib=RUNGS[rg][0], slack_bytes=capb - m, slack_gib=(capb - m) / 2 ** 30,
            arch_hash=hashlib.sha256(json.dumps(arch, sort_keys=True).encode()).hexdigest()[:16])
        print(f'[t14] rung {rg} {nm}: {m} bytes ({m / 2 ** 30:.4f} GiB), {nw} layers at {RUNGS[rg][2]}-bit weights, cap {capb}', flush=True)
plan_path = a.plan_out or os.path.join(os.path.dirname(os.path.abspath(a.out)), 'plan.json')
os.makedirs(os.path.dirname(os.path.abspath(plan_path)), exist_ok=True); json.dump(PLAN, open(plan_path, 'w'), indent=1)
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
if a.plan_only: print('[t14] plan written', plan_path, flush=True); sys.exit(0)
ARCH = {nm: PLAN[a.rung][nm] for nm in PLAN[a.rung]}
ARCHFULL = {nm: build_arm(nm, a.rung) for nm in ('W_lean', 'KVq_lean')}
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(MP, use_fast=True)
UU = re.compile(r'[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}')
def parse(txt):
    m = UU.match(txt.strip()); return m.group(0) if m else None
assert parse(' 12345678-1234-4234-8234-123456789abc\n') == '12345678-1234-4234-8234-123456789abc'
assert parse(' 12345678-1234-4234-8234-12345678gabc') is None                      # sanity (d): known accepted, corrupted rejected
ntok = lambda s: len(tok(s, add_special_tokens=False)['input_ids'])
HEAD = 'Below is a list of key-value records. Answer the question with the value only.\n\n'

def gen_item(seed, j):
    r = random.Random(f't14|{seed}|{j}'); u = lambda: str(uuid.UUID(int=r.getrandbits(128), version=4))
    rec = lambda k, v: f'Key: {k}  Value: {v}'
    gk, gv = u(), u(); gold = rec(gk, gv); lg = ntok('\n' + gold + '\n')
    while True:
        dk, dv = u(), u(); dist = rec(dk, dv)
        if ntok('\n' + dist + '\n') == lg: break
    fill = []; tot = ntok(HEAD) + 2 * lg + 40
    while True:
        k, v = u(), u(); t = rec(k, v); c = ntok('\n' + t + '\n')
        if tot + c > TARGET: break
        fill.append(t); tot += c
    n = len(fill); e, l = n // 10, (9 * n) // 10
    query = f'\n\nQuestion: What is the value for key {gk}?\nAnswer:'
    conds = {}
    for cond, (se, sl) in dict(S_early=(gold, dist), S_late=(dist, gold), R=(gold, gold)).items():
        recs = fill[:e] + [se] + fill[e:l] + [sl] + fill[l:]
        conds[cond] = HEAD + '\n'.join(recs) + query
    # prompts must differ only in the two slots; equal token length; gold asserted from rendered text
    enc = {c: tok(t, add_special_tokens=False, return_offsets_mapping=True) for c, t in conds.items()}
    lens = {len(x['input_ids']) for x in enc.values()}; assert len(lens) == 1, ('token length differs', lens)
    nt = lens.pop(); assert nt + MAXNEW <= MAXTOK, ('does not fit', nt)
    out = {}
    for c, t in conds.items():
        q = t.rsplit('What is the value for key ', 1)[1].split('?')[0]; assert q == gk
        hits = re.findall(r'Key: ' + re.escape(q) + r'  Value: (' + UU.pattern + ')', t)
        assert hits == ([gv, gv] if c == 'R' else [gv]), ('gold not unique/recomputed', c, hits)
        assert t.count(dk) == (0 if c == 'R' else 1)
        # slot token offsets: first token starting inside each slot record
        offs = enc[c]['offset_mapping']; s1 = t.index(se_ := (gold if c != 'S_late' else dist)); s2 = t.rindex(gold if c != 'S_early' else dist)
        st = lambda ch: next(i for i, (x, y) in enumerate(offs) if x >= ch)
        out[c] = dict(text=t, ids=enc[c]['input_ids'], slot_offsets=[st(s1), st(s2)], prompt_hash=hashlib.sha256(t.encode()).hexdigest()[:16])
    return dict(item_id=f'{seed}-{j}', seed=seed, j=j, gold=gv, conds=out, n_tok=nt, gold_ids=tok(' ' + gv, add_special_tokens=False)['input_ids'])


import torch
def run_arm(arm):
    done = set(); rung_tag = 'none' if arm == 'fp16' else a.rung
    if os.path.exists(a.out):
        for l in open(a.out):
            d = json.loads(l)
            if d['arm'] == arm and d.get('rung') == rung_tag: done.add((d['item_id'], d['cond']))
    if arm == 'fp16':
        from transformers import AutoModelForCausalLM
        mod = AutoModelForCausalLM.from_pretrained(MP, torch_dtype=torch.bfloat16, device_map={'': 0}); mod.eval()
        mem = sum(p.numel() * p.element_size() for p in mod.parameters()); ahash = 'fp16'
    else:
        import numpy as np
        from accelerate import Accelerator
        from evaluator import LlamaEvaluator
        from model.kv_rotation import enable_kv_rotation, self_test
        from utils.func import process_dtype
        config = json.load(open('config/qwen3.json'))['Qwen3-8B']; self_test(); enable_kv_rotation(parts='kv'); acc = Accelerator()
        ev = LlamaEvaluator(config, accelerator=acc, device_map={'': 0}, model_id=MP, method={'w': ['awq_table'], 'kv': ['kivi', 'think']}, seqlen=4096, min_seqlen=8192, n_sample=128,
                            datasets=['chat:gov_report'], dtype=process_dtype('bfloat16'), bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
                            group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]}, residual_length=128, attn_sink=8,
                            k_quant_scheme='channel', v_quant_scheme='token', loss_func='jsd', last_tokens=512, awq_table=AWQ)
        arch, mem = ARCHFULL[arm][0], ARCHFULL[arm][1]; ahash = hashlib.sha256(json.dumps(arch, sort_keys=True).encode()).hexdigest()[:16]
        mod = ev.sample(arch); mod.eval()
    @torch.no_grad()
    def prefill(ids):
        x = torch.tensor([ids], device='cuda')
        try: pkv = mod(x[:, :-1], use_cache=True, logits_to_keep=1).past_key_values
        except TypeError: pkv = mod(x[:, :-1], use_cache=True, num_logits_to_keep=1).past_key_values
        return pkv, x[:, -1:]
    @torch.no_grad()
    def step(pkv, t):
        return torch.log_softmax(mod(t, past_key_values=pkv, use_cache=True).logits[0, -1].float(), -1)
    @torch.no_grad()
    def decode(ids, gold_ids):
        pkv, last = prefill(ids); gen, lps = [], []; t = last
        for _ in range(MAXNEW):
            lp = step(pkv, t); g = int(lp.argmax()); gen.append(g); lps.append(float(lp[g]))
            txt = tok.decode(gen)
            if g == tok.eos_token_id or '\n' in txt or g == tok.convert_tokens_to_ids('<|im_end|>'): break
            t = torch.tensor([[g]], device='cuda')
        del pkv
        if gen[:len(gold_ids)] == gold_ids: tf = sum(lps[:len(gold_ids)])
        else:
            pkv, t = prefill(ids); tf = 0.0
            for gi in gold_ids:
                lp = step(pkv, t); tf += float(lp[gi]); t = torch.tensor([[gi]], device='cuda')
            del pkv
        return tok.decode(gen), tf, gen
    t0 = time.time(); n = 0
    with open(a.out, 'a') as fo:
        for (s, j) in ITEMS:
            it = gen_item(s, j)
            for c, d in it['conds'].items():
                if (it['item_id'], c) in done: continue
                txt, tf, gen = decode(d['ids'], it['gold_ids']); p = parse(txt); body = txt.split('\n')[0].strip()
                pre = next((i for i in range(min(len(body), len(it['gold']))) if body[i] != it['gold'][i]), min(len(body), len(it['gold'])))
                rec = dict(arm=arm, rung=rung_tag, cond=c, item_id=it['item_id'], seed=s, j=j, n_tok=it['n_tok'], slot_offsets=d['slot_offsets'], gold_lp_span=tf, n_gold_tok=len(it['gold_ids']),
                           pred_text=txt, exact=int(p == it['gold']), prefix_correct_chars=pre, arch_mem_bytes=mem, arch_hash=ahash, prompt_hash=d['prompt_hash'])
                fo.write(json.dumps(rec) + '\n'); fo.flush(); n += 1
                if a.smoke or n % 30 == 0: print(f'[t14] {arm} {n} rows {time.time() - t0:.0f}s last {c} exact={rec["exact"]} lp={tf:.3f} pred={txt!r}', flush=True)
            torch.cuda.empty_cache()
        if arm == 'fp16' and len(ITEMS) >= 5:        # sanity (e): rerun 5 items under R, log-probs must be identical
            for (s, j) in ITEMS[:5]:
                it = gen_item(s, j); d = it['conds']['R']; txt, tf, _ = decode(d['ids'], it['gold_ids'])
                fo.write(json.dumps(dict(arm=arm, rung=rung_tag, cond='R_rep', item_id=it['item_id'], seed=s, j=j, n_tok=it['n_tok'], slot_offsets=d['slot_offsets'], gold_lp_span=tf, pred_text=txt,
                                         exact=int(parse(txt) == it['gold']), prefix_correct_chars=-1, arch_mem_bytes=mem, arch_hash=ahash, prompt_hash=d['prompt_hash'])) + '\n')
    print(f'[t14] {arm} done {n} rows in {time.time() - t0:.0f}s', flush=True)
    del mod; torch.cuda.empty_cache()
for arm in (['fp16', 'W_lean', 'KVq_lean'] if a.arm == 'all' else [a.arm]):
    run_arm(arm)
