"""E-0028 fix round 3 (e0028_swap4): DESTINATION-AWARE frozen donors. Per layer, in the quantizer's Hadamard-rotated basis of the FP16
model's post-RoPE keys: start from the answer block with its 8 filler slots removed (the slots the "together" swap overwrites, the same
evenly spaced non-gold-record slots the wrapper uses), keep per-(head, channel) block max M and min m, and pick 8 donors greedily; each step
takes the candidate t maximizing the marginal gain sum_{h,c} [max(M, x_t) - min(m, x_t)] - (M - m) of the answer-block range after the
proposed swap, then folds x_t into M, m. Candidates: non-sink quantized tokens outside the gold record and outside the answer block (a token
already in the answer block cannot be swapped in). Ties: stable sort, lower index. Donors are shared by all KV heads and frozen in --donors.
--- e0028_swap3 docstring ---
E-0028 fix round 2 (e0028_swap3): as e0028_swap2.py, but the frozen donor score is now a deterministic channel-RANGE CONTRIBUTION in
the quantizer's basis: FP16-model post-RoPE keys are rotated by the same Hadamard basis the KIVI key quantizer uses, cut into the same
128-token blocks, and score_t = sum over KV heads h and channels c of how much token t alone widens its own block's max-minus-min range
(max - second max if t is the block max of (h,c), second min - min if it is the block min, else 0). That is exactly t's contribution to the
mean block range used by the exposure metric. Top 8 per layer (stable sort, ties to lower index), shared by all heads, frozen in --donors.
--- e0028_swap2 docstring ---
E-0028 fix round 1 (e0028_swap2): same as e0028_swap.py except the donor selector, which now follows the prereg:
per item and per LAYER (shared by all KV heads), the 8 non-sink quantized prompt tokens outside the gold record whose FP16-model keys
(post-RoPE, unrotated, as written to the cache) stretch a per-channel key range the most, score_t = max over KV heads h and channels c of
|k[h,t,c] - median_t' k[h,t',c]| (absolute, not normalized). Donors are computed ONCE from the FP16 model (--arm donors) and frozen in
a donors file that both quantized arms and both swap layouts read. Donors already inside the destination block stay in place; the
others are swapped with evenly spaced destination-block slots outside the gold record and outside the donor set.
--- original docstring ---
E-0028 (rloop T15, E-T15a): packing-swap reversal screen for one byte-matched allocation pair on Qwen3-8B at 16K tokens, 5.762 GiB.
Prompt (tokens, positions, values) fixed; only the key-to-quantization-block assignment changes. Inside the repository's fake-quant KIVI
cache (KIVIFakeCache._fake_quant_k_excl_sink, the default packing=False path, Hadamard-rotated K), per layer and KV head the 8 prompt tokens
outside the gold record with the largest robust per-channel key deviation (rotated basis = what the quantizer sees) are swapped with
8 filler slots of the gold value's 128-token block ("together") or of a block 3 blocks away ("apart"); the block is quantized in the
swapped layout and the reconstructed keys are written back to their original token indices before attention. "native" = no swap.
Arms: key_rich (K4 V4, 3-bit weights + spaced 4-bit upgrades) and key_lean (K2 V4, more upgrades), both <= cap and byte-matched; fp16.
json_kv items regenerated in HELMET's json_kv format (data.py load_json_kv: indent-4 JSON, 2 demos) from a new seed.
    python tests/rloop/e0028_swap.py --arm key_rich|key_lean|fp16 --start 0 --n 100 --layouts native,apart,together --out X.jsonl [--sanity]"""
import argparse, glob, hashlib, json, os, random, re, sys, time, uuid
ap = argparse.ArgumentParser(); ap.add_argument('--arm', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--start', type=int, default=0); ap.add_argument('--n', type=int, default=100)
ap.add_argument('--layouts', default='native,apart,together'); ap.add_argument('--sanity', action='store_true'); ap.add_argument('--plan-only', action='store_true'); ap.add_argument('--donors', required=True)
a = ap.parse_args()
MP = '/SSD/huggingface/Qwen/Qwen3-8B'; AWQ = 'save/awq_table/Qwen3-8B_w234_g128_pileval128x512_asym_bf16'
CAP_GIB, WLO, WHI, VBITS, GS = 5.762, 3, 4, 4, 128; MAXNEW = 64; MAXTOK = 16384; TARGET = 16250; NSW = 8; SINKQ = 128; APART = 3
LAYOUTS = a.layouts.split(',')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import e0013_frame as F
cfg = F.load_cfg(); L = 36
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)

# ---------------- allocations: deterministic spaced per-linear upgrades, longest prefix that fits the cap ----------------
def vdc(n):                                          # van der Corput order of layers 0..n-1 (evenly spread prefixes)
    def r(i):
        x, d, b = 0.0, 1.0, i
        while b: d /= 2; x += d * (b & 1); b >>= 1
        return x
    return sorted(range(n), key=r)
ORDER = [(l, lin) for lin in cfg['linear'] for l in vdc(L)]
def build_arm(name):
    kb = {'key_rich': 4, 'key_lean': 2}[name]; cap = F.budget_bytes(CAP_GIB)
    w = {lin: [WLO] * L for lin in cfg['linear']}
    arch = {'p': {'k': [0] * L, 'v': [0] * L}, 'q': {'k': [[kb, GS]] * L, 'v': [[VBITS, GS]] * L, 'w': w}}
    assert F.memory(cfg, arch) <= cap, ('base exceeds cap', name); n_up = 0
    for (l, lin) in ORDER:
        w[lin][l] = WHI
        if F.memory(cfg, arch) > cap: w[lin][l] = WLO; break
        n_up += 1
    m = F.memory(cfg, arch)
    return arch, m, n_up
PLAN = {}
for nm in ('key_rich', 'key_lean'):
    arch, m, n_up = build_arm(nm)
    PLAN[nm] = dict(k_bits=arch['q']['k'][0][0], v_bits=VBITS, group=GS, weight_low=WLO, weight_high=WHI, n_linear_upgrades=n_up,
                    memory_bytes=m, memory_gib=m / 2 ** 30, cap_gib=CAP_GIB, cap_bytes=F.budget_bytes(CAP_GIB),
                    config_hash=hashlib.sha256(json.dumps(arch, sort_keys=True).encode()).hexdigest()[:16], arch=arch)
d_gib = abs(PLAN['key_rich']['memory_gib'] - PLAN['key_lean']['memory_gib'])
SAN = dict(byte_match_gib=d_gib, byte_match_ok=bool(d_gib <= 0.02 and all(PLAN[k]['memory_bytes'] <= PLAN[k]['cap_bytes'] for k in PLAN)))
print(f'[e0028] plan: ' + '; '.join(f"{k} K{v['k_bits']}V{v['v_bits']} {v['n_linear_upgrades']} upgrades {v['memory_gib']:.4f} GiB" for k, v in PLAN.items())
      + f' | diff {d_gib:.4f} GiB ok={SAN["byte_match_ok"]}', flush=True)
json.dump(dict(plan=PLAN, sanity4=SAN), open(os.path.join(os.path.dirname(os.path.abspath(a.out)), 'plan.json'), 'w'), indent=1)
assert SAN['byte_match_ok'], 'sanity 4 (byte match) failed'
if a.plan_only: sys.exit(0)

# ---------------- items: HELMET json_kv format, fresh seed ----------------
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(MP, use_fast=True)
UU = re.compile(r'[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}')
def parse(txt):
    m = UU.search(txt.split('\n')[0]); return m.group(0) if m else None
assert parse(' 12345678-1234-4234-8234-123456789abc\n') == '12345678-1234-4234-8234-123456789abc' and parse(' 12345678-1234-4234-8234-12345678gabc') is None
HELMET_VALUES = set()
for f in glob.glob('/NAS/SJ/HELMET/data/json_kv/*.jsonl'):
    for l in open(f):
        d = json.loads(l); HELMET_VALUES.add(d['answer']); HELMET_VALUES.update(UU.findall(d['context']))
print(f'[e0028] HELMET json_kv uuids loaded for disjointness check: {len(HELMET_VALUES)}', flush=True)

def gen_item(j):
    r = random.Random(f'e0028|json_kv|{j}'); u = lambda: str(uuid.UUID(int=r.getrandbits(128), version=4))
    demos = [(u(), u()) for _ in range(2)]
    dtxt = '\n\n'.join(f'Key: {k}\nCorresponding value: {v}' for k, v in demos) + '\n\n'
    pool = [(u(), u()) for _ in range(800)]
    def render(kv, gi):
        ctx = 'JSON data:\n' + json.dumps(dict(kv), indent=4)
        return ctx + f'\n\nExtract the value corresponding to the specified key in the JSON object below.\n\n{dtxt}Key: {kv[gi][0]}\nCorresponding value:'
    ntk = lambda m: len(tok(render(pool[:m], 0), add_special_tokens=False)['input_ids'])
    lo, hi = 1, len(pool); assert ntk(hi) > TARGET
    while lo < hi:                                    # largest record count with prompt <= TARGET tokens (binary search)
        mid = (lo + hi + 1) // 2
        if ntk(mid) <= TARGET: lo = mid
        else: hi = mid - 1
    kvs = pool[:lo - 1]                               # one record of slack for the question key's length
    gi0 = r.randrange(len(kvs) // 5, (4 * len(kvs)) // 5)
    for shift in range(0, 400):                       # move the gold record (fixed contents) until its value sits in ONE block, far from edges
        gi = gi0 + shift; assert gi < len(kvs) - 1
        kv = list(kvs); gk, gv = kv[gi]
        t = render(kv, gi); enc = tok(t, add_special_tokens=False, return_offsets_mapping=True); ids = enc['input_ids']; offs = enc['offset_mapping']
        T = len(ids) - 1; Tq = T - T % GS; nb = Tq // GS
        rs = t.index(f'"{gk}": "{gv}"'); vs = rs + len(f'"{gk}": "'); ve = vs + len(gv); re_ = vs + len(gv) + 1
        rec_tok = [i for i, (x, y) in enumerate(offs) if y > rs - 5 and x < re_ + 1]          # gold record incl. indentation/quotes
        val_tok = [i for i, (x, y) in enumerate(offs) if y > vs and x < ve]
        blocks = {i // GS for i in val_tok}
        if len(blocks) != 1: continue
        b = blocks.pop()
        if not (4 <= b <= nb - 5): continue
        if any(abs(i // GS - b) >= APART for i in rec_tok): continue
        assert len(ids) + MAXNEW <= MAXTOK
        break
    else: raise RuntimeError('no placement')
    js = t.index('JSON data:\n{'); je = t.index('\n}') + 2
    json_tok = [i for i, (x, y) in enumerate(offs) if x >= js and y <= je]
    gold_ids = tok(t + ' ' + gv, add_special_tokens=False)['input_ids'][len(ids):]
    assert tok(t + ' ' + gv, add_special_tokens=False)['input_ids'][:len(ids)] == ids, 'gold tokenization not prefix-stable'
    assert t.count(gk) == 2 and t.count(gv) == 1 and gv not in HELMET_VALUES and gk not in HELMET_VALUES
    return dict(item_id=f'e0028-{j}', j=j, ids=ids, n_tok=len(ids), T=T, Tq=Tq, gold=gv, gold_ids=gold_ids, ans_block=b, val_tok=val_tok,
                rec_tok=rec_tok, json_tok=json_tok, gold_index=gi, n_records=len(kv), prompt_hash=hashlib.sha256(t.encode()).hexdigest()[:16])

import torch
torch.manual_seed(0)
# ---------------- swap wrapper on the repository's key quantizer ----------------
ST = dict(active=False)
def prep_layout(it, layout):
    """slot plan (indices are absolute prompt-token positions = indices along T of the prefill key slab)"""
    T, Tq, b = it['T'], it['Tq'], it['ans_block']; ab = b + APART if b + APART < Tq // GS else b - APART
    rec = set(it['rec_tok']); json_tok = set(it['json_tok'])
    blk = lambda k: set(range(k * GS, (k + 1) * GS))
    def fillers(k):                                    # 8 evenly spaced non-gold-record slots of block k
        c = sorted(blk(k) - rec); return [c[int(i * len(c) / NSW + len(c) / (2 * NSW))] for i in range(NSW)]
    dn = DONORS[it['item_id']]; assert dn['prompt_hash'] == it['prompt_hash'] and len(dn['donors']) == L
    ST.update(active=True, layout=layout, T=T, Tq=Tq, ans_block=b, apart_block=ab, donors=dn['donors'], rec=rec, blk=blk,
              ranges={}, picks={}, calls=0, noop_maxdiff=None, spike=None, val_tok=it['val_tok'])

def make_wrapper(orig):
    from model import kv_rotation as KR
    def basis_for(x):
        if KR._STATE.get('enabled') and KR._rotates('channel') and not KR._plain_here('channel'): return KR.basis(x.shape[-1], x.device, x.dtype)
        return None
    def wrapped(self, key_fp, layer_idx, n):
        if not ST['active'] or key_fp.shape[2] != ST['Tq']: return orig(self, key_fp, layer_idx, n)
        ST['calls'] += 1; x = key_fp; B, Hh, T, D = x.shape; Hb = basis_for(x)
        assert Hb is not None and KR._STATE['basis'] == 'hadamard', 'donor basis must match the quantizer basis'
        assert int(ST['Tq']) % GS == 0
        xr = (x @ Hb) if Hb is not None else x
        b, ab = ST['ans_block'], ST['apart_block']
        blk_rng = lambda y, k: (y[0, :, k * GS:(k + 1) * GS].float().amax(1) - y[0, :, k * GS:(k + 1) * GS].float().amin(1))
        blk_range = lambda y, k: blk_rng(y, k).mean().item()
        blk_max = lambda y, k: blk_rng(y, k).amax().item()
        if ST['layout'] == 'native':
            ST['ranges'][layer_idx] = dict(ans=blk_range(xr, b), apart=blk_range(xr, ab), ans_max=blk_max(xr, b))
            out = orig(self, key_fp, layer_idx, n)
            if ST.get('sanity') and layer_idx == 0: sanity_tests(self, orig, key_fp, layer_idx, n, out)
            return out
        don = ST['donors'][layer_idx]; dest = b if ST['layout'] == 'together' else ab   # frozen FP16 donors, shared by all KV heads
        mv = [p for p in don if p // GS != dest]                                     # donors already in the destination block stay
        c = sorted(ST['blk'](dest) - ST['rec'] - set(don)); fill = [c[int(i * len(c) / len(mv) + len(c) / (2 * len(mv)))] for i in range(len(mv))] if mv else []
        perm = torch.arange(T, device=x.device)
        if mv: perm[torch.tensor(mv, device=x.device)] = torch.tensor(fill, device=x.device); perm[torch.tensor(fill, device=x.device)] = torch.tensor(mv, device=x.device)
        idx = perm[None, None, :, None].expand(B, Hh, T, D)
        xs = x.gather(2, idx)                                                        # swapped layout
        xsr = (xs @ Hb) if Hb is not None else xs
        ST['ranges'][layer_idx] = dict(ans=blk_range(xsr, b), apart=blk_range(xsr, ab), ans_max=blk_max(xsr, b))
        ST['picks'][layer_idx] = dict(donors=don, moved=mv, fill=fill)
        q = orig(self, xs.contiguous(), layer_idx, n)
        res = q.gather(2, idx)                                                       # involution: write reconstructions back to original indices
        return res
    return wrapped

def sanity_tests(self, orig, key_fp, layer_idx, n, out_native):
    x = key_fp; B, Hh, T, D = x.shape; res = {}
    # (2) within-block permutation (random permutation inside every block) must be an exact no-op after restoration
    perm = torch.arange(T, device=x.device)
    for k in range(T // GS):
        perm[k * GS:(k + 1) * GS] = k * GS + torch.randperm(GS, device=x.device)
    inv = torch.argsort(perm)
    q = orig(self, x[:, :, perm].contiguous(), layer_idx, n)[:, :, inv]
    res['noop_maxdiff'] = (q.float() - out_native.float()).abs().max().item()
    # (1) 20x key spike at position p: rounding error may change only for tokens in p's block (also locates blocks and sink)
    e0 = (out_native.float() - x.float()).norm(dim=-1)[0].amax(0)                   # (T,)
    spikes = {}
    for p in [50, ST['ans_block'] * GS + 37, ST['ans_block'] * GS + 127, ST['apart_block'] * GS + 3]:
        x2 = x.clone(); x2[:, :, p] *= 20
        e1 = (orig(self, x2, layer_idx, n).float() - x2.float()).norm(dim=-1)[0].amax(0)
        ch = [t for t in torch.nonzero(e1 != e0).flatten().tolist() if t != p]
        spikes[p] = dict(n_changed=len(ch), lo=min(ch) if ch else None, hi=max(ch) if ch else None, expect_lo=(p // GS) * GS if p >= SINKQ else None,
                         expect_hi=(p // GS) * GS + GS - 1 if p >= SINKQ else None)
    res['spike'] = spikes
    res['spike_ok'] = all((v['n_changed'] == 0) if v['expect_lo'] is None else (v['lo'] >= v['expect_lo'] and v['hi'] <= v['expect_hi'] and v['n_changed'] > 0)
                          for v in spikes.values())
    res['noop_ok'] = res['noop_maxdiff'] == 0.0
    ST['sanity_res'] = res; ST['sanity'] = False

# ---------------- model ----------------
def load(arm):
    if arm == 'fp16':
        from transformers import AutoModelForCausalLM
        mod = AutoModelForCausalLM.from_pretrained(MP, torch_dtype=torch.bfloat16, device_map={'': 0}); mod.eval()
        return mod, dict(memory_gib=None, config_hash='fp16')
    from accelerate import Accelerator
    from evaluator import LlamaEvaluator
    from model.kv_rotation import enable_kv_rotation, self_test
    from model.KIVICache import KIVIFakeCache
    from utils.func import process_dtype
    config = json.load(open('config/qwen3.json'))['Qwen3-8B']; self_test(); enable_kv_rotation(parts='kv'); acc = Accelerator()
    ev = LlamaEvaluator(config, accelerator=acc, device_map={'': 0}, model_id=MP, method={'w': ['awq_table'], 'kv': ['kivi', 'think']}, seqlen=4096, min_seqlen=8192, n_sample=128,
                        datasets=['chat:gov_report'], dtype=process_dtype('bfloat16'), bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
                        group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]}, residual_length=128, attn_sink=8,
                        k_quant_scheme='channel', v_quant_scheme='token', loss_func='jsd', last_tokens=512, awq_table=AWQ)
    mod = ev.sample(PLAN[arm]['arch']); mod.eval()
    KIVIFakeCache._fake_quant_k_excl_sink = make_wrapper(KIVIFakeCache._fake_quant_k_excl_sink)
    return mod, dict(memory_gib=PLAN[arm]['memory_gib'], config_hash=PLAN[arm]['config_hash'])

def donors_main():
    from transformers import AutoModelForCausalLM, DynamicCache
    mod = AutoModelForCausalLM.from_pretrained(MP, torch_dtype=torch.bfloat16, device_map={'': 0}); mod.eval()
    from model import kv_rotation as KR
    assert os.environ.get('KV_ROTATE_BASIS', 'hadamard').lower() == 'hadamard'
    CAP = {}
    class Cap(DynamicCache):
        def update(self, k, v, layer_idx, cache_kwargs=None):
            if k.shape[2] == CAP['T']:                                               # prefill slab of this layer (post-RoPE FP16-model keys)
                Tq = CAP['Tq']; Hb = KR.hadamard(k.shape[-1], k.device, k.dtype)
                xr = (k[0, :, :Tq] @ Hb).float()                                     # quantizer's basis (same op order as the wrapper: x @ H)
                b = CAP['b']; keep = torch.tensor(CAP['keep'], device=xr.device)   # answer block minus the 8 filler slots
                A = xr[:, keep]; M = A.amax(1); m = A.amin(1); r0 = float((M - m).sum())  # (H, D)
                cand = CAP['cand'].to(xr.device); X = xr[:, cand]                    # (H, Nc, D)
                taken = torch.zeros(len(cand), dtype=torch.bool, device=xr.device); picks, gains = [], []
                for _ in range(NSW):
                    g = (torch.maximum(M[:, None], X) - torch.minimum(m[:, None], X)).sum((0, 2)) - (M - m).sum()
                    g = g.masked_fill(taken, float('-inf')); i = int(torch.sort(g, descending=True, stable=True).indices[0])
                    picks.append(int(cand[i])); gains.append(float(g[i])); taken[i] = True
                    M = torch.maximum(M, X[:, i]); m = torch.minimum(m, X[:, i])
                CAP['d'][layer_idx] = (picks, gains, r0, float((M - m).sum()))
            return super().update(k, v, layer_idx, cache_kwargs)
    done = set()
    if os.path.exists(a.donors):
        done = {json.loads(l)['item_id'] for l in open(a.donors)}
    with open(a.donors, 'a') as fo, torch.no_grad():
        for j in range(a.start, a.start + a.n):
            it = gen_item(j)
            if it['item_id'] in done: continue
            b = it['ans_block']; blkb = set(range(b * GS, (b + 1) * GS)); c_ = sorted(blkb - set(it['rec_tok']))
            fill = [c_[int(i * len(c_) / NSW + len(c_) / (2 * NSW))] for i in range(NSW)]       # = wrapper's filler rule when all 8 donors move
            keep = sorted(p - b * GS + b * GS for p in blkb - set(fill))
            cand = sorted(set(range(SINKQ, it['Tq'])) - set(it['rec_tok']) - blkb)
            CAP.update(T=it['T'], Tq=it['Tq'], b=b, keep=keep, cand=torch.tensor(cand), d={})
            x = torch.tensor([it['ids'][:-1]], device='cuda'); mod(x, past_key_values=Cap(), use_cache=True, logits_to_keep=1)
            assert len(CAP['d']) == L
            fo.write(json.dumps(dict(item_id=it['item_id'], j=j, prompt_hash=it['prompt_hash'], ans_block=it['ans_block'], n_cand=len(cand),
                                     donors=[CAP['d'][l][0] for l in range(L)], scores=[CAP['d'][l][1] for l in range(L)], fill=fill,
                                     pred_range_base=[CAP['d'][l][2] for l in range(L)], pred_range_together=[CAP['d'][l][3] for l in range(L)])) + '\n'); fo.flush()
            print(f"[e0028d4] {it['item_id']} layer0 donors {CAP['d'][0][0]}", flush=True); torch.cuda.empty_cache()

def main():
    arm = a.arm; mod, meta = load(arm)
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
        pkv, t = prefill(ids); gen, gap, first_lp, glp = [], None, None, []
        for i in range(MAXNEW):
            lp = step(pkv, t); g = int(lp.argmax()); gen.append(g)
            if i == 0: first_lp = lp
            if i < len(gold_ids): glp.append(float(lp[gold_ids[i]]))
            if gap is None and i < len(gold_ids) and gen[:i] == gold_ids[:i] and g != gold_ids[i]:
                gap = dict(pos=i, gen_tok=g, gold_tok=gold_ids[i], logit_gap=float(lp[g] - lp[gold_ids[i]]))
            if g == tok.eos_token_id or '\n' in tok.decode(gen) or g == tok.convert_tokens_to_ids('<|im_end|>'): break
            t = torch.tensor([[g]], device='cuda')
        del pkv
        if gen[:len(gold_ids)] == gold_ids: tf = sum(glp)    # greedy path == gold path: its log-probs are the teacher-forced ones
        else:                                                 # teacher-forced gold span log-probability on the same cache path
            tf = 0.0; pkv, t = prefill(ids)
            for gi in gold_ids:
                lp = step(pkv, t); tf += float(lp[gi]); t = torch.tensor([[gi]], device='cuda')
            del pkv
        return tok.decode(gen), tf, gen, gap, first_lp
    done = set()
    if os.path.exists(a.out):
        for l in open(a.out):
            d = json.loads(l); done.add((d['item_id'], d['layout']))
    t0 = time.time(); n = 0
    js = range(a.start, a.start + (1 if a.sanity else a.n))
    with open(a.out, 'a') as fo:
        for j in js:
            it = gen_item(j)
            for layout in (['native'] if arm == 'fp16' else LAYOUTS):
                if (it['item_id'], layout) in done: continue
                if arm != 'fp16': prep_layout(it, layout); ST['sanity'] = a.sanity and layout == 'native'
                txt, tf, gen, gap, flp = decode(it['ids'], it['gold_ids'])
                p = parse(txt)
                rec = dict(arm=arm, layout=layout, item_id=it['item_id'], j=j, n_tok=it['n_tok'], prompt_hash=it['prompt_hash'], ans_block=it['ans_block'],
                           gold=it['gold'], gold_index=it['gold_index'], n_records=it['n_records'], pred_text=txt, gen_ids=gen, gen_tokens=len(gen), em=int(p == it['gold']),
                           gold_span_lp=tf, n_gold_tok=len(it['gold_ids']), first_wrong_token=gap, first_wrong_token_logit_gap=(gap or {}).get('logit_gap'),
                           first_tok_top5=[[int(i), float(v)] for v, i in zip(*flp.topk(5))], memory_gib=meta['memory_gib'], config_hash=meta['config_hash'])
                if arm != 'fp16':
                    rg = ST['ranges']; assert ST['calls'] >= 1 and len(rg) == L, ('wrapper not hit on every layer', ST['calls'], len(rg))
                    rec.update(ans_block_range_mean=sum(v['ans'] for v in rg.values()) / L, apart_block_range_mean=sum(v['apart'] for v in rg.values()) / L,
                               ans_block_range_per_layer=[rg[l]['ans'] for l in range(L)], ans_block_maxrange_per_layer=[rg[l]['ans_max'] for l in range(L)], apart_block=ST['apart_block'],
                               picks_layer0=ST['picks'].get(0), n_moved_per_layer=[len(ST['picks'][l]['moved']) for l in range(L)] if ST['picks'] else None, wrapper_calls=ST['calls'])
                    if 'sanity_res' in ST: rec['sanity'] = ST.pop('sanity_res')
                    ST['active'] = False
                fo.write(json.dumps(rec) + '\n'); fo.flush(); n += 1
                print(f'[e0028] {arm} {layout} {it["item_id"]} em={rec["em"]} lp={tf:.3f} tok={len(gen)} pred={txt[:60]!r} t={time.time() - t0:.0f}s', flush=True)
            torch.cuda.empty_cache()
        if a.sanity and arm != 'fp16':                     # (3) native via wrapper vs the unwrapped repository cache: identical first-step log-probs
            from model.KIVICache import KIVIFakeCache
            it = gen_item(js[0]); prep_layout(it, 'native'); ST['sanity'] = False
            pkv, t = prefill(it['ids']); lp_w = step(pkv, t); del pkv; ST['active'] = False
            pkv, t = prefill(it['ids']); lp_u = step(pkv, t); del pkv
            fo.write(json.dumps(dict(arm=arm, layout='sanity3', item_id=it['item_id'], parity_maxdiff=float((lp_w - lp_u).abs().max()))) + '\n')
            print(f'[e0028] sanity3 parity maxdiff {float((lp_w - lp_u).abs().max())}', flush=True)
    print(f'[e0028] {arm} done {n} rows in {time.time() - t0:.0f}s', flush=True)
if a.arm == 'donors': donors_main()
else:
    DONORS = {}
    for l in open(a.donors):
        d = json.loads(l); DONORS[d['item_id']] = d
    main()
