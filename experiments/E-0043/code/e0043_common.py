"""E-0043 (rloop T20, E-B): shared pieces — archive pool, memory, synthetic key-to-value lookup items (fresh seeds).
Items follow tests/rloop/e0028_swap3.py's HELMET json_kv rendering (UUID keys/values, ~16.25K-token prompt), generated from the seed
string 'e0043|<split>|<j>' (split = calibration | judge), checked disjoint from the HELMET json_kv files. No benchmark data is used."""
import json, os, sys, random, uuid, hashlib, glob, re

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e0013_frame as F

MP = '/SSD/huggingface/Qwen/Qwen3-8B'
AWQ = 'save/awq_table/Qwen3-8B_w234_g128_pileval128x512_asym_bf16'
ARCHIVE = 'save/awq_table/bo3/Qwen3-8B_eps_moo4_keep/iter_200.stats'
CAPS = (5.155, 5.762)
POOL_PER_CAP = 200          # 400 configs in total
L = 36
TARGET = 16250; MAXNEW = 64; MAXTOK = 16384
UU = re.compile(r'[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}')


def arch_hash(a):
    return hashlib.sha256(json.dumps(a, sort_keys=True).encode()).hexdigest()[:16]


def build_pool(cfg):
    """per cap: the POOL_PER_CAP distinct archive configs with the highest memory <= cap and >= 0.99 cap"""
    A = json.load(open(ARCHIVE))['archive']; pool = []
    for cap in CAPS:
        b = F.budget_bytes(cap); seen = set(); rows = []
        for i, e in enumerate(A):
            m = F.memory(cfg, e[0])
            if 0.99 * b <= m <= b:
                h = arch_hash(e[0])
                if h in seen: continue
                seen.add(h); rows.append(dict(cap=cap, archive_idx=i, arch=e[0], memory_bytes=m, config_hash=h))
        rows.sort(key=lambda r: (-r['memory_bytes'], r['archive_idx']))
        pool += rows[:POOL_PER_CAP]
    return pool


def parse(txt):
    m = UU.search(txt.split('\n')[0]); return m.group(0) if m else None


_HV = None
def helmet_values():
    global _HV
    if _HV is None:
        _HV = set()
        for f in glob.glob('/NAS/SJ/HELMET/data/json_kv/*.jsonl'):
            for l in open(f):
                d = json.loads(l); _HV.add(d['answer']); _HV.update(UU.findall(d['context']))
    return _HV


def gen_item(tok, split, j):
    assert split in ('calibration', 'judge')
    r = random.Random(f'e0043|{split}|{j}'); u = lambda: str(uuid.UUID(int=r.getrandbits(128), version=4))
    demos = [(u(), u()) for _ in range(2)]
    dtxt = '\n\n'.join(f'Key: {k}\nCorresponding value: {v}' for k, v in demos) + '\n\n'
    pool = [(u(), u()) for _ in range(800)]
    def render(kv, gi):
        ctx = 'JSON data:\n' + json.dumps(dict(kv), indent=4)
        return ctx + f'\n\nExtract the value corresponding to the specified key in the JSON object below.\n\n{dtxt}Key: {kv[gi][0]}\nCorresponding value:'
    ntk = lambda m: len(tok(render(pool[:m], 0), add_special_tokens=False)['input_ids'])
    lo, hi = 1, len(pool); assert ntk(hi) > TARGET
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if ntk(mid) <= TARGET: lo = mid
        else: hi = mid - 1
    kv = pool[:lo - 1]
    gi = r.randrange(len(kv) // 5, (4 * len(kv)) // 5); gk, gv = kv[gi]
    t = render(kv, gi); enc = tok(t, add_special_tokens=False, return_offsets_mapping=True); ids = enc['input_ids']; offs = enc['offset_mapping']
    rs = t.index(f'"{gk}": "{gv}"'); vs = rs + len(f'"{gk}": "'); ve = vs + len(gv); re_ = ve + 1
    rec_tok = [i for i, (x, y) in enumerate(offs) if y > rs - 5 and x < re_ + 1]
    val_tok = [i for i, (x, y) in enumerate(offs) if y > vs and x < ve]
    full = tok(t + ' ' + gv, add_special_tokens=False)['input_ids']
    assert full[:len(ids)] == ids, 'gold tokenization not prefix-stable'
    gold_ids = full[len(ids):]
    assert len(ids) + MAXNEW <= MAXTOK
    hv = helmet_values(); assert len(hv) > 0, 'HELMET json_kv files not found (disjointness check)'
    assert t.count(gk) == 2 and t.count(gv) == 1 and gv not in hv and gk not in hv
    return dict(item_id=f'e0043-{split}-{j}', split=split, j=j, ids=ids, n_tok=len(ids), gold=gv, gold_ids=gold_ids,
                rec_tok=rec_tok, val_tok=val_tok, gold_index=gi, n_records=len(kv), prompt_hash=hashlib.sha256(t.encode()).hexdigest()[:16])
