"""11-30 KEY-VALUE RETRIEVAL FIDELITY (KVR) -- registered PROJECT.md 11-30 (user 11-30: 'you can suggest and test but it should be efficient and
effective as J'). Chosen because HELMET Recall (json_kv) carries ~70 % of the 8-family verdict variance and is the one family where the rest of the
verdict beats J (0.75 vs 0.60) -> a VERDICT-INFORMED design, labelled so. Same cost class as J: 16 synthetic contexts of ~--ctx tokens (random
uuid key -> uuid value pairs as one JSON object, seed 0; no benchmark text), each followed by --Q teacher-forced answer lines 'key: value' for keys
at evenly spread depths, ONE forward per context (context prefilled into the quantized cache, answers fed in 128-token chunks = stage-2 stride).
Scored on the VALUE tokens only: KVR = mean over queries of sum over value tokens of (ln p_FP16(gold) - ln p_cfg(gold)) (primary);
KVR_jsd = mean JSD to FP16 at value tokens; em = share of queries whose every value token is the config's argmax. J of the same run stored.
    python tests/kvr_probe.py --dirs ... --name Qwen3-8B --out save/kvr/Qwen3-8B_verdict.jsonl --all"""
import argparse, csv, json, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ap = argparse.ArgumentParser(); ap.add_argument('--dirs', nargs='+', required=True); ap.add_argument('--name', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--limit', type=int, default=0); ap.add_argument('--all', action='store_true'); ap.add_argument('--N', type=int, default=64); ap.add_argument('--doc_tok', type=int, default=3000)
ap.add_argument('--doc_ids', type=int, nargs='+', default=[1, 4, 8, 21, 31, 36, 58, 62, 72, 76, 79, 93, 96, 99, 113, 123]); a, _unk = ap.parse_known_args()
from accelerate import Accelerator
import utils.eval as UE
from evaluator import LlamaEvaluator
from model.kv_rotation import enable_kv_rotation, self_test
from utils.func import process_dtype
from utils.data import get_tokenizer
m = a.name; pth = '/SSD/huggingface/' + ('meta-llama' if 'Llama' in m else 'Qwen'); LT, SEQ = 512, 4096
config = json.load(open({'Qwen3-8B': 'config/qwen3.json', 'Llama-3.1-8B-Instruct': 'config/llama.json', 'Qwen2.5-7B-Instruct': 'config/qwen2.json'}[m]))[m]
self_test(); enable_kv_rotation(parts='kv'); acc = Accelerator(); UE.KEEP_LAST_PREFILL = True
ev = LlamaEvaluator(config, accelerator=acc, device_map={'': 0}, model_id=f'{pth}/{m}', method={'w': ['awq_table'], 'kv': ['kivi', 'think']}, seqlen=SEQ, min_seqlen=8192, n_sample=128,
                    datasets=['chat:gov_report'], dtype=process_dtype('bfloat16'), bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
                    group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]}, residual_length=128, attn_sink=8,
                    k_quant_scheme='channel', v_quant_scheme='token', loss_func='jsd', last_tokens=LT, awq_table=f'save/awq_table/{m}_w234_g128_pileval128x512_asym_bf16', doc_ids=a.doc_ids)


ap2 = argparse.ArgumentParser(add_help=False); ap2.add_argument('--ctx', type=int, default=3500); ap2.add_argument('--Q', type=int, default=8); ap2.add_argument('--n_ctx', type=int, default=16)
b_, _ = ap2.parse_known_args()
import uuid
tok = get_tokenizer(f'{pth}/{m}', use_fast=True); rng = np.random.default_rng(0)
U = lambda: str(uuid.UUID(bytes=bytes(rng.integers(0, 256, 16, dtype=np.uint8)), version=4))
E = lambda s: tok(s, add_special_tokens=False)['input_ids']
MARK = '<<<X>>>'
s_ = tok.apply_chat_template([{'role': 'user', 'content': MARK}], tokenize=False, add_generation_prompt=True, **({'enable_thinking': False} if 'Qwen3' in m else {})); PRE, POST = s_.split(MARK)
CTXS = []
for c in range(b_.n_ctx):
    kv = []; ids = E(PRE) + E('JSON data:\n{')
    while len(ids) < b_.ctx:
        k, v = U(), U(); kv.append((k, v)); ids += E(f'"{k}": "{v}", ')
    ids += E('}\n\nFor each key listed below, give the value stored under it in the JSON above.') + E(POST)
    qi = rng.permutation(np.linspace(0, len(kv) - 1, b_.Q).round().astype(int)); A, pos = [], []
    for q in qi:
        a1 = E(f'"{kv[q][0]}": "'); a2 = E(kv[q][1]); a3 = E('"\n'); p0 = len(A) + len(a1); A += a1 + a2 + a3; pos.append(list(range(p0, p0 + len(a2))))
    CTXS.append((ids, A, pos, [int(q) / len(kv) for q in qi]))
print(f'[kvr] {m}: {len(CTXS)} contexts of {np.mean([len(c[0]) for c in CTXS]):.0f} tokens, {b_.Q} queries each, value {np.mean([len(p) for c in CTXS for p in c[2]]):.1f} tokens', flush=True)
@torch.no_grad()
def run(mod):
    out = []
    for ids, A, pos, _ in CTXS:
        x = torch.tensor([ids], device='cuda')
        try: o = mod(x, use_cache=True, logits_to_keep=1)
        except TypeError: o = mod(x, use_cache=True, num_logits_to_keep=1)
        L = [o.logits[0, -1:].float()]; pkv = o.past_key_values
        for c in range(0, len(A) - 1, 128):
            y = torch.tensor([A[c:min(c + 128, len(A) - 1)]], device='cuda'); o = mod(y, past_key_values=pkv, use_cache=True); pkv = o.past_key_values; L.append(o.logits[0].float())
        L = torch.cat(L, 0); del o, pkv       # L[j] predicts A[j]
        out.append([L[p].log_softmax(-1).cpu() for p in pos])
    return out
def score(S, Tq):
    g, jd, em = [], [], []
    for c, (ids, A, pos, _) in enumerate(CTXS):
        for q, p in enumerate(pos):
            gi = torch.tensor([A[j] for j in p]); ls, lt = S[c][q], Tq[c][q]
            g.append(float((lt.gather(1, gi[:, None]) - ls.gather(1, gi[:, None])).sum())); em.append(bool((ls.argmax(-1) == gi).all()))
            mm = (0.5 * (ls.exp() + lt.exp())).clamp_min(1e-7).log(); jd.append(float((0.5 * ((ls.exp() * (ls - mm)).sum(-1) + (lt.exp() * (lt - mm)).sum(-1))).clamp_min(0).mean()))
    return g, jd, em
def J_of(arch, mod):
    v, _ = ev.eval(acc, arch, 'loss', model=mod, loss_func='jsd', stride=128, prefill_prompt=True, last_tokens=LT, score='last'); return float(list(v.values())[0])
fp = next(r for r in csv.DictReader(open('save/awq_table/2611050500_Qwen3-8B_axis_impact/archs.csv')) if r['axis'] == 'fp16')['arch_json']; fa = json.loads(fp)
if 'Qwen3' not in m:
    x = json.loads(next(csv.DictReader(open(a.dirs[0] + '/archs.csv')))['arch_json'])
    for k in x['q']['w']: x['q']['w'][k] = [16] * len(x['q']['w'][k])
    x['q']['k'] = [[16, 128]] * len(x['q']['k']); x['q']['v'] = [[16, 128]] * len(x['q']['v']); x['p'] = {'k': [0] * len(x['p']['k']), 'v': [0] * len(x['p']['v'])}; fa = x
os.makedirs(os.path.dirname(a.out), exist_ok=True)
mod = ev.sample(fa); JT = J_of(fa, mod); TQ = run(mod); del mod
tem = np.mean([bool((TQ[c][q].argmax(-1) == torch.tensor([A[j] for j in p])).all()) for c, (ids, A, pos, _) in enumerate(CTXS) for q, p in enumerate(pos)])
print(f'[kvr] teacher (FP16 path): exact match of every value token {tem:.3f}, J {JT:.5f}', flush=True)
done = {(json.loads(l)['dir'], json.loads(l)['idx']) for l in open(a.out)} if os.path.exists(a.out) else set()
todo = [(d, r) for d in a.dirs for r in csv.DictReader(open(d + '/archs.csv')) if (d, r['idx']) not in done]; todo = todo[:a.limit] if a.limit else todo
with open(a.out, 'a') as fo:
    for n_, (d, r) in enumerate(todo):
        t0 = time.time(); arch = json.loads(r['arch_json']); mod = ev.sample(arch); J = J_of(arch, mod); t1 = time.time(); S = run(mod); del mod; g, jd, em = score(S, TQ)
        row = dict(dir=d, idx=r['idx'], J=J, KVR=float(np.mean(g)), KVR_jsd=float(np.mean(jd)), em=float(np.mean(em)), gq=[round(x, 4) for x in g], depth=[x for c in CTXS for x in c[3]],
                   sec_J=round(t1 - t0, 1), sec_kvr=round(time.time() - t1, 1))
        fo.write(json.dumps(row) + '\n'); fo.flush()
        if n_ < 3 or n_ % 10 == 0: print(f'[kvr] {n_ + 1}/{len(todo)} {r["idx"]}: J {J:.4f} KVR {row["KVR"]:.4f} KVR_jsd {row["KVR_jsd"]:.4f} em {row["em"]:.3f} | J {row["sec_J"]} s, KVR {row["sec_kvr"]} s', flush=True)
print('[kvr] done', flush=True)
