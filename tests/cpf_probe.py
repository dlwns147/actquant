"""11-30 CODE POSITION FIDELITY (CPF) -- registered PROJECT.md 11-30 03:5x (verdict-informed: built from the Llama code-deficit clue, 03:35).
The failure it targets: at the end of a long multi-file context the compressed model forgets WHERE it is (restarts a file, closes a block) while
FP16 continues the current line. Data (no benchmark text): Python standard-library source files of the container's own interpreter, shuffled
seed 0, concatenated with '# file: <path>' headers into 16 contexts of ~--ctx tokens; the LAST file is cut so that its last --tail tokens are
scored. Context prefilled into the quantized cache, tail fed in 128-token chunks (stage-2 protocol, J's cost class). Scored positions = the
first token of every line in the tail (the 'what comes next on this line' decisions). CPF = mean JSD to FP16 at those positions (primary);
CPF_gold = mean (ln p_FP16 - ln p_cfg) of the true line-start token; J of the same run stored.
    python tests/cpf_probe.py --dirs ... --name Qwen3-8B --out save/cpf/Qwen3-8B_verdict.jsonl --all"""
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



ap2 = argparse.ArgumentParser(add_help=False); ap2.add_argument('--ctx', type=int, default=3600); ap2.add_argument('--tail', type=int, default=512); ap2.add_argument('--n_ctx', type=int, default=16)
b_, _ = ap2.parse_known_args()
import glob
tok = get_tokenizer(f'{pth}/{m}', use_fast=True); rng = np.random.default_rng(0); E = lambda s: tok(s, add_special_tokens=False)['input_ids']
LIB = os.path.dirname(os.__file__); FILES = sorted(f for f in glob.glob(LIB + '/**/*.py', recursive=True) if 'test' not in f and 'site-packages' not in f and 'dist-packages' not in f and 2000 < os.path.getsize(f) < 40000)
FILES = [FILES[i] for i in rng.permutation(len(FILES))]; fi = 0; CTXS = []
bos = [tok.bos_token_id] if tok.bos_token_id is not None and 'Llama' in m else []
while len(CTXS) < b_.n_ctx:
    ids = list(bos)
    while True:
        f = FILES[fi]; fi += 1; t = E(f'# file: {os.path.relpath(f, LIB)}\n' + open(f, errors='ignore').read() + '\n'); room = b_.ctx - len(ids)
        if len(t) < room - (b_.tail + 64): ids += t; continue          # a whole earlier file
        if len(t) >= room: ids += t[:room]; break                     # the current (last) file, cut mid-way
    pre, tail = ids[:-b_.tail], ids[-b_.tail:]
    dec = [tok.decode([x]) for x in tail]
    ls, nl = [], False
    for j in range(1, len(tail)):                              # first non-blank token of every line (indentation tokens skipped)
        if '\n' in dec[j - 1] and dec[j - 1].split('\n')[-1].strip() == '': nl = True
        if nl and dec[j].strip() != '': ls.append(j); nl = False
    CTXS.append((pre, tail, ls))
print(f'[cpf] {m}: {len(CTXS)} contexts of {np.mean([len(c[0]) + len(c[1]) for c in CTXS]):.0f} tokens from {fi} stdlib files, {np.mean([len(c[2]) for c in CTXS]):.1f} scored line starts per tail', flush=True)
@torch.no_grad()
def run(mod):
    out = []
    for pre, tail, ls in CTXS:
        x = torch.tensor([pre], device='cuda')
        try: o = mod(x, use_cache=True, logits_to_keep=1)
        except TypeError: o = mod(x, use_cache=True, num_logits_to_keep=1)
        L = [o.logits[0, -1:].float()]; pkv = o.past_key_values
        for c in range(0, len(tail) - 1, 128):
            y = torch.tensor([tail[c:min(c + 128, len(tail) - 1)]], device='cuda'); o = mod(y, past_key_values=pkv, use_cache=True); pkv = o.past_key_values; L.append(o.logits[0].float())
        L = torch.cat(L, 0); del o, pkv
        out.append(L[ls].log_softmax(-1).cpu())      # L[j] predicts tail[j]
    return out
def score(S, Tq):
    jd, g, top = [], [], []
    for c, (pre, tail, ls) in enumerate(CTXS):
        s, t = S[c], Tq[c]; gi = torch.tensor([tail[j] for j in ls])[:, None]
        mm = (0.5 * (s.exp() + t.exp())).clamp_min(1e-7).log(); jd += (0.5 * ((s.exp() * (s - mm)).sum(-1) + (t.exp() * (t - mm)).sum(-1))).clamp_min(0).tolist()
        g += (t.gather(1, gi) - s.gather(1, gi))[:, 0].tolist(); top += (s.argmax(-1) == t.argmax(-1)).tolist()
    return jd, g, top
def J_of(arch, mod):
    v, _ = ev.eval(acc, arch, 'loss', model=mod, loss_func='jsd', stride=128, prefill_prompt=True, last_tokens=LT, score='last'); return float(list(v.values())[0])
fp = next(r for r in csv.DictReader(open('save/awq_table/2611050500_Qwen3-8B_axis_impact/archs.csv')) if r['axis'] == 'fp16')['arch_json']; fa = json.loads(fp)
if 'Qwen3' not in m:
    x = json.loads(next(csv.DictReader(open(a.dirs[0] + '/archs.csv')))['arch_json'])
    for k in x['q']['w']: x['q']['w'][k] = [16] * len(x['q']['w'][k])
    x['q']['k'] = [[16, 128]] * len(x['q']['k']); x['q']['v'] = [[16, 128]] * len(x['q']['v']); x['p'] = {'k': [0] * len(x['p']['k']), 'v': [0] * len(x['p']['v'])}; fa = x
os.makedirs(os.path.dirname(a.out), exist_ok=True)
mod = ev.sample(fa); JT = J_of(fa, mod); TQ = run(mod); del mod
print(f'[cpf] teacher (FP16 path): J {JT:.5f}, mean top-1 prob at line starts {np.mean([float(t.exp().max(-1).values.mean()) for t in TQ]):.3f}', flush=True)
done = {(json.loads(l)['dir'], json.loads(l)['idx']) for l in open(a.out)} if os.path.exists(a.out) else set()
todo = [(d, r) for d in a.dirs for r in csv.DictReader(open(d + '/archs.csv')) if (d, r['idx']) not in done]; todo = todo[:a.limit] if a.limit else todo
with open(a.out, 'a') as fo:
    for n_, (d, r) in enumerate(todo):
        t0 = time.time(); arch = json.loads(r['arch_json']); mod = ev.sample(arch); J = J_of(arch, mod); t1 = time.time(); S = run(mod); del mod; jd, g, top = score(S, TQ)
        row = dict(dir=d, idx=r['idx'], J=J, CPF=float(np.mean(jd)), CPF_gold=float(np.mean(g)), top1=float(np.mean(top)), sec_J=round(t1 - t0, 1), sec_cpf=round(time.time() - t1, 1))
        fo.write(json.dumps(row) + '\n'); fo.flush()
        if n_ < 3 or n_ % 10 == 0: print(f'[cpf] {n_ + 1}/{len(todo)} {r["idx"]}: J {J:.4f} CPF {row["CPF"]:.4f} gold {row["CPF_gold"]:.4f} top1 {row["top1"]:.3f} | J {row["sec_J"]} s, CPF {row["sec_cpf"]} s', flush=True)
print('[cpf] done', flush=True)
