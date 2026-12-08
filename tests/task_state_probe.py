"""11-29 TASK-STATE FIDELITY (TSF) -- a search score that is not a divergence of output distributions (registered in PROJECT.md 11-29).
Evidence it targets: on the J-tied MAD pairs the configs differ in what they DO with an instruction over a long context (task misreading,
answer sharpness, retrieval vs aggregation), not in prose next-token fit. Reading: the hidden state at the LAST prompt token (the assistant
header after "document + instruction"), where in-context tasks are represented (task vectors, Hendel et al. 2023; function vectors, Todd et al.
ICLR 2024). For N prompts (gov_report TEST documents, first DOC_TOK tokens, + one UltraChat test_sft first-turn instruction each -- no
benchmark data) the document is prefilled into the quantized cache and the instruction + assistant header is fed as a second chunk (the
residual window 128 keeps it FP16, as in the stage-2 protocol). Per layer, the N x d last-token states of the config vs the unquantized model
through the same path: linear CKA across prompts (relational geometry of task states; Kornblith et al. 2019) and mean cosine distance.
TSF = mean over layers of (1 - CKA). J of the same run is stored beside it.
    python tests/task_state_probe.py --dirs ... --name Qwen3-8B --out save/taskstate/Qwen3-8B.jsonl --all"""
import argparse, csv, json, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ap = argparse.ArgumentParser(); ap.add_argument('--dirs', nargs='+', required=True); ap.add_argument('--name', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--limit', type=int, default=0); ap.add_argument('--all', action='store_true'); ap.add_argument('--N', type=int, default=64); ap.add_argument('--doc_tok', type=int, default=3000)
ap.add_argument('--doc_ids', type=int, nargs='+', default=[1, 4, 8, 21, 31, 36, 58, 62, 72, 76, 79, 93, 96, 99, 113, 123]); a = ap.parse_args()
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
# ---- prompts (fixed, seed 0; built once) ----
import pandas as pd
from datasets import load_dataset
tok = get_tokenizer(f'{pth}/{m}', use_fast=True); rng = np.random.default_rng(0)
U = pd.read_parquet('data_local/ultrachat/test_sft.parquet'); U = U.iloc[rng.permutation(len(U))]
INST = []
for msgs in U['messages']:
    t = msgs[0]['content'].strip(); n = len(tok(t, add_special_tokens=False)['input_ids'])
    if msgs[0]['role'] == 'user' and 8 <= n <= 96: INST.append(t)
    if len(INST) >= a.N: break
G = load_dataset('launch/gov_report', 'plain_text', split='test').shuffle(seed=0); DOCS = []
for x in G:
    ids = tok(x['document'], add_special_tokens=False)['input_ids']
    if len(ids) >= a.doc_tok: DOCS.append(ids[:a.doc_tok])
    if len(DOCS) >= a.N: break
MARK = '<<<DOC>>>'
def build(inst):
    s = tok.apply_chat_template([{'role': 'user', 'content': MARK + '\n\n' + inst}], tokenize=False, add_generation_prompt=True); pre, post = s.split(MARK)
    return tok(pre, add_special_tokens=False)['input_ids'], tok(post, add_special_tokens=False)['input_ids']
PROMPTS = [(build(i)[0] + d, build(i)[1]) for i, d in zip(INST, DOCS)]
print(f'[tsf] {m}: {len(PROMPTS)} prompts, document {a.doc_tok} tokens, instruction+header {np.mean([len(p[1]) for p in PROMPTS]):.0f} tokens', flush=True)
@torch.no_grad()
def states(arch):
    mod = ev.sample(arch); v, _ = ev.eval(acc, arch, 'loss', model=mod, loss_func='jsd', stride=128, prefill_prompt=True, last_tokens=LT, score='last')   # J + the cache configuration of the J path
    S = None
    for ctx, post in PROMPTS:
        x = torch.tensor([ctx], device='cuda')
        try: o = mod(x, use_cache=True, logits_to_keep=1)
        except TypeError: o = mod(x, use_cache=True, num_logits_to_keep=1)
        y = torch.tensor([post], device='cuda'); o2 = mod(y, past_key_values=o.past_key_values, use_cache=True, output_hidden_states=True)
        h = torch.stack([hs[0, -1].float() for hs in o2.hidden_states[1:]], 0).cpu()          # [n_layers, d] last-token state per layer
        S = h[None] if S is None else torch.cat([S, h[None]], 0); del o, o2
    return S, float(list(v.values())[0])                                                       # S: [N, n_layers, d]
def cka(X, Y):
    X = X - X.mean(0, keepdim=True); Y = Y - Y.mean(0, keepdim=True); Kx, Ky = X @ X.T, Y @ Y.T
    return float((Kx * Ky).sum() / (Kx.norm() * Ky.norm()))
fp = next(r for r in csv.DictReader(open('save/awq_table/2611050500_Qwen3-8B_axis_impact/archs.csv')) if r['axis'] == 'fp16')['arch_json']; fa = json.loads(fp)
if 'Qwen3' not in m:
    x = json.loads(next(csv.DictReader(open(a.dirs[0] + '/archs.csv')))['arch_json'])
    for k in x['q']['w']: x['q']['w'][k] = [16] * len(x['q']['w'][k])
    x['q']['k'] = [[16, 128]] * len(x['q']['k']); x['q']['v'] = [[16, 128]] * len(x['q']['v']); x['p'] = {'k': [0] * len(x['p']['k']), 'v': [0] * len(x['p']['v'])}; fa = x
ST, JT = states(fa); print(f'[tsf] teacher states {tuple(ST.shape)}, J(FP16 path) {JT:.5f}', flush=True)
os.makedirs(os.path.dirname(a.out), exist_ok=True); done = {(json.loads(l)['dir'], json.loads(l)['idx']) for l in open(a.out)} if os.path.exists(a.out) else set()
todo = [(d, r) for d in a.dirs for r in csv.DictReader(open(d + '/archs.csv')) if (d, r['idx']) not in done]; todo = todo[:a.limit] if a.limit else todo
with open(a.out, 'a') as fo:
    for n_, (d, r) in enumerate(todo):
        t0 = time.time(); SP, J = states(json.loads(r['arch_json']))
        ck = [cka(ST[:, l], SP[:, l]) for l in range(ST.shape[1])]; cs = [float((1 - torch.nn.functional.cosine_similarity(ST[:, l], SP[:, l], dim=-1)).mean()) for l in range(ST.shape[1])]
        row = dict(dir=d, idx=r['idx'], J=J, cka=ck, cos=cs, TSF=float(np.mean([1 - c for c in ck])), sec=round(time.time() - t0, 1))
        fo.write(json.dumps(row) + '\n'); fo.flush()
        if n_ < 3 or n_ % 10 == 0: print(f'[tsf] {n_ + 1}/{len(todo)} {r["idx"]}: J {J:.4f} TSF {row["TSF"]:.5f} last-layer 1-CKA {1 - ck[-1]:.5f} {row["sec"]} s', flush=True)
print('[tsf] done', flush=True)
