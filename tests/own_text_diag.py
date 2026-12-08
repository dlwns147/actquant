"""11-26 OWN-TEXT DIAGNOSIS (copy of tests/own_text.py + per-token arrays + FP16 greedy reference; diagnosis of ours vs knapsack, wcurse set).
OWN-TEXT DIVERGENCE (PROJECT.md 11-26, registered before any pool value). J reads the output divergence on FP16-free prose that the compressed model never visits;
here the states are the compressed model's own: greedy continuation of G new tokens from 16 gov_report documents (the stage-2 prompt = chat prefix
+ context + assistant header, all the same length), batch of 16 through the quantized cache; the FP16 model then scores the same token sequences in one
forward pass. Reading O = mean over generated tokens and documents of sqrt(JSD(q_t, p_t)) at the own states (q_t = the compressed model's logits while
generating, p_t = FP16 on the same prefix); J of the usual protocol of the same run is stored next to it. Greedy, so no sampling noise.
    python tests/own_text.py --dirs ... --name Qwen3-8B --out save/owntext/Qwen3-8B.jsonl --limit 2"""
import argparse, csv, json, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ap = argparse.ArgumentParser(); ap.add_argument('--dirs', nargs='+', required=True); ap.add_argument('--name', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--limit', type=int, default=0); ap.add_argument('--G', type=int, default=128); ap.add_argument('--bs', type=int, default=4); ap.add_argument('--shard', type=int, default=0); ap.add_argument('--n_shard', type=int, default=1)
ap.add_argument('--doc_ids', type=int, nargs='+', default=[1, 4, 8, 21, 31, 36, 58, 62, 72, 76, 79, 93, 96, 99, 113, 123]); a = ap.parse_args()
from accelerate import Accelerator
import evaluator as EV
from evaluator import LlamaEvaluator
from model.kv_rotation import enable_kv_rotation, self_test
from utils.data import chat_affixes, get_tokenizer
from utils.func import process_dtype, get_hfmodel
m = a.name; pth = '/SSD/huggingface/' + ('meta-llama' if 'Llama' in m else 'Qwen'); LT, SEQ = 512, 4096
config = json.load(open({'Qwen3-8B': 'config/qwen3.json', 'Llama-3.1-8B-Instruct': 'config/llama.json', 'Qwen2.5-7B-Instruct': 'config/qwen2.json'}[m]))[m]
self_test(); enable_kv_rotation(parts='kv'); acc = Accelerator()
ev = LlamaEvaluator(config, accelerator=acc, device_map={'': 0}, model_id=f'{pth}/{m}', method={'w': ['awq_table'], 'kv': ['kivi', 'think']}, seqlen=SEQ, min_seqlen=8192, n_sample=128,
                    datasets=['chat:gov_report'], dtype=process_dtype('bfloat16'), bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
                    group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]}, residual_length=128, attn_sink=8,
                    k_quant_scheme='channel', v_quant_scheme='token', loss_func='jsd', last_tokens=LT, awq_table=f'save/awq_table/{m}_w234_g128_pileval128x512_asym_bf16', doc_ids=a.doc_ids)
ds = next(iter(ev.train_loaders)); P = torch.cat([b[0][:, :SEQ - LT] for b in ev.train_loaders[ds]], 0).to('cuda'); tok = get_tokenizer(f'{pth}/{m}', use_fast=True)
eos = tok.eos_token_id; fp = get_hfmodel(f'{pth}/{m}', dtype=torch.bfloat16, device_map={'': 0}).eval()
with torch.no_grad():
    REF = torch.cat([fp.generate(P[c:c + a.bs], attention_mask=torch.ones_like(P[c:c + a.bs]), max_new_tokens=a.G, min_new_tokens=a.G, do_sample=False, num_beams=1,
                                 use_cache=False, pad_token_id=eos, eos_token_id=None)[:, P.shape[1]:] for c in range(0, P.shape[0], a.bs)], 0)   # FP16's own greedy text (no cache: the patched KV-cache classes raised ZeroDivisionError for the plain FP16 model)
print(f'[own] {m}: {P.shape[0]} prompts of {P.shape[1]} tokens, {a.G} new tokens, batch {a.bs}', flush=True)
@torch.no_grad()
def own(model):
    model.eval(); O, tg = [], 0.0
    for c in range(0, P.shape[0], a.bs):
        Pc = P[c:c + a.bs]; t0 = time.time(); g = model.generate(Pc, attention_mask=torch.ones_like(Pc), max_new_tokens=a.G, min_new_tokens=a.G, do_sample=False, num_beams=1, use_cache=True,
                                                                  pad_token_id=eos, eos_token_id=None, output_scores=True, return_dict_in_generate=True); tg += time.time() - t0
        S = torch.stack([s_.float() for s_ in g.scores], 1); seq = g.sequences            # [bs, G, V] (greedy: scores = logits, no warpers)
        for i in range(seq.shape[0]):                                                     # FP16 on the same sequence, positions that predicted each generated token
            lp = fp(seq[i:i + 1, :-1]).logits[0, Pc.shape[1] - 1:].float(); q = S[i].log_softmax(-1); pr = lp.log_softmax(-1); mm = (0.5 * (q.exp() + pr.exp())).clamp_min(1e-7).log()
            jj = 0.5 * ((q.exp() * (q - mm)).sum(-1) + (pr.exp() * (pr - mm)).sum(-1)).clamp_min(0); gen = seq[i, Pc.shape[1]:]; ref = REF[c + i]
            same = (gen == ref).cpu().numpy(); fd = int(np.argmin(same)) if not same.all() else len(same)
            O.append(dict(root=float(jj.sqrt().mean()), jsd=float(jj.mean()), tok=[round(float(x), 5) for x in jj.cpu()], first_div=fd,
                          fp_top1=[round(float(x), 4) for x in pr.exp().max(-1)[0].cpu()], fp_H=[round(float(x), 4) for x in (-(pr.exp() * pr).sum(-1)).cpu()],
                          flip=[int(x) for x in (q.argmax(-1) != pr.argmax(-1)).cpu()]))
    return O, tg
os.makedirs(os.path.dirname(a.out), exist_ok=True); done = {(json.loads(l)['dir'], json.loads(l)['idx']) for l in open(a.out)} if os.path.exists(a.out) else set()
todo = [(d, r) for d in a.dirs for r in csv.DictReader(open(d + '/archs.csv'))][a.shard::a.n_shard]; todo = [(d, r) for d, r in todo if (d, r['idx']) not in done]; todo = todo[:a.limit] if a.limit else todo
with open(a.out, 'a') as fo:
    for n_, (d, r) in enumerate(todo):
        t0 = time.time(); arch = json.loads(r['arch_json']); mod = ev.sample(arch); v, _ = ev.eval(acc, arch, 'loss', model=mod, loss_func='jsd', stride=128, prefill_prompt=True, last_tokens=LT, score='last')
        tj = time.time() - t0; O, tg = own(mod); row = dict(dir=d, idx=r['idx'], J=float(list(v.values())[0]), O=O, sec=round(time.time() - t0, 1), sec_J=round(tj, 1), sec_gen=round(tg, 1))
        fo.write(json.dumps(row) + '\n'); fo.flush(); print(f'[own] {n_ + 1}/{len(todo)} {r["idx"]}: J {row["J"]:.4f} O(root) {np.mean([o["root"] for o in O]):.4f} first div {np.mean([o["first_div"] for o in O]):.1f} J {tj:.0f} s gen {tg:.0f} s total {row["sec"]} s', flush=True)
print('[own] done', flush=True)
