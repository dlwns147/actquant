"""E-0093 step 7 speed: hyb93b engine vs the hybrid90 / hybrid93 HF path, Qwen3.5-4B kv2 arm (W4 AWQ + KIVI KV2 + PACE48),
B = 50 E-0090 items (shard 0), greedy (both), no stop, --n new tokens per item. HF path: one left-padded batch of 50,
DynamicCache, Sess93 KIVI processor + own_positions PACE (= hybrid93.py's kv2 path; cap 32,768 there only bounds generate).
Engine: B = 50 as two 32-slot slices, buffers allocated for max_prompt + 32,768 (the 32K cap). tokens/s = 50 * n / wall
(prefill included in both), plus the engine's per-call decode time. Peak memory per path."""
import argparse, json, os, time
import torch
from transformers import LogitsProcessorList
p = argparse.ArgumentParser(); p.add_argument('--n', type=int, default=2048); p.add_argument('--bs', type=int, default=50)
p.add_argument('--out', required=True); p.add_argument('--skip_hf', action='store_true'); a = p.parse_args()
import arms68 as R, fixhybrid93 as FX, hyb93b as H
model, tok = R.load_model(os.environ['M4B']); tok.padding_side = 'left'
R.set_weights(model, 'awqgptq4'); pace = R.calibrate_pace(model, tok)[0]; rt = R.ArmRuntime(model, 'a4', pace)
for q in model.parameters(): q.requires_grad_(False)
its = json.load(open(os.environ['E90'] + '/results/items/items.json'))[:a.bs]
texts = [tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True) for x in its]
res = dict(n=a.n, B=a.bs, arm='kv2 (W4 + KIVI2 + PACE48)', greedy=True)
att = H.Engine(model).att; kb = {i: 2 for i in att}


class Proc:
    def __init__(s, sess, cache, pmask): s.sess, s.cache, s.pmask = sess, cache, pmask
    def __call__(s, ids, sc):
        T = s.cache.layers[s.sess.att[0]].keys.shape[-2]; B = s.pmask.shape[0]
        v = torch.cat([s.pmask, torch.ones(B, T - s.pmask.shape[1], dtype=torch.bool, device=s.pmask.device)], 1)
        s.sess.after_forward(s.cache, v); return sc


if not a.skip_hf:
    torch.cuda.reset_peak_memory_stats(); enc = tok(texts, return_tensors='pt', padding=True).to('cuda')
    pads = (enc['attention_mask'] == 0).sum(1).tolist(); cache = rt.make_cache(); sess = FX.Sess93(model, kb, kb, pads)
    torch.cuda.synchronize(); t0 = time.time()
    with torch.no_grad(), rt.context(), FX.own_positions(pads):
        out = model.generate(**enc, past_key_values=cache, max_new_tokens=a.n, min_new_tokens=a.n, do_sample=False, pad_token_id=248044, eos_token_id=None,
                             logits_processor=LogitsProcessorList([Proc(sess, cache, enc['attention_mask'].bool())]))
    torch.cuda.synchronize(); w = time.time() - t0
    res['hf'] = dict(wall=w, tok_s=a.bs * a.n / w, peak_gib=torch.cuda.max_memory_allocated() / 2**30, new=out.shape[1] - enc['input_ids'].shape[1])
    print('[bench] hf', res['hf'], flush=True); del out, cache, sess; torch.cuda.empty_cache()

torch.cuda.reset_peak_memory_stats()
eng = H.Engine(model, kvb=kb, pace_on=True); ids = [tok(t)['input_ids'] for t in texts]
Tmax = ((max(len(x) for x in ids) + 32768 + 511) // 512) * 512
items = [dict(ids=x, cap=a.n, key=k) for k, x in enumerate(ids)]
st = {}; dts = []
orig = eng.step
def timed(sl, toks):
    torch.cuda.synchronize(); t = time.time(); r = orig(sl, toks); torch.cuda.synchronize(); dts.append(time.time() - t); return r
eng.step = timed
torch.cuda.synchronize(); t0 = time.time()
with torch.no_grad(), rt.context():
    st = eng.run(items, a.bs, Tmax, H.greedy, log=print)
torch.cuda.synchronize(); w = time.time() - t0
dts.sort()
res['engine'] = dict(wall=w, tok_s=a.bs * a.n / w, Tmax=Tmax, calls=st['calls'], peak_gib=torch.cuda.max_memory_allocated() / 2**30,
                     call_ms_median=1000 * dts[len(dts) // 2], call_ms_p90=1000 * dts[int(len(dts) * .9)], decode_s=sum(dts))
print('[bench] engine', res['engine'], flush=True)
json.dump(res, open(a.out, 'w'), indent=1)
