"""E-0093 probe p3 (speed): hybrid90 path (Qwen3.5-4B, fp or W4+KIVI kv2 + PACE48), greedy, first B E-0090 items (or --rows list),
cap tokens. Records per step per row: argmax, top1 / top2 logit, a crc of the fp32 logits row. Which kernels run is decided by the
PYTHONPATH of the process (fla on it -> fast gated-delta kernels; causal_conv1d on it -> fast conv update).
  python hyb_p3.py --arm kv2 --B 8 --rows 0,1,..  --cap 4096 --out results/probes/p3/<name>"""
import argparse, json, os, time, zlib, contextlib
import numpy as np, torch
from transformers import LogitsProcessorList
p = argparse.ArgumentParser(); p.add_argument('--arm', required=True); p.add_argument('--B', type=int, default=8); p.add_argument('--rows')
p.add_argument('--cap', type=int, default=4096); p.add_argument('--out', required=True); a = p.parse_args()
import arms68 as R, mathscore as M
from e61 import Sess61
import fixhybrid93 as FX
from hybrid93_p3 import Proc
import transformers.models.qwen3_5.modeling_qwen3_5 as Q
fast = {n: getattr(getattr(Q, n), '__module__', '?') for n in ('torch_recurrent_gated_delta_rule', 'torch_chunk_gated_delta_rule', 'causal_conv1d_update')}
its = json.load(open(os.environ['E90'] + '/results/items/items.json'))
rows = [int(x) for x in a.rows.split(',')] if a.rows else list(range(a.B)); batch = [its[i] for i in rows]
model, tok = R.load_model(os.environ['M4B']); tok.padding_side = 'left'
ws, winfo = R.set_weights(model, 'bf16' if a.arm == 'fp' else 'awqgptq4')
pace = None
if a.arm != 'fp': pace, _ = R.calibrate_pace(model, tok)
rt = R.ArmRuntime(model, 'a0' if a.arm == 'fp' else 'a4', pace)
enc = tok([tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True) for x in batch], return_tensors='pt', padding=True).to('cuda')
cache = rt.make_cache(); pr = []; pads = (enc['attention_mask'] == 0).sum(1).tolist()
if a.arm != 'fp':
    att = Sess61(model, dict(w=4, wq=None, kv=4, state='fp')).att
    sess = FX.Sess93(model, {i: 2 for i in att}, {i: 2 for i in att}, pads); pr = [Proc(sess, cache, enc['attention_mask'].bool())]
rec = []
def log(ids, sc):
    s = sc.float(); t2 = s.topk(2, -1); rec.append((t2.indices[:, 0].cpu(), t2.values.cpu(), [zlib.crc32(s[r].cpu().numpy().tobytes()) for r in range(s.shape[0])])); return sc
torch.cuda.synchronize(); t0 = time.time()
with torch.no_grad(), rt.context(), (FX.own_positions(pads) if a.arm != 'fp' else contextlib.nullcontext()):
    out = model.generate(**enc, past_key_values=cache, max_new_tokens=a.cap, do_sample=False, pad_token_id=M.EOT, eos_token_id=M.IM_END, logits_processor=LogitsProcessorList(pr + [log]))
torch.cuda.synchronize(); wall = time.time() - t0; new = out[:, enc['input_ids'].shape[1]:].tolist()
os.makedirs(os.path.dirname(a.out), exist_ok=True)
n_tok = [(g.index(M.IM_END) + 1 if M.IM_END in g else len(g)) for g in new]
np.savez(a.out + '.npz', argmax=torch.stack([r[0] for r in rec], 1).numpy(), top=torch.stack([r[1] for r in rec], 1).numpy(), crc=np.array([r[2] for r in rec]).T, gen=np.array(new, dtype=object), rows=np.array(rows), n_tok=np.array(n_tok))
json.dump(dict(arm=a.arm, B=len(rows), rows=rows, cap=a.cap, wall_s=wall, steps=len(rec), tokens=sum(n_tok), n_tok=n_tok, tok_per_s=sum(n_tok) / wall, step_per_s=len(rec) / wall, kernels=fast, peak_gib=torch.cuda.max_memory_allocated() / 2**30), open(a.out + '.json', 'w'))
print('[p3]', a.out, dict(wall=wall, steps=len(rec), tokens=sum(n_tok), kernels=fast), flush=True)
