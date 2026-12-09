"""E-0054 exec_3: PACE-4/8 32K PPL with the PUBLISHED configuration (PACE Table 2 'head allocation, key axis', 6.44
resident bits = int8 k/v decode buffer; the local pace48() preset uses an int4 key buffer = the paper's 6.82-bit variant).
Protocol (PACE 7.3 / Table 2): WikiText-103 test, 32,768-token windows, 4B; paper full-precision PPL 7.713, PACE-4/8 7.687.
The paper gives no stride/window count; protocol variants for the control are recorded as diagnostics.
--variants: name=start:join, e.g. repo=16384:\\n (statequant presets_loss.py: calibration on the first 8x2048 tokens, windows after).
"""
import argparse, json, math, time
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
import statequant as sq
from statequant.schedule import Schedule

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--presets", default="none,pace48_int8buf")
p.add_argument("--variants", default="repo=16384:nl")
p.add_argument("--seq", type=int, default=32768)
p.add_argument("--out", required=True)
a = p.parse_args()
from datasets import load_dataset
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda").eval()
txt = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")["text"]


def mk(name):
    if name == "none":
        return None
    q = sq.pace48()
    if name == "pace48_int8buf":
        q.schedule = Schedule(prefill=256, decode=8, buffer_bits=8, buffer="kv", buffer_in_prefill=True)
    elif name != "pace48":
        raise ValueError(name)
    return q


@torch.no_grad()
def window_nll(w):
    h = model.model(input_ids=w[None].cuda(), use_cache=False).last_hidden_state[0]
    tot = 0.0
    for s in range(0, h.shape[0] - 1, 2048):
        e = min(s + 2048, h.shape[0] - 1)
        tot += F.cross_entropy(model.lm_head(h[s:e]).float(), w[s + 1:e + 1].cuda(), reduction="sum").item()
    return tot, h.shape[0] - 1


f = open(a.out, "a")
for var in a.variants.split(","):
    vname, spec = var.split("=")
    start, join = spec.split(":")
    start = int(start); sep = {"nl": "\n", "none": "", "nn": "\n\n"}[join]
    ids = tok(sep.join(txt), return_tensors="pt").input_ids[0]
    n = (len(ids) - start) // a.seq
    x = ids[start:start + n * a.seq].view(n, a.seq)
    calib = ids[:8 * 2048].view(8, 2048)
    print(f"variant {vname}: {len(ids)} tokens, start {start}, join {join}, {n} windows", flush=True)
    for name in a.presets.split(","):
        t0 = time.time(); q = mk(name)
        if q is not None and q.needs_calibration:
            q = sq.calibrate(model, q, calib, period=getattr(q, "calibration_period", 256)) or q
        rep = sq.report(model, q) if q is not None else sq.report(model, sq.Identity(32), sq.per_token())
        tot_all, n_all = 0.0, 0
        for i in range(n):
            if q is None:
                tot, k = window_nll(x[i])
            else:
                with sq.apply(model, q):
                    tot, k = window_nll(x[i])
            tot_all += tot; n_all += k
            f.write(json.dumps(dict(kind="window", model=a.model, variant=vname, preset=name, window=i, nll=tot / k, ppl=math.exp(tot / k), n_tok=k)) + "\n"); f.flush()
        row = dict(kind="summary", model=a.model, variant=vname, preset=name, seq=a.seq, windows=n, start=start, join=join,
                   nll=tot_all / n_all, ppl=math.exp(tot_all / n_all), n_tok=n_all, sec=time.time() - t0,
                   resident_bits=rep["resident_bits_per_value"], payload_bits=rep["payload_bits_per_value"],
                   buffer_bits=rep["buffer_bits_per_value"], bytes_note="packing-formula estimate, not measured residency")
        f.write(json.dumps(row) + "\n"); f.flush(); print(json.dumps(row), flush=True)
