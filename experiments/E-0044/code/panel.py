"""E-0044 restore panel for one allocation: teacher-forced replays at the first divergent step.
    python3 -u panel.py --alloc I --gen DIR --panel DIR/panel.json --heads DIR/heads.json --out DIR
Arms: r0 no restore; r1 full FP16 key cache; ta / tb targeted FP16 key restores (heads.json units); then the model is
rebuilt with FP16 W_q, W_k: r2 (no cache restore), r3 (+ full key restore).
Recovery (every arm): from the exact replay prefix, the argmax token's value characters agree with gold and the text
reaches the original wrong-character position; a correct token ending before it is continued greedily (same arm).
BLINDING: for ta / tb only two per-event indicators are written: disagree = exactly one of the two recovers,
union = at least one recovers. Their individual outcomes and logits are never written or printed."""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

ap = argparse.ArgumentParser()
ap.add_argument("--alloc", type=int, required=True)
ap.add_argument("--gen", required=True)
ap.add_argument("--panel", required=True)
ap.add_argument("--heads", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)

import torch

L, NKV, D, NP = 36, 8, 128, 64
MAXCONT = 40
T0 = time.time()
panel = json.loads(Path(args.panel).read_text()).get(str(args.alloc), [])
rows = {json.loads(l)["item"]: json.loads(l) for l in (Path(args.gen) / f"gen_{args.alloc}.jsonl").read_text().splitlines() if l.strip()}
heads = json.loads(Path(args.heads).read_text())
path = OUT / f"panel_{args.alloc}.jsonl"
done = {json.loads(l)["item"] for l in path.read_text().splitlines() if l.strip()} if path.exists() else set()
todo = [i for i in panel if i not in done]
print(f"[panel] alloc {args.alloc}: {len(panel)} events, {len(todo)} to do", flush=True)
if not todo:
    sys.exit(0)

config, frame, tok, ev = C.build_evaluator()
alloc = C.allocations()[args.alloc]
RC = C.make_cache_class()


def masks_from(units):
    m = [torch.zeros(NKV, D, dtype=torch.bool, device="cuda") for _ in range(L)]
    for l, g, p in units:
        m[l][g, p] = True
        m[l][g, p + NP] = True
    return [x if bool(x.any()) else None for x in m]


FULL = [torch.ones(NKV, D, dtype=torch.bool, device="cuda") for _ in range(L)]
TA, TB = masks_from(heads["ta_units"]), masks_from(heads["tb_units"])


def summary(logits, ext):
    lp = torch.log_softmax(logits, -1)
    top = torch.topk(logits, 5)
    g = max(ext, key=lambda t: float(logits[t]))
    return dict(top5=[int(x) for x in top.indices], top5_str=[tok.decode([int(x)]) for x in top.indices],
                top5_lp=[round(float(lp[i]), 4) for i in top.indices], margin=round(float(top.values[0] - top.values[1]), 4),
                gold_tok=int(g), gold_str=tok.decode([g]), gold_lp=round(float(lp[g]), 4),
                gold_rank=int((logits > logits[g]).sum()))


def check(text, pre_len, w, vstart, answer):
    """'ok' = reached w with all value chars correct, 'bad' = a wrong char, 'short' = correct so far, before w."""
    vend = vstart + len(answer)
    for pos in range(pre_len, min(len(text), vend)):
        if text[pos] != answer[pos - vstart]:
            return "bad"
    if len(text) > w:
        return "ok"
    return "short" if len(text) > pre_len else "bad"         # nothing emitted (e.g. a special token) is not a copy step


def arm(model, r, masks, record_err=False, keep=True):
    e = r["event"]
    s = e["scored_step"]
    pr = C.make_prompt(tok, args.alloc, r["item"])
    assert pr["prompt_hash"] == r["prompt_hash"]
    prefix = r["generated_ids"][:s]
    cache = RC(model.config.kivi_config, masks=masks, record_err=record_err)
    logits, cache = C.run_prefix(model, pr["ids"], prefix, cache, n_logits_from=len(prefix))
    lg = logits[-1]
    first = int(lg.argmax())
    seq = list(prefix) + [first]
    out = dict(summary=summary(lg, e["gold_ext_tokens"]) if keep else None, argmax=first)
    status = check(tok.decode(seq, skip_special_tokens=True), e["prefix_len_chars"], e["wrong_char_pos"], e["value_start"], r["answer"])
    n_cont = 0
    while status == "short" and n_cont < MAXCONT:
        res = model.model(input_ids=torch.tensor([[seq[-1]]], device="cuda"), past_key_values=cache, use_cache=True)
        seq.append(int(model.lm_head(res.last_hidden_state[:, -1])[0].float().argmax()))
        n_cont += 1
        status = check(tok.decode(seq, skip_special_tokens=True), e["prefix_len_chars"], e["wrong_char_pos"], e["value_start"], r["answer"])
    out.update(recovered=status == "ok", n_cont=n_cont)
    if keep:
        out["replay_tokens"] = seq[s:]
        out["replay_text"] = tok.decode(seq[s:], skip_special_tokens=True)
    if record_err:
        out["kerr"] = [round(cache.kerr.get(l, float("nan")), 5) for l in range(L)]
    del cache
    torch.cuda.empty_cache()
    return out


res = {i: {} for i in todo}
with torch.inference_mode():
    model = C.sample(ev, alloc["arch"])
    BK = C.backend(model)
    print("[panel] backend " + json.dumps(BK), flush=True)
    for i in todo:
        r = rows[i]
        t = time.time()
        a0 = arm(model, r, None, record_err=True)
        a1 = arm(model, r, FULL)
        xa = arm(model, r, TA, keep=False)["recovered"]
        xb = arm(model, r, TB, keep=False)["recovered"]
        res[i] = dict(r0=a0, r1=a1, disagree=int(xa != xb), union=int(xa or xb), sA=time.time() - t)
        del xa, xb
        print(f"[panel] alloc {args.alloc} item {i} phase A {res[i]['sA']:.0f}s", flush=True)
    model = C.sample(ev, C.qk_fp16(alloc["arch"]))
    BK2 = C.backend(model)
    assert BK2["attn_implementation"] == BK["attn_implementation"], (BK, BK2)
    with open(path, "a") as f:
        for i in todo:
            r = rows[i]
            t = time.time()
            a2 = arm(model, r, None)
            a3 = arm(model, r, FULL)
            e = r["event"]
            kerr = res[i]["r0"].pop("kerr")
            row = dict(alloc=args.alloc, name=alloc["name"], budget=alloc["budget"], item=i, item_id=r["item_id"],
                       prompt_hash=r["prompt_hash"], scored_step=e["scored_step"], divergence_type=e["divergence_type"],
                       parsed=e["parsed"], answer=r["answer"], wrong_token=e["wrong_token"], wrong_token_str=e["wrong_token_str"],
                       r0_reproduces=res[i]["r0"]["argmax"] == e["wrong_token"],
                       lm_margin_gen=r["steps"][e["scored_step"]]["margin"],
                       kerr=kerr, kerr_max_layer=max(range(L), key=lambda l: (kerr[l] if kerr[l] == kerr[l] else -1)),
                       r0=res[i]["r0"], r1=res[i]["r1"], r2=a2, r3=a3,
                       disagree=res[i]["disagree"], union=res[i]["union"],
                       suffix32=r["generated_ids"][e["scored_step"]:e["scored_step"] + 32],
                       suffix32_text=tok.decode(r["generated_ids"][e["scored_step"]:e["scored_step"] + 32], skip_special_tokens=True),
                       seconds=round(res[i]["sA"] + time.time() - t, 1),
                       attn_implementation=BK["attn_implementation"], gpu=BK["gpu"])
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(f"[panel] alloc {args.alloc} item {i} done {row['seconds']}s", flush=True)
print(f"[panel] alloc {args.alloc} done {time.time() - T0:.0f}s", flush=True)
