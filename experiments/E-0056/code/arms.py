"""E-0056 restore arms for one allocation: teacher-forced replays at the first divergent step of EVERY eligible event.
    python3 -u arms.py --alloc I --gen DIR --heads DIR/heads.json --out DIR [--items a-b] [--sanity]
Arms (prereg "Arms"), all on the same quantized model and the same replay prefix (E-0044 panel.py rule):
  r0      no restore
  qkS     FP16 W_q rows of the 16 heads S + FP16 W_k rows of their KV groups G
  kG      FP16 W_k rows of G only (keys recomputed, then stored with the allocation's KIVI / ThinK compression)
  kcG     FP16 key cache for G (RestoreCache: unquantized, unpruned keys of the same forward), weights quantized
  kR      FP16 W_k rows of the prompt's random groups R (heads.json draws, prompt index = alloc*100 + item)
  qkR     FP16 W_q rows of R_q + FP16 W_k rows of R
  full_qk every W_q / W_k row at FP16 (whole-matrix copy)
FP16 rows = FP16 master weights times the allocation's qkv AWQ scales (common.fp16_qk_scaled): the scale tuple, the
folded input norm and every other weight are unchanged; verify_scaled asserts that re-quantizing them reproduces the
model's W_q / W_k bit-exactly. Recovery = E-0044's rule (argmax from the exact replay prefix agrees with gold through
the original wrong-character position; a correct token ending before it is continued greedily in the same arm).
Margins (r0, kG, qkS, kcG): per head of S, source-minus-best-distractor attention logit (q.k * scaling) at the scored
query with the pre-compression keys and with the read-back keys (common.head_margins). Source = prompt token holding
the gold value char the scored step must emit; distractors = prompt tokens overlapping any other record's value.
--sanity (smoke only): also qkS_all (every query head and KV group through the per-head RowRestore path; must equal
full_qk) and r2_rebuild (E-0044's r2: model rebuilt with the 16-bit q/k arch, whose qkv scale lookup differs)."""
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
ap.add_argument("--heads", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--items", default="0-99")
ap.add_argument("--sanity", action="store_true")
args = ap.parse_args()
OUT = Path(args.out).resolve()
OUT.mkdir(parents=True, exist_ok=True)
GEN = Path(args.gen).resolve()
HP = Path(args.heads).resolve()
lo, hi = map(int, args.items.split("-"))

import hashlib
import torch

L, NKV, NH, D, GRP = C.L_, C.NKV_, C.NH_, C.HD_, C.GRP_
MAXCONT = 40
T0 = time.time()
heads = json.loads(HP.read_text())
sha = hashlib.sha256(HP.read_bytes()).hexdigest()
assert (HP.parent / "heads.sha256").read_text().split()[0] == sha
S = [tuple(x) for x in heads["S"]]
G = [tuple(x) for x in heads["G"]]
LS = sorted({l for l, _ in S})
draw = {d["prompt_index"]: d for d in heads["draws"]}
rows = [json.loads(l) for l in (GEN / f"gen_{args.alloc}.jsonl").read_text().splitlines() if l.strip()]
rows = {r["item"]: r for r in rows if lo <= r["item"] <= hi}
events = sorted(i for i, r in rows.items() if r["event"] and r["event"]["eligible"])
path = OUT / f"arms_{args.alloc}.jsonl"
done = {json.loads(l)["item"] for l in path.read_text().splitlines() if l.strip()} if path.exists() else set()
todo = [i for i in events if i not in done]
print(f"[arms] alloc {args.alloc}: {len(events)} eligible events, {len(todo)} to do; heads sha {sha[:12]}", flush=True)
if not todo:
    sys.exit(0)
assert all(rows[i]["heads_sha256"] == sha for i in todo), "gen rows were generated under another heads.json"

config, frame, tok, ev = C.build_evaluator()
alloc = C.allocations()[args.alloc]
RC = C.make_cache_class56()
C.install_capture()
EOS = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
FULL = torch.ones(NKV, D, dtype=torch.bool, device="cuda")


def group_masks(groups):
    m = [None] * L
    for l, g in groups:
        if m[l] is None:
            m[l] = torch.zeros(NKV, D, dtype=torch.bool, device="cuda")
        m[l][g] = True
    return m


KCG = group_masks(G)


def summary(logits, ext):
    lp = torch.log_softmax(logits, -1)
    top = torch.topk(logits, 5)
    g = max(ext, key=lambda t: float(logits[t]))
    return dict(top5=[int(x) for x in top.indices], top5_str=[tok.decode([int(x)]) for x in top.indices],
                top5_lp=[round(float(lp[i]), 4) for i in top.indices], margin=round(float(top.values[0] - top.values[1]), 4),
                gold_tok=int(g), gold_str=tok.decode([g]), gold_lp=round(float(lp[g]), 4),
                gold_rank=int((logits > logits[g]).sum()))


def arm(model, r, pr, masks, margins, src=None, distr=None):
    e = r["event"]
    s = e["scored_step"]
    prefix = r["generated_ids"][:s]
    check = lambda q: C.replay_status(tok.decode(q, skip_special_tokens=True), e["prefix_len_chars"], e["wrong_char_pos"],
                                      e["value_start"], r["answer"], ended=q[-1] in EOS)
    cache = RC(model.config.kivi_config, masks=masks, rec_layers=LS if margins else ())
    cap = C.Capture(LS) if margins else None
    lg, cache = C.run_prefix_capture(model, pr["ids"], prefix, cache, cap)
    first = int(lg.argmax())
    out = dict(summary=summary(lg, e["gold_ext_tokens"]), argmax=first)
    if margins:
        scaling = model.model.layers[0].self_attn.scaling
        mp, mr = C.head_margins(cap, cache, S, scaling, src, distr)
        out.update(m_pre=[round(x, 4) for x in mp], m_read=[round(x, 4) for x in mr],
                   m_pre_mean=round(sum(mp) / len(mp), 5), m_read_mean=round(sum(mr) / len(mr), 5))
        del cap
    seq = list(prefix) + [first]
    status = check(seq)
    n_cont = 0
    while status == "short" and n_cont < MAXCONT:
        res = model.model(input_ids=torch.tensor([[seq[-1]]], device="cuda"), past_key_values=cache, use_cache=True)
        seq.append(int(model.lm_head(res.last_hidden_state[:, -1])[0].float().argmax()))
        n_cont += 1
        status = check(seq)
    out.update(recovered=status == "ok", status=status, n_cont=n_cont, replay_tokens=seq[s:],
               replay_text=tok.decode(seq[s:], skip_special_tokens=True))
    del cache
    torch.cuda.empty_cache()
    return out, lg


class FullQK:
    """Every W_q / W_k at FP16 (whole-matrix copy of the scaled FP16 weights); restored on exit."""

    def __init__(self, model, fp):
        self.model, self.fp, self.saved = model, fp, []

    def __enter__(self):
        for l in range(L):
            at = self.model.model.layers[l].self_attn
            for W, w in ((at.q_proj.weight, self.fp[l][0]), (at.k_proj.weight, self.fp[l][1])):
                self.saved.append((W, W.data.clone()))
                W.data.copy_(w)
        return self

    def __exit__(self, *a):
        for W, old in self.saved:
            W.data.copy_(old)
        self.saved = []


res = {}
with torch.inference_mode():
    model = C.sample(ev, alloc["arch"])
    BK = C.backend(model)
    arch_w = alloc["arch"]["q"]["w"]
    fp = C.fp16_qk_scaled(ev, arch_w)
    worst, rel = C.verify_scaled(ev, model, arch_w, fp)
    assert worst == 0.0, f"re-quantized scaled FP16 W_q/W_k differ from the model's weights by {worst}"
    kc = model.config.kivi_config
    env = dict(alloc=args.alloc, name=alloc["name"], budget=alloc["budget"], heads_sha256=sha, backend=BK,
               verify_scaled_max_abs_diff=worst, qk_rel_err_mean=sum(rel) / len(rel),
               k_bits=list(kc.k_bits), k_pruning_dim=list(kc.k_pruning_dim),
               w_bits_q=list(arch_w["self_attn.q_proj"]), w_bits_k=list(arch_w["self_attn.k_proj"]),
               n_params_cast_fp16=model._e0044_n_cast_fp16, sanity=args.sanity)
    (OUT / f"arms_{args.alloc}.env.json").write_text(json.dumps(env, indent=1))
    print("[arms] env " + json.dumps(env), flush=True)
    for i in todo:
        r = rows[i]
        e = r["event"]
        t = time.time()
        pr = C.make_prompt(tok, args.alloc, i)
        assert pr["prompt_hash"] == r["prompt_hash"]
        lay = C.value_layout(tok, pr)
        k = e["prefix_len_chars"] - e["value_start"]
        src = C.source_pos(lay, k)
        distr = lay["distractor_pos"]
        d = draw[args.alloc * 100 + i]
        R = [tuple(x) for x in d["R"]]
        Rq = [tuple(x) for x in d["R_q"]]
        A, LG = {}, {}
        A["r0"], LG["r0"] = arm(model, r, pr, None, True, src, distr)
        with C.RowRestore(model, fp, q_heads=S, k_groups=G):
            A["qkS"], _ = arm(model, r, pr, None, True, src, distr)
        with C.RowRestore(model, fp, k_groups=G):
            A["kG"], _ = arm(model, r, pr, None, True, src, distr)
        A["kcG"], _ = arm(model, r, pr, KCG, True, src, distr)
        with C.RowRestore(model, fp, k_groups=R):
            A["kR"], _ = arm(model, r, pr, None, False)
        with C.RowRestore(model, fp, q_heads=Rq, k_groups=R):
            A["qkR"], _ = arm(model, r, pr, None, False)
        with FullQK(model, fp):
            A["full_qk"], LG["full_qk"] = arm(model, r, pr, None, False)
        extra = {}
        if args.sanity:
            allq = [(l, h) for l in range(L) for h in range(NH)]
            allk = [(l, g) for l in range(L) for g in range(NKV)]
            with C.RowRestore(model, fp, q_heads=allq, k_groups=allk):
                A["qkS_all"], LG["qkS_all"] = arm(model, r, pr, None, False)
            extra["qkS_all_vs_full_qk_max_abs_logit_diff"] = float((LG["qkS_all"] - LG["full_qk"]).abs().max())
            extra["qkS_all_equals_full_qk"] = (A["qkS_all"]["recovered"] == A["full_qk"]["recovered"]
                                               and A["qkS_all"]["argmax"] == A["full_qk"]["argmax"]
                                               and extra["qkS_all_vs_full_qk_max_abs_logit_diff"] == 0.0)
        mins = A["r0"]["m_read"]
        res[i] = dict(alloc=args.alloc, name=alloc["name"], budget=alloc["budget"], item=i, item_id=r["item_id"],
                      prompt_index=args.alloc * 100 + i, prompt_hash=r["prompt_hash"], scored_step=e["scored_step"],
                      divergence_type=e["divergence_type"], parsed=e["parsed"], answer=r["answer"],
                      wrong_token=e["wrong_token"], wrong_token_str=e["wrong_token_str"],
                      r0_reproduces=A["r0"]["argmax"] == e["wrong_token"], lm_margin_gen=r["steps"][e["scored_step"]]["margin"],
                      source_pos=src, gold_char_index=k, n_distractor_tokens=len(distr),
                      layer=S[min(range(len(S)), key=lambda j: mins[j])][0],
                      R=R, R_q=Rq, arms=A, **extra,
                      suffix32_text=tok.decode(r["generated_ids"][e["scored_step"]:e["scored_step"] + 32], skip_special_tokens=True),
                      seconds=round(time.time() - t, 1))
        print(f"[arms] alloc {args.alloc} item {i} " + " ".join(f"{a}={int(v['recovered'])}" for a, v in A.items())
              + f" r0rep={res[i]['r0_reproduces']} {res[i]['seconds']}s", flush=True)
        if not args.sanity:
            with open(path, "a") as f:
                f.write(json.dumps(res[i]) + "\n")
    if args.sanity:                                   # E-0044's r2: rebuilt with 16-bit q/k (other scale lookup)
        model = C.sample(ev, C.qk_fp16(alloc["arch"]))
        diffs = []
        for l in range(L):
            at = model.model.layers[l].self_attn
            diffs.append(max(float((at.q_proj.weight - fp[l][0]).abs().max()), float((at.k_proj.weight - fp[l][1]).abs().max())))
        for i in todo:
            pr = C.make_prompt(tok, args.alloc, i)
            res[i]["arms"]["r2_rebuild"], _ = arm(model, rows[i], pr, None, False)
            res[i]["r2_rebuild_qk_weight_max_abs_diff_vs_scaled_fp16"] = max(diffs)
            res[i]["r2_rebuild_layers_with_weight_diff"] = sum(d > 0 for d in diffs)
        with open(path, "a") as f:
            for i in todo:
                f.write(json.dumps(res[i]) + "\n")
print(f"[arms] alloc {args.alloc} done {time.time() - T0:.0f}s", flush=True)
