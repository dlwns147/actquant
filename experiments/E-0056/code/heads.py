"""E-0056 FP16 head selection (prereg "Head selection"), written BEFORE any verdict prompt exists.
    python3 -u heads.py --out <dir> [--n_prompts 50] [--n_sanity 20]
1. Retrieval score (Wu et al. 2024 copy-paste attention) of every query head of the FP16 Qwen3-8B (torch.float16,
   sdpa) on 50 json_kv prompts of seed 56001: greedy decode; at every decode step whose emitted token's characters lie
   inside the gold value (a copied token), a head scores a hit when the argmax of its attention logits (q.k over every
   cached position) is the prompt token holding the gold value character that the step copies (its first value char).
   score = hits / copied steps (pooled over prompts).
2. S = top 16 by score (ties: layer, head ascending) under the cap "at most 4 of a layer's 8 KV groups in G" (a head
   that would add a 5th group of its layer is skipped); the uncapped top 16 is frozen beside it with the number of
   heads the cap replaced. G = the KV groups (h // 4) of S.
3. R / R_q drawn ONCE PER PROMPT for the 1,000 verdict prompts (prompt index p = alloc * 100 + item, Random(56 + p)):
   in every layer with k selected groups, k groups drawn (rng.sample, sorted candidate list) from that layer's 8 - k
   unselected groups; selected groups (ascending) paired with the drawn groups in drawn order; in each drawn group as
   many query heads (rng.sample of its 4) as S has in the paired selected group. Feasibility checked.
4. heads.json written and its sha256 printed; then (separate step, after the freeze) the FP16 sanity: 20 prompts of
   seed 56002 (neither head-scoring nor verdict prompts) -> divergence events (expected 0)."""
import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--n_prompts", type=int, default=50)
ap.add_argument("--n_sanity", type=int, default=20)
ap.add_argument("--n_verdict_prompts", type=int, default=1000)
args = ap.parse_args()
OUT = Path(args.out).resolve()
OUT.mkdir(parents=True, exist_ok=True)

MT5 = C.tf5_init()
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, AttentionInterface

L, NH, NKV, GRP = C.L_, C.NH_, C.NKV_, C.GRP_
T0 = time.time()
tok = AutoTokenizer.from_pretrained(C.MODEL, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(C.MODEL, dtype=torch.float16, device_map={"": 0},
                                             attn_implementation="sdpa", local_files_only=True).eval()
assert {p.dtype for p in model.parameters()} == {torch.float16}
BK = C.backend(model)
assert BK["attn_implementation"] == "sdpa", BK

# ---- argmax capture: wrap the registered 'sdpa' function (decode steps only) ----
SDPA = ALL_ATTENTION_FUNCTIONS["sdpa"]
ARG = {}
ARMED = [False]


def capture_sdpa(module, query, key, value, attention_mask, **kw):
    if ARMED[0] and query.shape[-2] == 1:
        q = query[0, :, 0, :].float()                                      # (32, 128)
        k = key[0].float()                                                 # (8, T, 128)
        s = torch.einsum("gjd,gtd->gjt", q.view(NKV, GRP, -1), k)          # (8, 4, T)
        ARG[module.layer_idx] = s.reshape(NH, -1).argmax(-1).cpu()        # (32,)
    return SDPA(module, query, key, value, attention_mask, **kw)


AttentionInterface.register("sdpa", capture_sdpa)
assert ALL_ATTENTION_FUNCTIONS["sdpa"] is capture_sdpa

hits = torch.zeros(L, NH, dtype=torch.float64)
n_copied = 0
EOS = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
prompt_rows = []
with torch.inference_mode():
    for item in range(args.n_prompts):
        pr = C.make_prompt(tok, 0, item, seed=C.HEAD_SEED)
        lay = C.value_layout(tok, pr)
        ids = pr["ids"]
        cache = DynamicCache()
        model.model(input_ids=torch.tensor([ids[:-1]], device="cuda"), past_key_values=cache, use_cache=True)
        t, gen, n_cp, n_hit_best = ids[-1], [], 0, 0
        for step in range(C.MAXNEW):
            ARMED[0] = True
            r = model.model(input_ids=torch.tensor([[t]], device="cuda"), past_key_values=cache, use_cache=True)
            ARMED[0] = False
            t = int(model.lm_head(r.last_hidden_state[:, -1])[0].float().argmax())
            prev_text = tok.decode(gen, skip_special_tokens=True)
            gen.append(t)
            text = tok.decode(gen, skip_special_tokens=True)
            start, parsed = C.value_span(text, pr["key"], pr["answer"])
            # copied step: the new token's first char lies inside the emitted value and equals gold there
            if start is not None and start <= len(prev_text) < start + len(pr["answer"]) and len(text) > len(prev_text):
                k = len(prev_text) - start
                if text[len(prev_text)] == pr["answer"][k]:
                    src = C.source_pos(lay, k)
                    n_cp += 1
                    for l in range(L):
                        hits[l] += (ARG[l] == src).double()
            if t in EOS or "\n" in text.strip():
                break
        n_copied += n_cp
        prompt_rows.append(dict(item_id=pr["item_id"], prompt_hash=pr["prompt_hash"], n_prompt=len(ids), copied_steps=n_cp,
                                text=text, correct=C.value_span(text, pr["key"], pr["answer"])[1] == pr["answer"]))
        print(f"[heads] {item} copied {n_cp} correct {prompt_rows[-1]['correct']} {text.strip()[:50]!r}", flush=True)
AttentionInterface.register("sdpa", SDPA)

score = hits / max(n_copied, 1)
order = sorted(((float(score[l, h]), l, h) for l in range(L) for h in range(NH)), key=lambda x: (-x[0], x[1], x[2]))
uncapped = [(l, h) for _, l, h in order[:16]]
S, Gl, skipped = [], {}, []
for sc, l, h in order:
    if len(S) == 16:
        break
    g = h // GRP
    groups = Gl.setdefault(l, [])
    if g not in groups and len(groups) >= 4:
        skipped.append([l, h, round(sc, 4)])
        continue
    if g not in groups:
        groups.append(g)
    S.append((l, h))
G = sorted({(l, h // GRP) for l, h in S})
assert all(len(v) <= 4 for v in Gl.values())

# ---- per-prompt random draws (frozen before any verdict prompt) ----
draws = []
for p in range(args.n_verdict_prompts):
    rng = random.Random(56 + p)
    R, Rq = [], []
    for l in sorted({l for l, _ in G}):
        sel = sorted(g for ll, g in G if ll == l)
        cand = sorted(set(range(NKV)) - set(sel))
        assert len(cand) >= len(sel), f"layer {l}: {len(sel)} selected groups, {len(cand)} unselected (infeasible)"
        drawn = rng.sample(cand, len(sel))
        for gs, gr in zip(sel, drawn):
            nq = sum(1 for ll, h in S if ll == l and h // GRP == gs)
            R.append((l, gr))
            Rq += [(l, gr * GRP + j) for j in sorted(rng.sample(range(GRP), nq))]
    assert not set(R) & set(G) and len(R) == len(G) and len(Rq) == len(S)
    draws.append(dict(prompt_index=p, alloc=p // 100, item=p % 100, R=R, R_q=Rq))

heads = dict(
    rule="retrieval score = fraction of copied decode steps whose head attention-logit argmax is the prompt token holding the copied gold value char (Wu et al. 2024 copy-paste); FP16 Qwen3-8B, sdpa; json_kv seed 56001",
    n_prompts=args.n_prompts, n_copied_steps=n_copied, n_prompts_correct=sum(r["correct"] for r in prompt_rows),
    head_prompt_hashes=[r["prompt_hash"] for r in prompt_rows],
    scores=[[round(float(score[l, h]), 5) for h in range(NH)] for l in range(L)],
    S=S, G=G, groups_per_layer={str(l): sorted(v) for l, v in sorted(Gl.items())},
    uncapped_top16=uncapped, cap_changed_membership=sorted(set(uncapped)) != sorted(set(S)),
    n_replaced_by_cap=len(set(uncapped) - set(S)), skipped_by_cap=skipped,
    S_scores=[round(float(score[l, h]), 5) for l, h in S], score_17th=order[16][0],
    random_seed_rule="Random(56 + prompt_index), prompt_index = alloc*100 + item", draws=draws,
    feasible=True, model_dtype=str(next(model.parameters()).dtype), backend=BK, seconds=round(time.time() - T0, 1))
blob = json.dumps(heads)
(OUT / "heads.json").write_text(blob)
sha = hashlib.sha256(blob.encode()).hexdigest()
(OUT / "heads.sha256").write_text(sha + "  heads.json\n")
with open(OUT / "head_prompts.jsonl", "w") as f:
    for r in prompt_rows:
        f.write(json.dumps(r) + "\n")
print(f"[heads] S {S}\n[heads] G {G}\n[heads] uncapped replaced {heads['n_replaced_by_cap']}; copied steps {n_copied}; "
      f"sha256 {sha}; {time.time() - T0:.0f}s", flush=True)

# ---------------- FP16 sanity (after the freeze): 20 prompts of seed 56002 ----------------
hexv = C.hex_vocab(tok)
rows = []
with torch.inference_mode():
    for item in range(args.n_sanity):
        pr = C.make_prompt(tok, 0, item, seed=C.SANITY_SEED)
        gen, steps = C.greedy(model, tok, pr["ids"], DynamicCache())
        label, ev, text = C.detect_event(tok, gen, pr, hexv)
        rows.append(dict(item_id=pr["item_id"], prompt_hash=pr["prompt_hash"], n_prompt=len(pr["ids"]), label=label,
                         event=ev, text=text, n_gen=len(gen), answer=pr["answer"], margin0=steps[0]["margin"]))
        print(f"[fp16] {item} {label} {text.strip()[:60]!r}", flush=True)
with open(OUT / "fp16_sanity.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
n_ev = sum(r["event"] is not None for r in rows)
summ = dict(n=len(rows), seed=C.SANITY_SEED, divergence_events=n_ev,
            labels={k: sum(r["label"] == k for r in rows) for k in sorted({r["label"] for r in rows})},
            expected_events=0, pass_=n_ev == 0, seconds=round(time.time() - T0, 1))
(OUT / "fp16_sanity_summary.json").write_text(json.dumps(summ, indent=1))
print("[fp16] " + json.dumps(summ), flush=True)
