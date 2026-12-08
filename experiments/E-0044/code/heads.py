"""E-0044 FP16 phase (one L40S job): (1) positional heads by fixed-offset attention and per-pair key energy on
non-verdict text (NeelNanda/pile-10k, first docs with >= 1024 tokens); (2) the byte-matched ta / tb restore sets;
(3) sanity: FP16 model (no compression) on 20 fresh prompts (allocation 0's items 0..19) -> divergence events.
    python3 -u heads.py --out <results dir> [--n_sanity 20]
Criterion (recorded in heads.json): query head h of layer l is positional when its mean attention weight at ONE fixed
offset delta in {0,1,2,3,4} (query positions 64..1023, 8 docs x 1024 tokens) is >= 0.5 (a majority of its attention on
one relative position); a KV head is positional when any of its 4 query heads is. tb = top-25%-frequency RoPE pairs
(pairs 0..15 of 64, dims p and p+64) of every positional KV head; ta = the same number of (layer, kv head, pair) units
chosen by highest mean squared key magnitude over ALL (layer, kv head, pair) entries: the global top-N entries by
energy (fix round exec_7, launch_1.md: no per-head quota). Model in torch.float16 (FP16 reference, registered)."""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--n_sanity", type=int, default=20)
args = ap.parse_args()
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)

MT5 = C.tf5_init()
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

L, NKV, NH, D, NP = 36, 8, 32, 128, 64
DELTAS = (0, 1, 2, 3, 4)
T0 = time.time()
tok = AutoTokenizer.from_pretrained(C.MODEL, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(C.MODEL, dtype=torch.float16, device_map={"": 0},
                                             attn_implementation="eager", local_files_only=True).eval()
assert {p.dtype for p in model.parameters()} == {torch.float16}, {p.dtype for p in model.parameters()}

# ---------------- head identification + energies ----------------
def pile_texts():
    """pile-10k train arrow (HF datasets cache file = arrow IPC stream) read with pyarrow, in file order."""
    import pyarrow as pa
    with pa.memory_map(C.PILE, "r") as src:
        try:
            tab = pa.ipc.open_stream(src).read_all()
        except Exception:  # noqa: BLE001
            tab = pa.ipc.open_file(src).read_all()
    return tab.column("text").to_pylist()


docs = []
for text in pile_texts():
    ids = tok.encode(text)
    if len(ids) >= 1024:
        docs.append(ids[:1024])
    if len(docs) == 8:
        break
offs = torch.zeros(L, NH, len(DELTAS), dtype=torch.float64)
energy = torch.zeros(L, NKV, NP, dtype=torch.float64)
ntok = 0
cur = {}
hooks = [model.model.layers[l].self_attn.k_norm.register_forward_hook(
    lambda m, i, o, l=l: cur.__setitem__(l, o.detach())) for l in range(L)]
with torch.inference_mode():
    for ids in docs:
        out = model(input_ids=torch.tensor([ids], device="cuda"), output_attentions=True, use_cache=False)
        T = len(ids)
        q = torch.arange(64, T, device="cuda")
        for l in range(L):
            A = out.attentions[l][0].float()                     # (NH, T, T)
            for j, d in enumerate(DELTAS):
                offs[l, :, j] += A[:, q, q - d].mean(-1).double().cpu()
            k = cur[l][0].float()                                 # (T, NKV, D) after k_norm, before RoPE
            assert tuple(k.shape) == (T, NKV, D), f"k_norm output {tuple(k.shape)} (tf5 layout changed?)"
            e = k.pow(2)
            energy[l] += (e[..., :NP] + e[..., NP:]).sum(0).double().cpu()
        ntok += T
        del out
for h in hooks:
    h.remove()
offs /= len(docs)
energy /= ntok
qpos = offs.max(-1).values >= 0.5                                # (L, NH)
best_delta = offs.argmax(-1)
grp = NH // NKV
positional = [(l, g) for l in range(L) for g in range(NKV) if bool(qpos[l, g * grp:(g + 1) * grp].any())]
tb = [(l, g, p) for (l, g) in positional for p in range(16)]
N = len(tb)
flat = sorted(((float(energy[l, g, p]), l, g, p) for l in range(L) for g in range(NKV) for p in range(NP)),
              key=lambda x: (-x[0], x[1], x[2], x[3]))          # global energy ranking, ties by (layer, head, pair)
ta = [(l, g, p) for _, l, g, p in flat[:N]]
assert all(float(energy[l, g, p]) >= flat[N][0] for l, g, p in ta)   # nothing outside ta has more energy than ta's last
assert len(ta) == len(tb) == N
heads = dict(
    criterion="query head positional if max over delta in {0..4} of mean attention at offset delta (queries 64..1023) >= 0.5; "
              "KV head positional if any of its 4 query heads is; text = first 8 pile-10k docs with >= 1024 tokens (truncated to 1024)",
    deltas=list(DELTAS), n_docs=len(docs), positional_kv_heads=positional, n_positional=len(positional),
    query_head_positional=[[l, h, int(DELTAS[int(best_delta[l, h])]), round(float(offs[l, h].max()), 4)]
                           for l in range(L) for h in range(NH) if bool(qpos[l, h])],
    offset_attention=[[[round(float(x), 4) for x in offs[l, h]] for h in range(NH)] for l in range(L)],
    energy=[[[round(float(x), 6) for x in energy[l, g]] for g in range(NKV)] for l in range(L)],
    ta_rule="global top-N (layer, kv head, pair) by mean squared key (after k_norm, before RoPE)",
    ta_heads=len({(l, g) for l, g, _ in ta}), ta_min_energy=flat[N - 1][0], energy_rank_N=flat[N][0],
    model_dtype=str(next(model.parameters()).dtype),
    head_id_backend=C.backend(model), tb_units=tb, ta_units=ta, n_units=N, units_overlap=len(set(map(tuple, ta)) & set(map(tuple, tb))),
    bytes_per_token=N * 2 * 2, seconds=time.time() - T0)
(OUT / "heads.json").write_text(json.dumps(heads))
print(f"[heads] positional kv heads {len(positional)}; units {N}; overlap {heads['units_overlap']}; "
      f"{time.time() - T0:.0f}s", flush=True)

# ---------------- FP16 sanity: 0 divergence events on 20 prompts ----------------
if hasattr(model, "set_attn_implementation"):
    model.set_attn_implementation("sdpa")
else:
    model.config._attn_implementation = "sdpa"
BK = C.backend(model)
print("[fp16] backend " + json.dumps(BK), flush=True)
assert BK["attn_implementation"] == "sdpa", BK
hexv = C.hex_vocab(tok)
rows = []
with torch.inference_mode():
    for item in range(args.n_sanity):
        pr = C.make_prompt(tok, 0, item)
        gen, steps = C.greedy(model, tok, pr["ids"], DynamicCache())
        label, ev, text = C.detect_event(tok, gen, pr, hexv)
        rows.append(dict(item_id=pr["item_id"], prompt_hash=pr["prompt_hash"], n_prompt=len(pr["ids"]), label=label,
                         event=ev, text=text, n_gen=len(gen), answer=pr["answer"], margin0=steps[0]["margin"]))
        print(f"[fp16] {item} {label} {text.strip()[:60]!r}", flush=True)
with open(OUT / "fp16_sanity.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
n_ev = sum(r["event"] is not None for r in rows)
summ = dict(n=len(rows), divergence_events=n_ev, eligible_events=sum(bool(r["event"] and r["event"]["eligible"]) for r in rows),
            labels={k: sum(r["label"] == k for r in rows) for k in sorted({r["label"] for r in rows})},
            expected_events=0, pass_=n_ev == 0, model_dtype=str(next(model.parameters()).dtype), seconds=time.time() - T0, backend=BK)
(OUT / "fp16_sanity_summary.json").write_text(json.dumps(summ, indent=1))
print("[fp16] " + json.dumps(summ), flush=True)
