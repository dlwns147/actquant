"""E-0056 generation shard (copied from E-0044 code/gen.py; verdict seed 56056; refuses to run unless the frozen
heads.json matches its sha256 file, so no verdict prompt exists before the head freeze).
E-0044 generation shard: one allocation, its own 100 fresh 16K json_kv prompts, greedy decode, divergence events.
    python3 -u gen.py --alloc I --out DIR [--items 0-99] [--stop_after_eligible K]
Writes DIR/gen_<I>.jsonl (one row per prompt; resumable) and DIR/gen_<I>.env.json."""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

ap = argparse.ArgumentParser()
ap.add_argument("--alloc", type=int, required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--items", default=f"0-{C.N_PROMPTS - 1}")
ap.add_argument("--stop_after_eligible", type=int, default=0)
ap.add_argument("--heads", required=True)
args = ap.parse_args()
OUT = Path(args.out).resolve()
import hashlib
HP = Path(args.heads).resolve()
_sha = hashlib.sha256(HP.read_bytes()).hexdigest()
assert (HP.parent / "heads.sha256").read_text().split()[0] == _sha, "heads.json differs from its frozen sha256"
OUT.mkdir(parents=True, exist_ok=True)
a, b = map(int, args.items.split("-"))

import torch

T0 = time.time()
config, frame, tok, ev = C.build_evaluator()
alloc = C.allocations()[args.alloc]
mem = frame.memory(config, alloc["arch"])
cap = frame.budget_bytes(float(alloc["budget"]))
assert mem <= cap, f"memory {mem} > budget {cap}"
model = C.sample(ev, alloc["arch"])
RC = C.make_cache_class()
hexv = C.hex_vocab(tok)
kc = model.config.kivi_config
env = dict(alloc=args.alloc, name=alloc["name"], budget=alloc["budget"], file=alloc["file"], memory_bytes=mem, cap_bytes=cap,
           gpu=torch.cuda.get_device_name(0), k_bits=list(kc.k_bits), v_bits=list(kc.v_bits),
           k_pruning_dim=list(kc.k_pruning_dim), v_pruning_dim=list(kc.v_pruning_dim), packing=kc.packing,
           setup_seconds=time.time() - T0, n_hex_tokens=len(hexv),
           backend=C.backend(model), cache_class=RC.__mro__[1].__name__, n_params_cast_fp16=model._e0044_n_cast_fp16,
           param_dtypes=sorted({str(p.dtype) for p in model.parameters()}))
(OUT / f"gen_{args.alloc}.env.json").write_text(json.dumps(env, indent=1))
path = OUT / f"gen_{args.alloc}.jsonl"
done = {json.loads(l)["item"] for l in path.read_text().splitlines() if l.strip()} if path.exists() else set()
n_elig = 0
with open(path, "a") as f, torch.inference_mode():
    for item in range(a, b + 1):
        if item in done:
            continue
        t = time.time()
        pr = C.make_prompt(tok, args.alloc, item)
        gen, steps = C.greedy(model, tok, pr["ids"], RC(kc))
        label, evt, text = C.detect_event(tok, gen, pr, hexv)
        row = dict(heads_sha256=_sha, alloc=args.alloc, name=alloc["name"], budget=alloc["budget"], item=item, item_id=pr["item_id"],
                   prompt_hash=pr["prompt_hash"], ids_hash=pr["ids_hash"], n_prompt=len(pr["ids"]), n_records=pr["n_records"], n_trimmed=pr["n_trimmed"],
                   depth=round(pr["depth"], 4), key=pr["key"], answer=pr["answer"], generated_ids=gen, text=text,
                   n_gen=len(gen), label=label, event=evt, steps=steps, seconds=round(time.time() - t, 2))
        f.write(json.dumps(row) + "\n")
        f.flush()
        n_elig += bool(evt and evt["eligible"])
        print(f"[gen] alloc {args.alloc} item {item} {label} elig={bool(evt and evt['eligible'])} {row['seconds']}s "
              f"{text.strip()[:50]!r}", flush=True)
        if args.stop_after_eligible and n_elig >= args.stop_after_eligible:
            break
print(f"[gen] alloc {args.alloc} done {time.time() - T0:.0f}s", flush=True)
