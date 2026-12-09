"""E-0056 freshness scan (CPU, tokenizer only; run AFTER heads.json is frozen): build the 1,000 verdict prompts (seed 56056,
10 allocations x 100 items) and check prompt-text / ids hashes and gold keys against E-0022 / E-0029 (staged hash files,
as E-0044's select_panel.py), E-0044 (its generated rows and its prompt scan) and E-0056's own head-scoring / FP16-sanity
prompts. Writes --out (json) with overlap counts (registered: zero overlap).
    python3 -u scan_prompts.py --heads DIR --out results/prompt_scan.json"""
import argparse
import json
import os
import re
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

ap = argparse.ArgumentParser()
ap.add_argument("--heads", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--procs", type=int, default=8)
args = ap.parse_args()
HD = Path(args.heads).resolve()
OUTP = Path(args.out).resolve()
TOK = None


def one(ai):
    global TOK
    if TOK is None:
        from transformers import AutoTokenizer
        TOK = AutoTokenizer.from_pretrained(C.MODEL, local_files_only=True)
    a, i = ai
    pr = C.make_prompt(TOK, a, i)
    return dict(alloc=a, item=i, n_prompt=len(pr["ids"]), n_trimmed=pr["n_trimmed"], n_records=pr["n_records"],
                prompt_hash=pr["prompt_hash"], ids_hash=pr["ids_hash"], key=pr["key"])


old_txt = ""
FR = Path(os.environ.get("E0044_FRESH_ROOT", "/SSD/actquant_rloop/E-0044/nas/actquant/rloop/experiments"))
srcs = [FR / f for f in ("E-0022/results/panel/prompt_sha256.json", "E-0022/results/panel2/prompt_sha256.json",
                         "E-0029/results/prompt_check.jsonl", "E-0029/results/splice_rows.jsonl")]
E44 = Path("/SSD/actquant_rloop/work/rloop/experiments/E-0044/results")
srcs += sorted((E44 / "raw" / "gen").glob("gen_*.jsonl")) + [E44 / "prompt_scan.json"]
for p in srcs:
    assert p.exists(), f"freshness file missing: {p}"
    old_txt += p.read_text()
own = [json.loads(l) for f in ("head_prompts.jsonl", "fp16_sanity.jsonl") for l in (HD / f).read_text().splitlines() if l.strip()]
old_hashes = set(re.findall(r"[0-9a-f]{64}", old_txt)) | {r["prompt_hash"] for r in own}

with Pool(args.procs) as p:
    rows = p.map(one, [(a, i) for a in range(10) for i in range(C.N_PROMPTS)], chunksize=5)
overlap = [r for r in rows if r["prompt_hash"] in old_hashes or r["ids_hash"] in old_hashes]
key_overlap = [r for r in rows if r["key"] in old_txt or r["key"].replace("-", " ") in old_txt]
out = dict(n=len(rows), distinct_prompt_hashes=len({r["prompt_hash"] for r in rows}), old_hashes=len(old_hashes),
           sources=[str(p) for p in srcs] + [str(HD / "head_prompts.jsonl"), str(HD / "fp16_sanity.jsonl")],
           hash_overlap=len(overlap), key_overlap=len(key_overlap), n_trimmed_prompts=sum(bool(r["n_trimmed"]) for r in rows),
           max_tokens=max(r["n_prompt"] for r in rows), min_tokens=min(r["n_prompt"] for r in rows), cap=C.PROMPT_TOKENS,
           pass_=len(overlap) == 0 and len(key_overlap) == 0 and len({r["prompt_hash"] for r in rows}) == len(rows),
           rows=[{k: v for k, v in r.items() if k != "key"} for r in rows])
OUTP.write_text(json.dumps(out, indent=0))
print(json.dumps({k: v for k, v in out.items() if k not in ("rows", "sources")}))
