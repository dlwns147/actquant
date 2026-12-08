"""E-0044 exec_8: build all registered prompts (10 allocations x 100 items, plus the FP16-sanity items alloc 0 / 0-19,
already inside) and count how many the final-prompt check trims (launch_2.md issue 2). Tokenizer only (CPU).
    python3 -u scan_prompts.py --out results/prompt_scan.json"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--procs", type=int, default=8)
args = ap.parse_args()
TOK = None


def one(ai):
    global TOK
    if TOK is None:
        from transformers import AutoTokenizer
        TOK = AutoTokenizer.from_pretrained(C.MODEL, local_files_only=True)
    a, i = ai
    pr = C.make_prompt(TOK, a, i)
    return dict(alloc=a, item=i, n_prompt=len(pr["ids"]), n_trimmed=pr["n_trimmed"], n_records=pr["n_records"],
                n_records_search=pr["n_records_search"], prompt_hash=pr["prompt_hash"])


with Pool(args.procs) as p:
    rows = p.map(one, [(a, i) for a in range(10) for i in range(C.N_PROMPTS)], chunksize=5)
tr = [r for r in rows if r["n_trimmed"]]
out = dict(n=len(rows), n_trimmed_prompts=len(tr), trimmed=tr, max_tokens=max(r["n_prompt"] for r in rows),
           min_tokens=min(r["n_prompt"] for r in rows), cap=C.PROMPT_TOKENS, rows=rows)
Path(args.out).write_text(json.dumps(out, indent=0))
print(json.dumps({k: v for k, v in out.items() if k != "rows"}))
