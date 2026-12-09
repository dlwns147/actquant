"""E-0058 locked manifest (copied from E-0057's manifest.py): 400 prompts (200 at 8K, 200 at 32K; 64 records each;
seed 58058) and the hash overlap check against E-0057's manifest (text_sha, record keys) and E-0047's prompts (seeds 470451 sel / 470452 main, regenerated with E-0047's own generator and the 4B
tokenizer it used). Writes results/manifest.jsonl (no token ids; the runner regenerates and checks ids_sha),
results/manifest.sha256 and results/manifest_check.json. Tokenizer only; no GPU."""
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common58 import (LENGTHS, N_REC, SEED, ids_sha, load_tok, make_prompts, position_third, wiki_paragraphs,
                      word_lists)

E = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(E, "results")
tok = load_tok()
paras = wiki_paragraphs("train")
adjs, anis = word_lists(tok)
P = make_prompts(tok, paras)
rows = []
for p in P:
    assert len(p["recs"]) == N_REC
    vals = [f"{r['adj']} {r['ani']}" for r in p["recs"]]
    assert len(set(vals)) == N_REC and p["gold"] in vals and vals.index(p["gold"]) == p["target"]
    rows.append(dict(pid=p["pid"], L=p["L"], P=p["P"], n_ctx=p["n_ctx"], n_q=p["n_q"], target=p["target"],
                     depth=round(p["depth"], 4), position=position_third(p), gold=p["gold"],
                     gold_doc_rank=p["doc_rank"][p["target"]], text_sha=p["text_sha"], ids_sha=ids_sha(p),
                     keys=[r["key"] for r in p["recs"]], values=vals))
with open(os.path.join(R, "manifest.jsonl"), "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
msha = hashlib.sha256(open(os.path.join(R, "manifest.jsonl"), "rb").read()).hexdigest()
open(os.path.join(R, "manifest.sha256"), "w").write(msha + "  manifest.jsonl\n")

# overlap check vs E-0047 (its generator, its tokenizer, its seeds and lengths)
import e47_ref  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402
tok4 = AutoTokenizer.from_pretrained("/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B")
paras47 = e47_ref.wiki_paragraphs("train")
old = e47_ref.make_prompts(tok4, 64, 470451, [4096, 8192, 16384], paras47) + \
    e47_ref.make_prompts(tok4, 200, 470452, [4096, 8192, 16384], paras47)
old_text = set()
old_keys = set()
for p in old:
    full = tok4.decode(p["ctx_ids"] + p["q_ids"])
    old_text.add(hashlib.sha256(full.encode()).hexdigest())
    old_keys.update(r["key"] for r in p["recs"])
new_text = set()
for p in P:
    new_text.add(hashlib.sha256(tok.decode(p["ctx_ids"] + p["q_ids"]).encode()).hexdigest())
new_keys = {k for r in rows for k in r["keys"]}
m57 = [json.loads(x) for x in open(os.path.join(E, "..", "E-0057", "results", "manifest.jsonl"))]
old57_text = {r["text_sha"] for r in m57}
old57_keys = {k for r in m57 for k in r["keys"]}
new_text_m = {r["text_sha"] for r in rows}
by_len = {L: [r for r in rows if r["L"] == L] for L in LENGTHS}
chk = dict(n=len(rows), per_length={L: len(v) for L, v in by_len.items()},
           n_ctx_range={L: [min(r["n_ctx"] for r in v), max(r["n_ctx"] for r in v)] for L, v in by_len.items()},
           positions={L: {s: sum(r["position"] == s for r in v) for s in ("first", "middle", "last")}
                      for L, v in by_len.items()},
           n_adj_single_token=len(adjs), n_ani_single_token=len(anis),
           distinct_text_sha=len(new_text), distinct_ids_sha=len({r["ids_sha"] for r in rows}),
           e47_prompts=len(old), text_hash_overlap_with_e47=len(new_text & old_text),
           record_key_overlap_with_e47=len(new_keys & old_keys), e57_prompts=len(m57),
           text_hash_overlap_with_e57=len(new_text_m & old57_text), record_key_overlap_with_e57=len(new_keys & old57_keys),
           manifest_sha256=msha)
json.dump(chk, open(os.path.join(R, "manifest_check.json"), "w"), indent=1)
print(json.dumps(chk, indent=1))
assert chk["text_hash_overlap_with_e47"] == 0 and chk["text_hash_overlap_with_e57"] == 0 and chk["distinct_ids_sha"] == len(rows)
