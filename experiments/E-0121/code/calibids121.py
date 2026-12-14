"""E-0121 p1: the calib118 calibration tokens (WikiText-2 raw train, '\n\n'-joined non-empty lines, Qwen3.5 tokenizer, torch.Generator seed 0,
32 starts uniform in [0, len - 2048)) saved as ids [32, 2048] int64 (= calib118.py lines 17-22 verbatim), so the Slurm side needs no dataset cache.
usage: python calibids121.py <model dir> <out.pt>"""
import sys, torch
from datasets import load_dataset
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(sys.argv[1])
text = "\n\n".join(t for t in load_dataset("wikitext", "wikitext-2-raw-v1", split="train")["text"] if t.strip())
ids = tok(text, return_tensors="pt").input_ids[0]
g = torch.Generator().manual_seed(0)
starts = torch.randint(0, len(ids) - 2048, (32,), generator=g)
calib = torch.stack([ids[s:s + 2048] for s in starts.tolist()])
torch.save(dict(ids=calib, starts=starts.tolist(), n_text_tokens=len(ids)), sys.argv[2]); print(starts.tolist()[:5], calib.shape)
