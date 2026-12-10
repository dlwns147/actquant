"""E-0095 dense runner check: engine95 greedy vs HF generate greedy (same weights, same prompt, batch 1) on smoke item 51, nothink, 300 tokens: first divergence position
(bf16 kernels differ, so equality for all 300 tokens is not required; a divergence in the first ~20 tokens would indicate a bug)."""
import json, os, sys, torch
sys.argv = ["x", "--arm", "awqonly", "--runs", "nothink:greedy:300", "--smoke", "--first", "1", "--bs", "1", "--out", os.environ["E95"] + "/results/smoke/check95d/" + os.environ["MK"]]
import runpy
runpy.run_path(os.environ["E95"] + "/code/run95d.py", run_name="__main__")
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
from safetensors.torch import load_file
MK, MPATH = os.environ["MK"], os.environ["MPATH"]
row = json.loads(open(os.environ["E95"] + f"/results/smoke/check95d/{MK}/awqonly_nothink_greedy.jsonl").readline())
tok = AutoTokenizer.from_pretrained(MPATH); m = AutoModelForCausalLM.from_pretrained(MPATH, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa").eval()
for k, w in load_file(f"{os.environ['QROOT']}/{MK}/w4-awqonly/w4.safetensors", device="cuda").items(): m.get_submodule(k).weight.data = w
import items68
_, ids = items68.ids(smoke=True); q = items68.load("train", ids[:1])[0][1]
pr = tok.apply_chat_template([{"role": "user", "content": q + "\nPlease reason step by step, and put your final answer within \\boxed{}."}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
enc = tok(pr, return_tensors="pt", add_special_tokens=False).to("cuda")
with torch.no_grad(): out = m.generate(**enc, max_new_tokens=300, do_sample=False)[0, enc["input_ids"].shape[1]:].tolist()
e = row["ids"][:300]; n = min(len(out), len(e)); div = next((i for i in range(n) if out[i] != e[i]), None)
res = dict(model=MK, n_hf=len(out), n_engine=len(e), first_divergence=div, match_prefix=n if div is None else div)
print("CHECK95D", json.dumps(res)); json.dump(res, open(os.environ["E95"] + f"/results/smoke/check95d/{MK}/result.json", "w"))
