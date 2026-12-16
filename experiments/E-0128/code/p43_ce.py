"""E-0128 p43 (gs15, 1 GPU, E-0067 env python): mean next-token CE (nats) of the bf16 Qwen3.5-4B on each calibration corpus (32 x 2048, no template; position 0 not scored).
Also CE on the generated part only (tokens 256..2047) for every row, so wiki / wikigen are comparable. Writes p43/ce.json."""
import json, torch, sys
from transformers import AutoModelForCausalLM
M = '/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B'
C = dict(wiki='p35/calib_wiki_ids.pt', math='p35/calib_math_ids.pt', mathall='p40/calib_mathall_ids.pt', wiki_s1='p40/calib_wikis1_ids.pt', mathhuman='p43/calib_mh_ids.pt', wikigen='p43/calib_wg_ids.pt')
model = AutoModelForCausalLM.from_pretrained(M, dtype=torch.bfloat16, device_map='cuda', attn_implementation='sdpa').eval(); out = {}
for n, f in C.items():
    X = torch.load(f); ce = []
    for i in range(0, 32, 4):
        x = X[i:i + 4].cuda()
        with torch.no_grad(): lg = model(x).logits.float()
        ce.append(torch.nn.functional.cross_entropy(lg[:, :-1].transpose(1, 2), x[:, 1:], reduction='none').cpu())
    ce = torch.cat(ce)
    out[n] = dict(ce_all=float(ce.mean()), ce_from256=float(ce[:, 255:].mean()), ce_first256=float(ce[:, :255].mean()), per_row=[float(r.mean()) for r in ce]); print(n, out[n]['ce_all'], out[n]['ce_from256'], flush=True)
json.dump(out, open('p43/ce.json', 'w'))
