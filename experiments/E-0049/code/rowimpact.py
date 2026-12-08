"""E-0049 fix round: regenerate results/calib/w.pt (STEP row-impact factors) exactly as calib.py pass 1 computes them
(32 WikiText-2 train segments x 2048 tokens, start offsets seed 0). The original w.pt was lost with the gs15 asset
folder; alloc.json (GGA costs, allocations) is intact. Same code path as calib.py pass 1, nothing else."""
import argparse
import os
import random

import torch

from common49 import EXP, install, load, log, wiki_text, _prep

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=EXP + "/results/calib")
ap.add_argument("--n_seg", type=int, default=32)
ap.add_argument("--T", type=int, default=2048)
a = ap.parse_args()

model, tok, impl = load()
from common49 import WB  # noqa: E402
layers, REC = install(model)
cfg = model.config.text_config if hasattr(model.config, "text_config") else model.config
H, dk = cfg.linear_num_value_heads, cfg.linear_key_head_dim
NL = len(REC)
ids_all = tok.encode(wiki_text("train"), add_special_tokens=False)
rng = random.Random(0)
starts = [rng.randint(0, len(ids_all) - a.T - 1) for _ in range(a.n_seg)]
import json  # noqa: E402
al = json.load(open(os.path.join(a.out, "alloc.json")))
assert al["starts"] == starts, "segment starts differ from the original calibration"
omega = torch.zeros(NL, H, dk, dtype=torch.float64, device="cuda:0")
ntok = 0
for si in range(a.n_seg):
    WB.capture = []
    with torch.no_grad():
        model(input_ids=torch.tensor([ids_all[starts[si]: starts[si] + a.T]], device="cuda:0"), use_cache=False,
              logits_to_keep=1)
    assert len(WB.capture) == NL
    for li in range(NL):
        q, k, v, b, gg = _prep(*WB.capture[li])
        q, k, b, gam = q[0], k[0], b[0], gg[0].exp()
        aq = gam[..., None] * (q - b[..., None] * k * (k * q).sum(-1, keepdim=True))
        omega[li] += (aq.double() ** 2).sum(1)
    ntok += a.T
    WB.capture = None
omega /= ntok
wpow = omega.clamp_min(1e-30) ** (0.25 / 2)
w = (wpow / wpow.log().mean(-1, keepdim=True).exp()).float()
torch.save(w.cpu(), os.path.join(a.out, "w.pt"))
log("w.pt written; starts match alloc.json; w range", float(w.min()), float(w.max()), "attn", impl)
