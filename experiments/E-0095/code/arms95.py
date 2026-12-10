"""E-0095 arms for the hybrid runner (E-0086's gsm76 path): weights only, KV and GDN state BF16 / native (E-0068 a0's runtime: DynamicCache,
no KIVI, no PACE, no state quantizer); only the weight set changes. QW / QROOT point at E-0095's builds per model key (env MK)."""
import os
import arms68
from arms68 import *  # noqa: F401,F403
QROOT = os.environ.get("QROOT", "/SSD/huggingface/actquant_E-0095/qweights")
QDIR = {}
for _a in ("awqonly", "awqclipstd"):
    arms68.ARMS[_a] = dict(w=4, kv="bf16", kvb=16, state="fp32")
    arms68.DESC[_a] = f"W4 g128 {_a}, BF16 KV, native (fp32) GDN state"
    QDIR[_a] = f"{QROOT}/{os.environ.get('MK', 'q35_4b')}/w4-{_a}"
arms68.ARMS["bf16"] = dict(arms68.ARMS["a0"])
arms68.DESC["bf16"] = arms68.DESC["a0"]
ARMS, DESC = arms68.ARMS, arms68.DESC


def use(arm):
    import sys
    assert "e61" not in sys.modules
    os.environ["QW"] = QDIR.get(arm, "")
