"""E-0076 arms: E-0068 a4's KV / state (KIVI KV4 + PACE-4/8) with other weights; everything else is E-0068's arms68."""
import os
import arms68
from arms68 import *  # noqa: F401,F403
QROOT = os.environ.get("QROOT", "/SSD/huggingface/actquant_E-0076/qweights")
QDIR = {"w3-awqgptq": "/SSD/huggingface/actquant_E-0068/qweights"}
for _a in ("w3-awqclip", "w2-awqclip", "w3-ar", "w2-ar", "w2-awqclip-g32", "w2-ar-g32", "w3-awqgptq"):
    arms68.ARMS[_a] = dict(arms68.ARMS["a4"], w=int(_a[1]))
    arms68.DESC[_a] = f"{_a} weights, KIVI KV4, PACE-4/8"
    QDIR.setdefault(_a, f"{QROOT}/{_a}")
ARMS, DESC = arms68.ARMS, arms68.DESC


def use(arm):
    """Point e61.WeightSets at this arm's safetensors; call before e61 is imported."""
    import sys
    assert "e61" not in sys.modules
    os.environ["QW"] = QDIR.get(arm, "/SSD/huggingface/actquant_E-0068/qweights")
