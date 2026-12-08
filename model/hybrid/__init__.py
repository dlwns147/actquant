"""E-0047: hybrid-model (GDN / Mamba2 + attention) fake quantization (weights, KIVI KV, recurrent state)."""
from .hybridq import HybridQ, fq_asym, fq_state, quantize_weights, layer_kinds, prefill, clone_cache  # noqa: F401
