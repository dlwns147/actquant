# Environment for E-0064 (sourced by every job). Reuses E-0054's clones (hybridquant @5032cac, StateQuant @71d6db6), read-only.
export E64=/SSD/actquant_rloop/work/rloop/experiments/E-0064
export HQ=/SSD/actquant_rloop/E-0054/hybridquant
export SQ=/SSD/actquant_rloop/E-0054/StateQuant
export PYTHONPATH=$HQ/src:$SQ/src:$E64/code
export HF_DATASETS_CACHE=/SSD/huggingface/datasets HF_HUB_CACHE=/SSD/huggingface/hub
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO
# Qwen3.5-4B: not present under /SSD/huggingface/Qwen; the E-0054 / E-0063 copy is used. Qwen3.5-2B: /SSD/huggingface.
export M4B=/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B
export M2B=/SSD/huggingface/Qwen/Qwen3.5-2B
export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONDONTWRITEBYTECODE=1
