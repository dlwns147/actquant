# E-0065 environment (sourced by every job). hybridquant (E-0054 clone) read-only for repeat_ratio / normalize_answer.
export E65=/SSD/actquant_rloop/work/rloop/experiments/E-0065
export HQ=/SSD/actquant_rloop/E-0054/hybridquant
export PYTHONPATH=$HQ/src:$E65/code
export HF_DATASETS_CACHE=/SSD/huggingface/datasets HF_HUB_CACHE=/SSD/huggingface/hub
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO
export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
