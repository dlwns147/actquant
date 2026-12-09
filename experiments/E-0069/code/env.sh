# Environment for E-0069 (sourced by every job).
export E69=/SSD/actquant_rloop/work/rloop/experiments/E-0069
export M2B=/SSD/huggingface/Qwen/Qwen3.5-2B
export HF_DATASETS_CACHE=/SSD/huggingface/datasets HF_HUB_CACHE=/SSD/huggingface/hub
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO
export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=$E69/code
