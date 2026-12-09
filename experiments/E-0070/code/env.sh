# Environment for E-0070 (sourced by every job).
export E70=/SSD/actquant_rloop/work/rloop/experiments/E-0070
export M2B=/SSD/huggingface/Qwen/Qwen3.5-2B
# Qwen3.5-4B is not under /SSD/huggingface/Qwen (checked 12-09): the legacy copy named in the site notes.
export M4B=/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B
# per-step raw arrays (several hundred MB) live outside the project; results/raw_pointer.txt points here
export RAW70=/SSD/huggingface/actquant_E-0070
export HF_DATASETS_CACHE=/SSD/huggingface/datasets HF_HUB_CACHE=/SSD/huggingface/hub
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO
export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$E70/code
