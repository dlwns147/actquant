# Environment for E-0054 (sourced by every job). Clones live outside the project root.
export E54=/SSD/actquant_rloop/work/rloop/experiments/E-0054
export HQ=/SSD/actquant_rloop/E-0054/hybridquant
export SQ=/SSD/actquant_rloop/E-0054/StateQuant
export PYTHONPATH=$HQ/src:$SQ/src:$E54/code
export HF_DATASETS_CACHE=/SSD/huggingface/datasets HF_HUB_CACHE=/SSD/huggingface/hub
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO
export M4B=/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B M2B=/SSD/huggingface/Qwen/Qwen3.5-2B
export PYTHONUNBUFFERED=1
