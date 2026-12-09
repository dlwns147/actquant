# E-0061 environment (sourced by every job)
export E61=/SSD/actquant_rloop/work/rloop/experiments/E-0061
export HQ=/SSD/actquant_rloop/E-0054/hybridquant
export PYTHONPATH=$HQ/src:$E61/code
export HF_DATASETS_CACHE=/SSD/huggingface/datasets HF_HUB_CACHE=/SSD/huggingface/hub
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export QW=/SSD/actquant_rloop/E-0061/qweights
