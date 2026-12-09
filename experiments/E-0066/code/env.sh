# Environment for E-0066 (sourced by every job). Reuses E-0064's scorer / sampler / state arms, E-0061's weight sets
# (r2 AWQ+GPTQ W3 at $QW) and KIVI session, E-0054's hybridquant clone; all read-only.
export E66=/SSD/actquant_rloop/work/rloop/experiments/E-0066
export E64C=/SSD/actquant_rloop/work/rloop/experiments/E-0064/code
export E61C=/SSD/actquant_rloop/work/rloop/experiments/E-0061/code
export HQ=/SSD/actquant_rloop/E-0054/hybridquant
export SQ=/SSD/actquant_rloop/E-0054/StateQuant
export PYTHONPATH=$E66/code:$E64C:$E61C:$HQ/src:$SQ/src
export HF_DATASETS_CACHE=/SSD/huggingface/datasets HF_HUB_CACHE=/SSD/huggingface/hub
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO
export QW=/SSD/actquant_rloop/E-0061/qweights
export M4B=/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B
export M2B=/SSD/huggingface/Qwen/Qwen3.5-2B
export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1
