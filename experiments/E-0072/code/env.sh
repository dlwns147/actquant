# Environment for E-0072 (sourced by every job). Reuses E-0064/code (arms, sampler, scorer, items) and E-0067 (dev ids,
# fp / pace48 / gga+pw-rtn dev outputs) read-only; StateQuant / hybridquant from E-0054 (read-only).
export E72=/SSD/actquant_rloop/work/rloop/experiments/E-0072
export E67=/SSD/actquant_rloop/work/rloop/experiments/E-0067
export E64C=/SSD/actquant_rloop/work/rloop/experiments/E-0064/code
export HQ=/SSD/actquant_rloop/E-0054/hybridquant
export SQ=/SSD/actquant_rloop/E-0054/StateQuant
export PYTHONPATH=$E72/code:$HQ/src:$SQ/src:$E64C
export HF_DATASETS_CACHE=/SSD/huggingface/datasets HF_HUB_CACHE=/SSD/huggingface/hub
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO
export M4B=/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B
export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
