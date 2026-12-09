# Environment for E-0073 (sourced by every job). Reused code is imported read-only from E-0067/code (statecodecs),
# E-0064/code (StateArm, make_cache, pace48_int8buf, scorer constants) and E-0068/code (e61 Sess61 / WeightSets helpers,
# arms68.SessProc, memory68); StateQuant / HybridQuant clones of E-0054 (read-only).
export E73=/SSD/actquant_rloop/work/rloop/experiments/E-0073
export E67C=/SSD/actquant_rloop/work/rloop/experiments/E-0067/code
export E64C=/SSD/actquant_rloop/work/rloop/experiments/E-0064/code
export E68C=/SSD/actquant_rloop/work/rloop/experiments/E-0068/code
export HQ=/SSD/actquant_rloop/E-0054/hybridquant
export SQ=/SSD/actquant_rloop/E-0054/StateQuant
export PYTHONPATH=$E73/code:$E67C:$E64C:$E68C:$HQ/src:$SQ/src
export HF_DATASETS_CACHE=/SSD/huggingface/datasets HF_HUB_CACHE=/SSD/huggingface/hub
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO
export M4B=/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B
export QW=/SSD/huggingface/actquant_E-0068/qweights
export FP_ROWS=/SSD/actquant_rloop/work/rloop/experiments/E-0067/results/raw/fp.jsonl
export GGA_PLAN=/SSD/actquant_rloop/work/rloop/experiments/E-0067/results/gga_plan.pt
export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false
