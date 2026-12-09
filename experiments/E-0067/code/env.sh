# Environment for E-0067 (sourced by every job). StateQuant @71d6db6 / hybridquant from E-0054 (read-only);
# E-0064/code (read-only) supplies sampler.py, scorer.py, items.py, arms.py (StateArm, pace48).
export E67=/SSD/actquant_rloop/work/rloop/experiments/E-0067
export E64C=/SSD/actquant_rloop/work/rloop/experiments/E-0064/code
export HQ=/SSD/actquant_rloop/E-0054/hybridquant
export SQ=/SSD/actquant_rloop/E-0054/StateQuant
export PYTHONPATH=$E67/code:$HQ/src:$SQ/src:$E64C
export HF_DATASETS_CACHE=/SSD/huggingface/datasets HF_HUB_CACHE=/SSD/huggingface/hub
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO
# Qwen3.5-4B is not under /SSD/huggingface/Qwen (checked 12-09); the E-0054/E-0063/E-0064 copy is used.
export M4B=/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B
export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
export HEPLUS=/SSD/actquant_rloop/work/rloop/experiments/E-0067/results/heplus/HumanEvalPlus.jsonl.gz
