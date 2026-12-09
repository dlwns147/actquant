# Environment for E-0074 (sourced by every job). Reuses read-only: E-0067/code (statecodecs: GGACodec / fit_codes / bytes,
# make_arm for GGA@44+PW-S8), E-0067 results/gga_plan.pt, E-0064/code (sampler.py, scorer.py), StateQuant / hybridquant (E-0054).
export E74=/SSD/actquant_rloop/work/rloop/experiments/E-0074
export E67C=/SSD/actquant_rloop/work/rloop/experiments/E-0067/code
export E64C=/SSD/actquant_rloop/work/rloop/experiments/E-0064/code
export HQ=/SSD/actquant_rloop/E-0054/hybridquant
export SQ=/SSD/actquant_rloop/E-0054/StateQuant
export PYTHONPATH=$E74/code:$E67C:$HQ/src:$SQ/src:$E64C
export GGA_PLAN=/SSD/actquant_rloop/work/rloop/experiments/E-0067/results/gga_plan.pt
export HF_DATASETS_CACHE=/SSD/huggingface/datasets HF_HUB_CACHE=/SSD/huggingface/hub
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO
export M4B=/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B
export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
