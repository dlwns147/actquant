# Environment for E-0083 (copied from E-0068 env.sh). Reused modules are verbatim copies in code/ (E-0061 awqgptq61.py,
# e61.py, common59.py; E-0064 arms.py, sampler.py, scorer.py; E-0066 score66.py). Clones of HybridQuant / StateQuant
# (E-0054) are read-only.
export E68=/SSD/actquant_rloop/work/rloop/experiments/E-0068
export HQ=/SSD/actquant_rloop/E-0054/hybridquant
export SQ=/SSD/actquant_rloop/E-0054/StateQuant
export PYTHONPATH=$E68/code:$HQ/src:$SQ/src
export HF_DATASETS_CACHE=/SSD/huggingface/datasets HF_HUB_CACHE=/SSD/huggingface/hub
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO
# Qwen3.5-4B is not under /SSD/huggingface/Qwen (checked 12-09); the legacy copy used by E-0054 / E-0064 / E-0066.
export M4B=/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B
# AWQ+GPTQ 4B weights (dequantized BF16 safetensors, ~7 GB each) on /SSD/huggingface (brief), not /NAS
export QW=/SSD/huggingface/actquant_E-0068/qweights
export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1
export E83=/SSD/actquant_rloop/work/rloop/experiments/E-0083
export PYTHONPATH=$E83/code:$PYTHONPATH
