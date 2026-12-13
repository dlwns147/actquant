# E-0113: vLLM venv (vllm 0.35.0) + E-0113 code first, then E-0111 code (vllm111 imported, unchanged) + e108 code (tasks_tmpl, gdn98k ...).
export E113C=/SSD/actquant_rloop/E-0113/code X113=/SSD/actquant_rloop/E-0113
export E67=/SSD/actquant_rloop/work/rloop/experiments/E-0067
export PATH=/SSD/actquant_rloop/venvs/vllm/bin:$PATH VIRTUAL_ENV=/SSD/actquant_rloop/venvs/vllm
export PYTHONPATH=$E113C:/SSD/actquant_rloop/E-0111/code:/SSD/actquant_rloop/work/e108_code/code
export HF_HUB_OFFLINE=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE=0
export TRITON_CACHE_DIR=/SSD/actquant_rloop/E-0113/triton VLLM_CACHE_ROOT=/SSD/actquant_rloop/E-0113/vllm_cache
