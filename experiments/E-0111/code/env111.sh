# E-0111: vLLM venv (vllm 0.35.0, as E-0110) + the E-0111 code copy (vllm111 = E-0110 vllm110 + arms PK / LSP; gdn98k / state98f snapshot) + E-0067 statecodecs.
export E111C=/SSD/actquant_rloop/E-0111/code
export E67=/SSD/actquant_rloop/work/rloop/experiments/E-0067
export PATH=/SSD/actquant_rloop/venvs/vllm/bin:$PATH VIRTUAL_ENV=/SSD/actquant_rloop/venvs/vllm
export PYTHONPATH=$E111C:/SSD/actquant_rloop/work/e108_code/code
export HF_HUB_OFFLINE=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE=0
export TRITON_CACHE_DIR=/SSD/actquant_rloop/E-0111/triton VLLM_CACHE_ROOT=/SSD/actquant_rloop/E-0111/vllm_cache
export X111=/SSD/actquant_rloop/E-0111
