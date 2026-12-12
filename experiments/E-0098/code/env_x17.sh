# exec_17: stock vLLM venv (exec_16's uv venv, vllm 0.35.0, torch 2.14) + the exec_17 code copy (vllm98 + gdn98k + state98f) + E-0067 statecodecs.
export E98C=/SSD/actquant_rloop/work/e98v_code/code
export E67=/SSD/actquant_rloop/work/rloop/experiments/E-0067
export PATH=/SSD/actquant_rloop/venvs/vllm/bin:$PATH VIRTUAL_ENV=/SSD/actquant_rloop/venvs/vllm
export PYTHONPATH=$E98C
export HF_HUB_OFFLINE=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE=0
export TRITON_CACHE_DIR=/SSD/actquant_rloop/E-0098/x17/triton VLLM_CACHE_ROOT=/SSD/actquant_rloop/E-0098/x17/vllm_cache
export X17=/SSD/actquant_rloop/E-0098/x17
