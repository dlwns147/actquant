# E-0122 vLLM env (= E-0120 env120v.sh): vllm 0.35 venv, E-0122 code copies first, then e108 code (tasks_tmpl, gdn98k, state98f).
export E122C=/SSD/actquant_rloop/E-0122/code X122=/SSD/actquant_rloop/E-0122
export E67=${E67:-/SSD/actquant_rloop/work/rloop/experiments/E-0067}
export PATH=/SSD/actquant_rloop/venvs/vllm/bin:$PATH VIRTUAL_ENV=/SSD/actquant_rloop/venvs/vllm
export PYTHONPATH=$E122C:/SSD/actquant_rloop/work/e108_code/code
export HF_HUB_OFFLINE=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE=0
export TRITON_CACHE_DIR=/SSD/actquant_rloop/E-0122/triton VLLM_CACHE_ROOT=/SSD/actquant_rloop/E-0122/vllm_cache
