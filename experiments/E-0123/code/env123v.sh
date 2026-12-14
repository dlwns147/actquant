# E-0123 vLLM / HF env (= E-0121 env121v.sh with E-0123 code first, then E-0121 code (sched121 / sched118 / bytes116, imported unchanged), then e108 code).
export E123C=/SSD/actquant_rloop/E-0123/code E121C=/SSD/actquant_rloop/E-0121/code X123=/SSD/actquant_rloop/E-0123
export E67=/SSD/actquant_rloop/E-0067
export PATH=/SSD/actquant_rloop/venvs/vllm/bin:$PATH VIRTUAL_ENV=/SSD/actquant_rloop/venvs/vllm
export PYTHONPATH=$E123C:$E121C:/SSD/actquant_rloop/work/e108_code/code
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE=0 PYTHONUNBUFFERED=1
