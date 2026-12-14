# E-0124 vLLM / HF env (= E-0118 env118v.sh with E-0124 paths): vllm 0.35 venv (transformers 5.25.1), E-0124 code first, then e108 code (tasks_tmpl, gdn98k, state98f).
export E124C=/SSD/actquant_rloop/E-0124/code X124=/SSD/actquant_rloop/E-0124
export E67=/SSD/actquant_rloop/E-0067   # Slurm: the data-store copy of E-0067/results (gga_plan.pt = the S-9 GGA@4 plan); gs15: same path under /SSD/actquant_rloop
export PATH=/SSD/actquant_rloop/venvs/vllm/bin:$PATH VIRTUAL_ENV=/SSD/actquant_rloop/venvs/vllm
export PYTHONPATH=$E124C:/SSD/actquant_rloop/work/e108_code/code
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE=0 PYTHONUNBUFFERED=1
