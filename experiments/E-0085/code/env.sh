# E-0085 environment (E-0062 job.sh paths + E-0078 scorer paths). cwd of the runner = the tf5 tree.
export E85=/SSD/actquant_rloop/work/rloop/experiments/E-0085 TF5=/SSD/actquant_rloop/work/search_tf5 RAW=/SSD/actquant_rloop/E-0085/raw
X=/SSD/actquant_rloop/work/rloop/experiments
export PYTHONPATH=$E85/code:/SSD/actquant_rloop/E-0038/pydeps312:$X/E-0074/code:$X/E-0068/code:/SSD/actquant_rloop/E-0054/hybridquant/src
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_TRUST_REMOTE_CODE=1 HF_DATASETS_CACHE=/SSD/huggingface/datasets
export HF_HUB_CACHE=/SSD/huggingface/hub USE_HUB_KERNELS=0 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
