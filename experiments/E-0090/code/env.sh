# E-0090 hybrid environment = E-0087's (E-0068 + E-0074 code, read-only imports); code/ first (e61.py = E-0084's verbatim copy: per-layer KV bits).
export E90=/SSD/actquant_rloop/work/rloop/experiments/E-0090 RAW=/SSD/actquant_rloop/E-0090/raw
source /SSD/actquant_rloop/work/rloop/experiments/E-0068/code/env.sh
export PYTHONPATH=$E90/code:$PYTHONPATH:/SSD/actquant_rloop/work/rloop/experiments/E-0074/code
# W4 AWQ-only build of E-0086 (Q-020), reused; e61.WeightSets reads $QW/w4.safetensors
export QW=/SSD/huggingface/actquant_E-0086/qweights/w4-awqonly
