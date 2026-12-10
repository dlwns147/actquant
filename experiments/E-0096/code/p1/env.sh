# p1 env = E-0090 hybrid env (HF path) with the W4 weight file switched to E-0095 awqclipstd (dequantized BF16 w4.safetensors).
source /SSD/actquant_rloop/work/rloop/experiments/E-0090/code/env.sh
export QW=/SSD/huggingface/actquant_E-0095/qweights/q35_4b/w4-awqclipstd RAWP1=/SSD/actquant_rloop/E-0096/p1
export E96=/SSD/actquant_rloop/work/rloop/experiments/E-0096
