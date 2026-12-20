# kb181.sh OUT PASSES name=path ...  (GPU 1 alone, E171_PT=1 so table variants find their table)
source /SSD/actquant_rloop/E-0181/code/stages/env181.sh
OUT=$1; PASSES=$2; shift 2
nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader
E171_PT=1 python3 -u /SSD/actquant_rloop/E-0181/code/kbench181.py /SSD/actquant_rloop/E-0181/out/$OUT 256 20 $PASSES "$@"
